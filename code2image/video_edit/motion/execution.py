"""Execute each edit against the original snapshot, in a fresh CPU-only process."""

import json
from pathlib import Path
import runpy
import shutil
import subprocess
import sys
from tempfile import TemporaryFile


def _worker():
    import resource

    from .api import MotionAPI
    from .data import load_motion

    source_path, info_path, mask_dir, program, timeout = sys.argv[1:]
    source = load_motion(Path(source_path))
    info = json.loads(Path(info_path).read_text(encoding="utf-8"))
    api = MotionAPI(source, info, Path(mask_dir) if mask_dir else None)
    sys.modules["motion_api"] = api
    byte_count = sum(a.nbytes for a in source.values())
    for limit, cap in (
        (resource.RLIMIT_CORE, 0), (resource.RLIMIT_CPU, int(timeout)),
        (resource.RLIMIT_AS, 2 * 1024**3 + 6 * byte_count),
        (resource.RLIMIT_FSIZE, max(1024**2, byte_count)),
        (resource.RLIMIT_NPROC, 32),
    ):
        hard = resource.getrlimit(limit)[1]
        cap = cap if hard == resource.RLIM_INFINITY else min(cap, hard)
        resource.setrlimit(limit, (cap, cap))
    # Only the known, fixed-size numeric payload crosses the boundary.
    stream = sys.stdout.buffer
    sys.stdout = sys.stderr
    runpy.run_path(program, run_name="__main__")
    if api.target is None:
        raise ValueError("Program must call save_motion(target)")
    for key in source:
        stream.write(api.target[key].tobytes(order="C"))
    stream.flush()


def _command(root, program, masks, timeout, trusted):
    package = Path(__file__).resolve().parents[2]
    prefix = []
    source, info = root / "source_motion.npz", root / "objects.json"
    mounts = [source, info, program]
    if masks is not None:
        mounts.append(masks)
    if trusted:
        module_root = package.parent
    else:
        binary = shutil.which("bwrap")
        if not binary:
            raise RuntimeError("Install bubblewrap (bwrap) to execute generated motion programs")
        # Numerical edits need no procfs. Some containers prohibit mounting it
        # even when they permit Bubblewrap's private user and PID namespaces.
        prefix = [binary, "--unshare-all", "--die-with-parent", "--new-session",
                  "--cap-drop", "ALL", "--dev", "/dev", "--dir", "/proc",
                  "--tmpfs", "/tmp", "--chdir", "/tmp"]
        # Preserve the interpreter's venv symlink and its base interpreter.
        for folder in dict.fromkeys(("/usr", "/lib", "/lib64", "/etc/ld.so.cache",
                                     sys.base_prefix, sys.prefix)):
            if folder != "/" and Path(folder).exists():
                prefix.extend(["--ro-bind", folder, folder])
        module_root = Path("/app")
        prefix.extend(["--ro-bind", str(package), "/app/code2image"])
        destinations = ["/inputs/source.npz", "/inputs/info.json", "/inputs/edit.py", "/inputs/masks"]
        for path, dest in zip(mounts, destinations):
            prefix.extend(["--ro-bind", str(path), dest])
        mounts = destinations[:len(mounts)]

    bootstrap = ("import sys; sys.path.insert(0, " + repr(str(module_root)) + "); "
                 "from code2image.video_edit.motion.execution import _worker; _worker()")
    return [*prefix, sys.executable, "-I", "-B", "-c", bootstrap, str(mounts[0]), str(mounts[1]),
            str(mounts[3]) if masks is not None else "", str(mounts[2]), str(timeout)]


def execute(root, program, source, *, masks=None, timeout=30, trusted=False):
    """Decode using parent-owned dtypes and shapes. Never unpickle worker data."""
    import numpy as np

    command = _command(root, program, masks, timeout, trusted)
    env = dict(PATH="/usr/local/bin:/usr/bin:/bin", LANG="C.UTF-8", HOME="/tmp",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1", OMP_NUM_THREADS="1")
    with TemporaryFile() as raw, TemporaryFile() as errors:
        try:
            proc = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=raw, stderr=errors,
                                  cwd=program.parent, env=env, timeout=timeout)
        except subprocess.TimeoutExpired:
            raise ValueError(f"Motion program exceeded {timeout}s") from None
        if proc.returncode:
            size = errors.seek(0, 2)
            errors.seek(max(0, size - 2400))
            reason = errors.read(2400).decode(errors="replace").strip()
            if reason.startswith("bwrap:"):
                raise RuntimeError(reason)
            raise ValueError(reason or f"Worker exited with status {proc.returncode}")
        if raw.seek(0, 2) != sum(a.nbytes for a in source.values()):
            raise ValueError("Missing or malformed output. Call save_motion exactly once.")
        raw.seek(0)
        return {k: np.frombuffer(raw.read(a.nbytes), dtype=a.dtype).reshape(a.shape).copy()
                for k, a in source.items()}
