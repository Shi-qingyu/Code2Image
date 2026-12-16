# Sourced from the repository root by the launchers.
python_bin="${PYTHON:-python3}"
if [[ -z "${PYTHON:-}" && -x .venv/bin/python ]]; then
    python_bin=.venv/bin/python
fi

# A shared venv can point at a different system Python on another host.
# Diagnose the interpreter actually selected, without touching the model environments.
"$python_bin" - <<'PY'
from importlib.util import find_spec
from pathlib import Path
import sys

version = f"{sys.version_info.major}.{sys.version_info.minor}"
cfg = Path(sys.prefix) / "pyvenv.cfg"
if cfg.is_file():
    settings = dict(row.split(" = ", 1) for row in cfg.read_text().splitlines() if " = " in row)
    built = settings.get("version") or settings.get("version_info")
    if built and ".".join(built.split(".")[:2]) != version:
        sys.exit(f"{sys.executable} is Python {version}, but {cfg} specifies {built}. "
                 "Set PYTHON to a matching environment or rebuild the venv on shared storage.")

modules = {"numpy": "numpy", "pybullet": "pybullet", "imageio_ffmpeg": "imageio-ffmpeg",
           "PIL": "Pillow", "plyfile": "plyfile"}
missing = [pkg for mod, pkg in modules.items() if find_spec(mod) is None]
if missing:
    sys.exit(f"Missing {', '.join(missing)} in {sys.executable} (Python {version}). "
             "Set PYTHON to the project environment or install requirements.txt there "
             f"with {sys.executable} -m pip install -r requirements.txt")
PY
