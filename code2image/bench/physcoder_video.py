"""Bridge the repository's tracking workers, PhysCoder and its shaded renderer."""

import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
from tempfile import TemporaryDirectory
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[2]
PHYS = ROOT / "video2code/PhysCoder"
WORKSPACE = PHYS / "workspace"


def observations(args, video, cached, folder):
    """Use matching bottom53 observations or stop the direct pipeline at SAM tracking."""
    from ..video_edit import __main__ as edit, dataset
    from ..video_edit.cache import digest, read

    if cached and (cached / "tracks.json").is_file() and (cached / ".stages/prepare.json").is_file():
        if read(cached / ".stages/prepare.json")["inputs"]["source"] == digest(video):
            return cached
    # Direct mode keeps the observation and tracking stages independent of edits.
    cases = dataset.custom(video, ["Reconstruct the observed video."])
    cfg = edit.options(["run", "--source-video", str(video), "--instruction", cases[0].instruction,
                        "--out", str(folder / "tracking"), "--workflow", "direct",
                        "--stop-after", "track", "--qwen-devices", args.qwen_devices,
                        "--sam3-devices", args.device])
    pipeline = edit.Pipeline(cfg, cases)
    pipeline.run()
    return pipeline.source


def build_cache(args, source, cache):
    from ..runtime import worker_environment

    repo = Path(os.getenv("SAM3D_REPO", ROOT / "third_party/sam-3d-objects")).expanduser().resolve()
    config = Path(os.getenv("SAM3D_CONFIG", repo / "checkpoints/hf/pipeline.yaml")).expanduser().resolve()
    python = Path(os.getenv("SAM3D_PYTHON", ROOT / ".venv-sam3d/bin/python")).expanduser().absolute()
    env = worker_environment(python, args.device)
    env.update(PYTHONPATH=str(ROOT), GRADIO_ANALYTICS_ENABLED="False", MPLBACKEND="Agg")
    env.pop("PHYSCODER_VLLM_KEY", None)
    cache.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=cache) as tmp:
        dst = Path(tmp) / "video_00001"
        subprocess.run([python, "-u", "-m", "code2image.bench.physcoder_cache", source, dst, config],
                       env=env, cwd=repo, check=True)
        dst.replace(cache / dst.name)


def fit(args, folder, python, env):
    """Return the actual submission chosen by the upstream session driver."""
    name = "run_" + uuid4().hex[:12]
    cache = folder / "cache"
    if args.physcoder_mode == "baseline":
        runs = folder / name / "runs"
        run = runs / "001"
        settings = dict(env, PHYSCODER_RUN_DIR=str(run), PHYSCODER_RUNS_ROOT=str(runs),
                        PHYSCODER_SCRATCH_ROOT=str(folder / "scratch"), PHYSCODER_SUBMITTED_BY="baseline")
        subprocess.run([*python, "reconstruct.py"], cwd=WORKSPACE, env=settings, check=True)
        return run

    command = [*python, "tools/session.py", "run", name, "--video", "1", "--cache-root", cache,
               "--session-timeout", str(args.session_seconds), "--agent", "claude-code",
               "--model", args.physcoder_model, "--effort", "medium", "--backend", "vllm"]
    subprocess.run(command, cwd=PHYS, env=env, check=True)
    sandbox = folder / "sandboxes" / name
    result = json.loads((sandbox / "result.json").read_text())
    if not result["run"] or not result["run"].isdigit():
        raise RuntimeError(f"No eligible PhysCoder submission in {sandbox}")
    return sandbox / "runs" / result["run"]


def reconstruct(args, video, cached, folder):
    import imageio_ffmpeg
    from ..runtime import worker_environment

    python = shlex.split(args.physcoder_python)
    env = worker_environment(python[0], args.device)
    env.pop("PHYSCODER_VLLM_KEY", None)
    env.update(args.physcoder_auth)
    for key in ("RUN_DIR", "RUNS_ROOT", "STORE_ROOT", "SCRATCH_ROOT"):
        env.pop("PHYSCODER_" + key, None)
    cache = folder / "cache"
    env.update(PHYSCODER_DATA=str(folder), PHYSCODER_SANDBOXES=str(folder / "sandboxes"),
               PHYSCODER_CACHE_ROOT=str(cache), PHYSCODER_VIDEO_ID="1",
               PHYSCODER_PYTHON=args.physcoder_python)
    selected = folder / "selected.json"
    if selected.exists():
        run = folder / json.loads(selected.read_text())["run"]
    else:
        if not (cache / "video_00001/Z/z.json").exists():
            build_cache(args, observations(args, video, cached, folder), cache)
        run = fit(args, folder, python, env)
        selected.write_text(json.dumps({"run": str(run.relative_to(folder))}))

    env.pop("PHYSCODER_VLLM_KEY", None)
    with TemporaryDirectory(dir=folder) as tmp:
        frames = Path(tmp) / "frames"
        frames.mkdir()
        subprocess.run([*python, "-I", Path(__file__).resolve(), args.physcoder_mode, run, frames],
                       cwd=WORKSPACE, env=env, check=True)
        output = Path(tmp) / "render.mp4"
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-v", "error", "-framerate", "24",
                        "-i", frames / "%05d.png", "-an", "-c:v", "libx264", "-crf", "16",
                        "-pix_fmt", "yuv420p", "-movflags", "+faststart", output], check=True)
        output.replace(folder / "render.mp4")
    return run


def replay(mode, run, frames):
    # The agent can write its submission. Load the saved pickle only inside an
    # isolated process with the fixed engine and the current clip mounted.
    if mode == "agent":
        sys.path.insert(0, str(PHYS))
        from tools.agents.jail import jail

        home = frames.parent / "home"
        home.mkdir()
        video = Path(os.environ["PHYSCODER_CACHE_ROOT"]) / "video_00001"
        cmd = [sys.executable, "-I", __file__, "replay", str(run), str(frames)]
        subprocess.run(jail(cmd, home=home, read=[sys.prefix, WORKSPACE, __file__, video, run],
                            write=[frames], after=["--unshare-net"], cwd=WORKSPACE), check=True)
        return

    sys.path.insert(0, str(WORKSPACE))
    from physcoder.scene import SceneModel
    from physcoder.submit import load_scene
    from physcoder.view import body_colours

    z, rec = load_scene(run)
    simulation = rec.model(z.observation_times)
    # Roll MuJoCo forward once. These poses come from the fitted initial state.
    states = simulation.trajectory()["q"]
    poses = {label: states[:, i] for i, label in enumerate(simulation.labels)}
    model = SceneModel(rec.shapes, rec.scales, rec.camera, poses=poses)
    colours = body_colours(z, [shape.label for shape in rec.shapes])
    for i in range(z.n_obs):
        model.image(i, frames / f"{i:05d}.png", colours=colours)


if __name__ == "__main__":
    replay(sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]))
