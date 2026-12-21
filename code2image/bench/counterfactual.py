"""Two shared Genesis scenes, each with a source and three physical interventions."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

import imageio_ffmpeg
import numpy as np
from PIL import Image

from . import h3, inference
from .pair_comparison import make_comparison
from ..runtime import worker_environment, write_json


FPS, SECONDS = 24, 4
FRAMES = FPS * SECONDS


@dataclass(frozen=True)
class Clip:
    group: str
    name: str
    scene: dict
    physics: str
    title: str = ""
    instruction: str = ""
    intervention: str = ""

    def folder(self, root):
        return root / "runs" / self.group / self.name


def options(argv=None):
    parser = argparse.ArgumentParser(prog="bash scripts/run_counterfactual_pairs_8gpu.sh",
                                     description=__doc__)
    parser.add_argument("--base", type=Path, default=Path("outputs/genesis_ball_v2"),
                        help="registered red ball and tabletop scene")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--replay-motion", type=Path, metavar="BATCH",
                        help="render existing genesis_ball_v2 trajectories on CPU with tabletop lighting")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--controls", action="store_true", help="also save masks, depth and flow")
    parser.add_argument("--h3", action="store_true", help="render a second set of pairs using Ref2VA")
    inference.add_h3_options(parser)
    args = parser.parse_args(argv)
    args.devices = [device.strip() for device in args.devices.split(",") if device.strip()]
    needs_gpu = not args.replay_motion or (args.h3 and not args.ref2va_url)
    if needs_gpu and (len(args.devices) != 8 or len(set(args.devices)) != 8):
        parser.error("select eight distinct GPUs with CUDA_VISIBLE_DEVICES or --devices")
    if args.h3 and not args.ref2va_url and 8 % args.tp:
        parser.error("--tp must divide 8")
    if args.out is None:
        args.out = Path("outputs/counterfactual_pairs_v2" if args.replay_motion else
                        "outputs/counterfactual_pairs")
    args.base = args.base.expanduser().resolve()
    args.out = args.out.expanduser().resolve()
    if args.replay_motion:
        args.replay_motion = args.replay_motion.expanduser().resolve()
        if args.replay_motion == args.out or args.controls:
            parser.error("--replay-motion needs a separate --out and does not generate --controls")
    return args


def _blue_copy(red, output):
    # The second sphere keeps the local 3D geometry, scale and shading of the first.
    # Never modify the registered asset or its original scene.
    if not output.exists():
        tmp = output.with_suffix(".part.npz")
        with np.load(red) as asset:
            np.savez(tmp, means=asset["means"], covariances=asset["covariances"],
                     opacities=asset["opacities"], colors=asset["colors"][:, ::-1])
        tmp.replace(output)


def clips(scene, base, out):
    objects = {obj["id"]: obj for obj in scene["objects"]}
    ball, table = objects["ball"], objects["table"]
    if ball["shape"] != "sphere" or table["shape"] != "plane":
        raise ValueError("--base must have the sphere and horizontal plane of genesis_ball_v2")
    asset = base / "assets" / Path(ball["asset"]).name
    blue_asset = out / "blue_ball.npz"
    ball = dict(ball, asset=str(asset))
    scene = dict(scene, background=str(base / "background.png"), fps=FPS, frames=FRAMES)
    ground = "body('table', gs.materials.Rigid, fixed=True, friction=0.5)\n"

    # Keep the registered drop position. The original background already contains
    # the wall, which has no contact with either ball in these tabletop shots.
    drop = dict(scene, objects=[table, ball],
                motion="A red rubber ball drops onto a wooden table and bounces.")

    def falling(restitution=0.72, gravity=9.81):
        return (f"gravity([0, 0, -{gravity}])\n" + ground
                + f"body('ball', gs.materials.Rigid, mass=0.06, friction=0.55, "
                  f"restitution={restitution})\n")

    yield Clip("drop", "source", drop, falling())
    yield Clip("drop", "01_low_bounce", drop, falling(restitution=0.36),
               "Halve the red ball's restitution",
               "从第 1 帧起，将红球的恢复系数从 0.72 降到 0.36。",
               "SET ball.restitution TIMES 0.5")
    yield Clip("drop", "02_low_gravity", drop, falling(gravity=2.4525),
               "Reduce gravity to one quarter",
               "从第 1 帧起，将重力加速度降到原来的四分之一。",
               "SET world.gravity TIMES 0.25")
    yield Clip("drop", "03_second_bounce", drop,
               falling() + "on_contact('ball', 'table', 2, impulse('ball', [0.006, 0, 0]))\n",
               "Push the red ball right on its second bounce",
               "红球第二次触桌时，向右施加 0.006 N·s 的冲量。",
               "IMPULSE ball [0.006, 0, 0] ON CONTACT ball table 2")

    # A second shared setup with a rolling red sphere and a stationary blue one.
    # Derive spin from the actual registered radius for rolling without slip.
    diameter = ball["size"][0]
    radius = diameter / 2
    center = scene["camera_position"][0]
    surface = table["position"][2] + radius
    red = dict(ball, position=[center - 3.55 * diameter, 0, surface], resting_on="table")
    blue = dict(red, id="blue", description="blue rubber ball", asset=str(blue_asset),
                position=[center + 0.35 * diameter, 0, surface], mesh=None, ply=None, glb=None)
    collision = dict(scene, objects=[table, red, blue],
                     motion="A red ball rolls right towards a stationary blue ball on a wooden table.")
    single = dict(collision, objects=[table, red],
                  motion="A red ball rolls right across a wooden table.")
    speed = 0.11

    def rolling(blue_mass=0.06):
        program = ("gravity([0, 0, -9.81])\n" + ground
                   + "body('ball', gs.materials.Rigid, mass=0.06, friction=0.55, restitution=0.72, "
                     f"velocity=[{speed}, 0, 0], angular_velocity=[0, {speed / radius}, 0])\n")
        if blue_mass is not None:
            program += (f"body('blue', gs.materials.Rigid, mass={blue_mass}, "
                        "friction=0.55, restitution=0.72)\n")
        return program

    yield Clip("collision", "source", collision, rolling())
    yield Clip("collision", "04_heavy_blue", collision, rolling(blue_mass=0.24),
               "Quadruple the blue ball's mass",
               "从第 1 帧起，将蓝球的质量从 60 克增至 240 克。",
               "SET blue.mass TIMES 4")
    yield Clip("collision", "05_remove_blue", single, rolling(blue_mass=None),
               "Remove the blue ball from the start",
               "从第 1 帧起，移除蓝球。", "DELETE blue")
    yield Clip("collision", "06_timed_push", collision,
               rolling() + "at(1.0, impulse('blue', [-0.006, 0, 0]))\n",
               "Push the blue ball left at 1.00 s",
               "在第 25 帧（1 秒）给蓝球向左施加 0.006 N·s 的冲量。",
               "IMPULSE blue [-0.006, 0, 0] AT FRAME 25")


def render(args, clip, device):
    folder = clip.folder(args.out)
    folder.mkdir(parents=True, exist_ok=True)
    print(f"[GPU {device}] {clip.group}/{clip.name}", flush=True)
    write_json(folder / "scene.json", clip.scene)
    (folder / "physics.phys").write_text(clip.physics, encoding="utf-8")
    command = [
        sys.executable, "-u", "-m", "code2image", "genesis", "--out", str(folder),
        "--devices", device, "--backend", "gpu", "--start-at", "simulate", "--draft-only",
        "--seed", str(args.seed), "--fps", str(FPS), "--seconds", str(SECONDS),
        "--width", str(clip.scene["width"]), "--prompt", clip.scene["motion"],
    ]
    if args.controls:
        command.append("--controls")
    log = folder / "render.log"
    with log.open("w") as handle:
        result = subprocess.run(command, env=worker_environment(sys.executable, device),
                                stdout=handle, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"GPU {device} failed on {clip.name}, see {log}")
    events = json.loads((folder / "events.json").read_text("utf-8"))
    if events["unfired"]:
        raise RuntimeError(f"Intervention did not fire, see {folder / 'events.json'}")
    (folder / "render.done").touch()


def _check_run(folder, clip):
    scene = json.loads((folder / "scene.json").read_text("utf-8"))
    program = (folder / "physics.phys").read_text("utf-8").strip()
    if scene != clip.scene or program != clip.physics.strip():
        raise ValueError(f"Stale scene or physics for {folder}. Use a matching batch or a fresh --out.")


def replay(args, jobs):
    from . import ball_render

    # Verify all inputs before associating their poses with the current labels.
    for clip in jobs:
        original = clip.folder(args.replay_motion)
        _check_run(original, clip)
        if json.loads((original / "events.json").read_text("utf-8"))["unfired"]:
            raise ValueError(f"Missing intervention in {original}")
    for group in {c.group for c in jobs}:
        scene = next(c.scene for c in jobs if c.group == group)
        plate = ball_render.backdrop(args.base / "reference.png", group, scene["width"], scene["height"])
        Image.fromarray(plate).save(args.out / f"{group}.png")

    def draw(clip):
        original, folder = clip.folder(args.replay_motion), clip.folder(args.out)
        folder.mkdir(parents=True, exist_ok=True)
        scene = ball_render.camera(clip.scene, clip.group)
        scene.update(background=str(args.out / f"{clip.group}.png"), motion_source=str(original / "motion"))
        print(f"[CPU] {clip.group}/{clip.name}", flush=True)
        write_json(folder / "scene.json", scene)
        for name in ("physics.phys", "events.json", "program.json"):
            shutil.copyfile(original / name, folder / name)
        ball_render.render(scene, original / "motion", folder / "reference.mp4")

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(draw, jobs))


def enhance(args, jobs):
    # Release all simulation workers before sharding one persistent H3 service
    # over the same eight GPUs. Render each shared source only once.
    pending = []
    sources = {c.group: c.folder(args.out) for c in jobs if c.name == "source"}
    motions = {
        "01_low_bounce": "The red ball drops, barely rebounds, then rests in place.",
        "02_low_gravity": "The red ball falls slowly, with long, low-gravity bounces in place.",
        "03_second_bounce": "The red ball falls vertically and starts moving right only on "
                            "its second table contact, then rolls right.",
        "04_heavy_blue": "The red ball rolls right, hits a stationary heavy blue ball, "
                         "then rolls back left as the blue ball rolls slowly right.",
        "06_timed_push": "The red ball rolls right. The blue ball is still until 1.00 s, "
                         "then moves left. They collide and roll apart.",
    }
    for clip in jobs:
        folder = clip.folder(args.out)
        target = folder / "h3.mp4"
        # Anchor appearance to one shared first frame. The deletion must use
        # its own single-ball frame to avoid introducing the absent blue ball.
        anchor = folder if clip.name == "05_remove_blue" else sources[clip.group]
        picture = anchor / "first.png"
        video = anchor / "reference.mp4"
        if not picture.exists() or picture.stat().st_mtime_ns < video.stat().st_mtime_ns:
            subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-loglevel", "error",
                            "-y", "-i", video, "-frames:v", "1", picture], check=True)
        params = dict(model=args.model, seed=args.seed, steps=args.steps, seconds=SECONDS,
                      reference=folder / "reference.mp4", image_reference=picture,
                      caption=(motions.get(clip.name, clip.scene["motion"]) +
                               " Locked camera, unchanged framing, lighting and wooden tabletop. "
                               "Keep every ball fully visible at the original size and position "
                               "in each frame, with matching contacts and shadows."))
        if target.is_file():
            saved = json.loads(target.with_suffix(".request.json").read_text("utf-8"))
            if saved != h3.payload(**params):
                raise ValueError(f"H3 settings changed for {target}. Use a fresh --out.")
            if target.stat().st_mtime_ns >= max(p.stat().st_mtime_ns for p in
                                                (params["reference"], picture)):
                continue
        pending.append((target, params))
    if pending:
        with inference.server(args, "ref2va") as url:
            for target, params in pending:
                print(f"[H3] {target}", flush=True)
                inference.generate_video(args, url, target, params)


def _excerpt(source, target, frames):
    """Take a real-time prefix. Never slow, loop or pad a short model output."""
    tmp = target.with_suffix(".part.mp4")
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-y",
                    "-threads", "2", "-i", source, "-vf", f"setpts=PTS-STARTPTS,fps={FPS}",
                    "-frames:v", str(frames), "-t", str(frames / FPS), "-c:a", "aac",
                    "-c:v", "libx264", "-threads", "2", "-crf", "15", "-pix_fmt", "yuv420p",
                    "-movflags", "+faststart", tmp], check=True)
    tmp.replace(target)


def _timing(clip, source, target):
    before = 0
    frames = FRAMES
    if clip.name in ("01_low_bounce", "02_low_gravity"):
        # Keep a quarter second of rest after the later of the two final contacts.
        last = max(c["time"] for log in (source, target) for c in log["contacts"])
        frames = min(FRAMES, math.ceil((last + .25) * FPS))
        before = math.ceil(source["contacts"][0]["time"] * FPS) if clip.name == "01_low_bounce" else 1
    elif clip.name in ("04_heavy_blue", "05_remove_blue"):
        hit = next(c for c in source["contacts"] if set(c["pair"]) == {"ball", "blue"})
        before = math.ceil(hit["time"] * FPS)
    elif target["events"]:
        before = math.ceil(target["events"][0]["fired_at"] * FPS - 1e-9)
    return before, frames


def publish(args, jobs, *, enhanced=False):
    root = args.out / ("h3_pairs" if enhanced else "pairs")
    filename = "h3.mp4" if enhanced else "reference.mp4"
    sources = {clip.group: clip.folder(args.out) for clip in jobs if clip.name == "source"}
    rows = []
    for clip in jobs:
        if clip.name == "source":
            continue
        source, target = sources[clip.group], clip.folder(args.out)
        folder = root / clip.name
        folder.mkdir(parents=True, exist_ok=True)
        for src, name in ((source, "source"), (target, "target")):
            if enhanced:
                _excerpt(src / filename, folder / f"{name}.mp4", FRAMES)
            else:
                shutil.copyfile(src / filename, folder / f"{name}.mp4")
        make_comparison(folder / "source.mp4", folder / "target.mp4", folder / "comparison.mp4",
                        title=clip.title, fps=FPS, frames=FRAMES)
        logs = [json.loads((path / "events.json").read_text("utf-8")) for path in (source, target)]
        prefix, active = _timing(clip, *logs)
        events = logs[1]["events"]
        # The solver logs subframe times. Label the first sample at or after
        # the intervention with PhyCoVE's one-based frame convention.
        time = events[0]["fired_at"] if events else 0.0
        edit = dict(id=clip.name, scene=clip.group, instruction=clip.instruction,
                    edit=clip.intervention, events=events, seed=args.seed,
                    applies_from_frame=1 + math.ceil(time * FPS - 1e-9),
                    shared_motion_frames=prefix, active_frames=active,
                    simulation_fps=FPS, simulation_frames=FRAMES,
                    source_run=str(source), target_run=str(target))
        write_json(folder / "edit.json", edit)
        rows.append(dict(edit, source_video=f"{clip.name}/source.mp4",
                         edited_video=f"{clip.name}/target.mp4",
                         comparison=f"{clip.name}/comparison.mp4"))
    write_json(root / "manifest.json", rows)
    _review(root, rows)


def _review(root, rows, prefix=""):
    # Paths are fixed, relative to the list file, so the whole review folder is portable.
    listing = root / f"{prefix}comparisons.txt"
    listing.write_text("".join(f"file '{row['comparison']}'\n" for row in rows), encoding="utf-8")
    video = root / f"{prefix}review.mp4"
    tmp = video.with_suffix(".part.mp4")
    subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-y",
                    "-f", "concat", "-i", listing, "-c", "copy", "-movflags", "+faststart", tmp],
                   check=True)
    tmp.replace(video)
    print(f"Review: {video}", flush=True)


def screen(root, *, include_h3):
    """Keep the complete review and publish a separate screened, action-only list."""
    from .ball_pair_audit import audit

    report = audit(root, include_h3=include_h3)
    write_json(root / "audit.json", report)
    for name in ("pairs", "h3_pairs"):
        if name not in report:
            continue
        folder = root / name
        active = []
        rows = json.loads((folder / "manifest.json").read_text("utf-8"))
        for row, result in zip(rows, report[name], strict=True):
            if set(result["flags"]) - {"long_near_tail"}:
                print(f"Check {name}/{row['id']}: {', '.join(result['flags'])}", flush=True)
                continue
            n = row["active_frames"]
            if n < FRAMES:
                for key in ("source_video", "edited_video", "comparison"):
                    src = folder / row[key]
                    dst = src.with_name("active_" + src.name)
                    _excerpt(src, dst, n)
                    row[key] = str(dst.relative_to(folder))
            active.append(dict(row, video_frames=n))
        write_json(folder / "active_manifest.json", active)
        if active:
            _review(folder, active, "active_")
        else:
            # An earlier preview would no longer correspond to this manifest.
            (folder / "active_review.mp4").unlink(missing_ok=True)
            (folder / "active_comparisons.txt").unlink(missing_ok=True)


def main(argv=None):
    args = options(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    # Bind a batch to the input and settings before writing any shared assets.
    config = dict(base=str(args.base), seed=args.seed, controls=args.controls,
                  scene=json.loads((args.base / "scene.json").read_text("utf-8")))
    if args.replay_motion:
        original = json.loads((args.replay_motion / "config.json").read_text("utf-8"))
        if any(config[k] != original[k] for k in ("base", "seed", "scene")):
            raise ValueError("Use the same --base and --seed as the original motion batch.")
        config.update(motion_source=str(args.replay_motion), renderer="tabletop")
    config_path = args.out / "config.json"
    if config_path.exists() and json.loads(config_path.read_text("utf-8")) != config:
        raise ValueError("Base scene or run settings changed. Choose another --out.")
    write_json(config_path, config)
    jobs = list(clips(config["scene"], args.base, args.replay_motion or args.out))
    if args.replay_motion:
        replay(args, jobs)
    else:
        simulate(args, jobs)
    publish(args, jobs)
    if args.h3:
        enhance(args, jobs)
        publish(args, jobs, enhanced=True)
    screen(args.out, include_h3=args.h3)


def simulate(args, jobs):
    red = next(o for o in jobs[0].scene["objects"] if o["id"] == "ball")
    _blue_copy(Path(red["asset"]), args.out / "blue_ball.npz")
    with ThreadPoolExecutor(max_workers=8) as pool:
        futures = []
        for job, device in zip(jobs, args.devices, strict=True):
            folder = job.folder(args.out)
            if (folder / "render.done").exists() and (folder / "reference.mp4").is_file():
                _check_run(folder, job)
                continue
            futures.append(pool.submit(render, args, job, device))
        for future in futures:
            future.result()


if __name__ == "__main__":
    main()
