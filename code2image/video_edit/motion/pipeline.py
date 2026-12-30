"""Source observations -> editable Python -> target tracks -> optional video conditions."""

from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np

from ...runtime import write_json
from . import causal, data, frames, render, tracker
from .agent import Harness


def run(source_video, instruction, objects, out, *, source_motion=None, masks=None,
        complete=None, program=None, trust_program=False, samples=12, max_turns=8, timeout=30,
        tracking=None, control="layout", dit=None):
    """Return the accepted motion arrays and persist the program and evidence in out.

    source_video may be a video or a directory of RGB images. For sparse RGB images
    put their frame numbers in objects['video']['sample_indices']. Supply source_motion
    as an NPZ path or a tensor/array mapping, or pass tracker.track options in tracking.
    complete follows gpt.Client.complete. A local program path replaces the VLM.
    dit(source_video, control_video, instruction, output) may write an optional MP4.
    """
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("Supply an edit instruction")
    if (program is None) == (complete is None):
        raise ValueError("Supply either a VLM completion function or a Python program path")
    if trust_program and program is None:
        raise ValueError("Only an explicitly supplied local program can be trusted")
    if not 8 <= samples <= 16 or timeout <= 0 or (program is None and max_turns < 2):
        raise ValueError("Use 8–16 samples, positive timeout and at least two agent turns")
    if control not in ("layout", "scribble", None):
        raise ValueError("Expected layout, scribble or no control")
    if source_motion is not None and tracking:
        raise ValueError("Choose existing source motion or tracking")
    path = Path(source_video).expanduser().resolve(strict=True) if source_video is not None else None
    if path is None and program is None:
        raise ValueError("The visual coding agent needs a source video or sampled frames")
    if dit is not None and (not control or not path or not path.is_file()):
        raise ValueError("Video generation needs a source video file and a control mode")
    motion = data.load_motion(source_motion) if source_motion is not None else None
    info = data.object_info(objects, motion.keys() if motion is not None else None)
    video = info["video"]
    if masks is not None:
        masks = Path(masks).expanduser().resolve(strict=True)
        if not masks.is_dir():
            raise ValueError("Masks must be a directory with <key>/<frame:05d>.png")
    root = Path(out).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError(f"Choose an empty output directory to keep runs separate: {root}")
    (root / "instruction.txt").write_text(instruction, encoding="utf-8")

    with TemporaryDirectory(dir=root) as tmp:
        images = frames.prepare(path, video, Path(tmp))
        if motion is None:
            full = list(images.values()) if len(images) == video["num_frames"] else []
            tracked, inferred_masks = tracker.track(full, info, root / "tracking", **(tracking or {}))
            motion = data.load_motion(tracked)
            if masks is None:
                masks = inferred_masks
        data.check_motion(motion, info)
        info["contact_events"] = causal.infer_contacts(motion, video["fps"])
        write_json(root / "objects.json", info)
        np.savez_compressed(root / "source_motion.npz", **motion)
        if images:
            selected = frames.sample(images, samples)
            frames.montage(images, selected, video, root / "source.jpg")
            write_json(root / "source_indices.json", selected)

        harness = Harness(root, info, motion, images, masks, timeout)
        if program is None:
            accepted = harness.generate(complete, max_turns=max_turns)
            info = harness.info
        else:
            folder = root / "attempts" / "01"
            folder.mkdir(parents=True)
            code = Path(program).expanduser().read_text(encoding="utf-8")
            accepted = harness.evaluate(folder, code, trusted=trust_program)
            accepted.require_consistency()

    for name in ("edit.py", "preview.png", "report.json"):
        shutil.copyfile(accepted.folder / name, root / name)
    target = accepted.target
    np.savez_compressed(root / "target_motion.npz", **target)
    if control:
        conditions = root / "control.mp4"
        render.render_control(target, info, conditions, mode=control)
        if path is not None and path.is_file():
            write_json(root / "dit_request.json", dict(
                source_video=str(path), control_video=str(conditions), control_mode=control,
                video=video, instruction=instruction,
            ))
            if dit is not None:
                dit(path, conditions, instruction, root / "edited.mp4")
    return target
