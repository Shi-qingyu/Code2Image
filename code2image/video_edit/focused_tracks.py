"""Detect an attached occluder's track following the object passing through it.

Keep the original observations immutable. Only reassign existing masks along a
continuous path to an independently observed clear frame of the moving body.
"""

import re
import shutil
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image

from ..runtime import write_json
from .cache import read


def _overlap(a, b):
    """Fraction of each xyxy box covered by their intersection."""
    x, y, r, d = a
    u, v, s, t = b
    area = max(0, min(r, s) - max(x, u)) * max(0, min(d, t) - max(y, v))
    return area / ((r - x) * (d - y)), area / ((s - u) * (t - v))


def _anchor(obj, visual):
    # A loose piece of moving fabric must not be pinned just because it is soft.
    appearance = visual["appearance"] + " " + obj["id"].replace("_", " ")
    text = " ".join([appearance, visual.get("motion", ""), obj.get("evidence", "")])
    return re.search(
        r"\b(curtains?|flaps?|drapes?|strips?|blinds?)\b", appearance, re.IGNORECASE
    ) and re.search(r"\b(hang\w*|attach\w*|hing\w*|anchor\w*|mounted|suspended)\b", text, re.IGNORECASE)


def _seeds(raw, visual, rows):
    hints = [
        raw.get("seed_frames", {}).get(visual["id"]),
        *raw.get("anchor_frames", {}).get(visual["id"], []),
        visual["keyframe"],
        *(r["frame_index"] for r in visual.get("observations", [])),
    ]
    return [i for i in dict.fromkeys(hints) if rows.get(i, {}).get("status") == "visible"]


def _trace(anchored, moving, closed, seed):
    """Follow detections both ways from an observed, unoccluded moving body."""
    path = {seed: moving[seed]}
    anchor_box = closed["bbox_px"]
    for direction in (-1, 1):
        i = seed
        while i + direction in moving:
            last = path[i]["bbox_px"]
            i += direction
            options = []
            for row in (moving[i], anchored[i]):
                if row["status"] != "visible" or row["confidence"] < 0.4:
                    continue
                box = row["bbox_px"]
                if _overlap(box, anchor_box)[0] > 0.30:
                    continue
                continuity = min(_overlap(box, last))
                if continuity >= 0.5:
                    options.append((continuity + 0.15 * row["confidence"], row))
            if not options:
                break
            path[i] = max(options, key=lambda item: item[0])[1]
    return path


def _restored(source, closed, indices):
    """The camera is fixed. Require the original appearance to reappear in place."""
    box = tuple(closed["bbox_px"])
    with Image.open(source / closed["mask_path"]) as image:
        m = np.asarray(image.convert("L").crop(box)) > 0
    if not m.any():
        return False

    def colors(i):
        with Image.open(source / "frames" / f"{i:05d}.png") as image:
            return np.asarray(image.convert("RGB").crop(box), dtype=np.int16)[m]

    ref = colors(closed["frame_index"])
    samples = np.linspace(0, len(indices) - 1, min(len(indices), 5), dtype=int)
    return sum((np.abs(colors(indices[j]) - ref).max(axis=1) <= 20).mean() > 0.7 for j in samples) >= 2


def _find(source, raw, rows):
    objects = {o["id"]: o for o in read(source / "scene_plan.json")["objects"]}
    visual = {o["id"]: o for o in read(source / "inventory.json")["objects"]}
    repairs = []
    for name, obj in objects.items():
        if not _anchor(obj, visual[name]):
            continue
        anchored = rows[name]
        refs = _seeds(raw, visual[name], anchored)
        if not refs:
            continue
        closed = anchored[refs[0]]
        box = closed["bbox_px"]
        stable = [
            r
            for r in anchored.values()
            if r["status"] == "visible" and min(_overlap(r["bbox_px"], box)) >= 0.85
        ]
        if len(stable) < 2:
            continue
        choices = []
        for other, actor in objects.items():
            if (
                other == name
                or not actor["dynamic"]
                or actor.get("role") == "driven"
                or "fill" in actor
                or _anchor(actor, visual[other])
            ):
                continue
            if other not in obj.get("contact_candidates", ()) and name not in actor.get(
                "contact_candidates", ()
            ):
                continue
            for seed in _seeds(raw, visual[other], rows[other]):
                observed = rows[other][seed]
                if observed["confidence"] < 0.5 or max(_overlap(observed["bbox_px"], box)) > 0.02:
                    continue
                path = _trace(anchored, rows[other], closed, seed)
                swapped = sorted(i for i, r in path.items() if r["id"] == name)
                clear = sorted(i for i, r in path.items() if max(_overlap(r["bbox_px"], box)) <= 0.02)
                distant = sorted(set(swapped) & set(clear))
                if len(distant) >= 3 and _restored(source, closed, distant):
                    choices.append((closed, other, seed, path, clear, swapped))
                    break
        # Do not guess when two or more plausible moving bodies compete.
        if len(choices) == 1:
            repairs.append(choices[0])
    return [r for r in repairs if sum(c[1] == r[1] for c in repairs) == 1]


def _load(source):
    raw = read(source / "tracks.json")
    rows = defaultdict(dict)
    for r in raw["tracks"]:
        name, i = r["id"], r["frame_index"]
        if (
            not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,47}", name)
            or "__" in name
            or type(i) is not int
            or i < 0
            or i in rows[name]
        ):
            raise ValueError("Invalid focused track ID or frame")
        if r["status"] == "visible" and r["mask_path"] != f"masks/{name}/{i:05d}.png":
            raise ValueError(f"{name}: mask path disagrees with frame {i}")
        rows[name][i] = r
    return raw, rows


def candidates(source: Path):
    """Check for corroborated ID switches before creating a separate track stage."""
    return [(r[0]["id"], r[1]) for r in _find(source, *_load(source))]


def _erase_extras(source, out, closed, moving, pairs):
    """Erase protruding pixels of mixed observations without using them as poses."""
    with Image.open(source / closed["mask_path"]) as image:
        anchor = np.asarray(image.convert("L")) > 0
    # Continue the top boundary across the small area immediately beside the
    # opening. Trim above it belongs to the fixed support, not the moving body.
    columns = np.flatnonzero(anchor.any(0))
    top = np.interp(np.arange(anchor.shape[1]), columns, anchor[:, columns].argmax(0))
    allowed = (np.arange(anchor.shape[0])[:, None] >= top) & ~anchor
    frames = []
    for i, rows in pairs.items():
        union = np.zeros_like(anchor)
        for r in rows:
            if r["status"] == "visible":
                with Image.open(source / r["mask_path"]) as image:
                    union |= np.asarray(image.convert("L")) > 0
        extra = allowed & union
        if extra.sum() >= 0.01 * anchor.sum():
            path = out / "erase" / moving / f"{i:05d}.png"
            path.parent.mkdir(parents=True, exist_ok=True)
            Image.fromarray(extra.astype(np.uint8) * 255).save(path)
            frames.append(i)
    return sorted(frames)


def repair(source: Path, out: Path):
    """Publish corrected observations in an independent directory, preserving inputs."""
    source, out = Path(source), Path(out)
    if source.resolve() == out.resolve() or (out / "masks").exists():
        raise ValueError("Focused tracks require a fresh output directory")
    raw, rows = _load(source)
    report, keys, changed = [], {}, {}
    for closed, moving, seed, path, clear, swapped in _find(source, raw, rows):
        anchor = closed["id"]
        keys.update({anchor: closed["frame_index"], moving: seed})
        mixed = {}
        for i, original in rows[anchor].items():
            actor = rows[moving][i]
            changed[anchor, i] = closed
            if i in path:
                changed[moving, i] = path[i]
                continue
            if actor["status"] == "visible" and _overlap(actor["bbox_px"], closed["bbox_px"])[0] > 0.30:
                changed[moving, i] = None
                mixed[i] = [original, actor]
            elif (
                original["status"] == "visible"
                and _overlap(original["bbox_px"], closed["bbox_px"])[0] > 0.30
            ):
                mixed[i] = [original]
        extra = _erase_extras(source, out, closed, moving, mixed)
        report.append(
            {
                "anchor": anchor,
                "moving": moving,
                "anchor_frame": keys[anchor],
                "keyframe": seed,
                "reliable_frames": clear,
                "reassigned_frames": swapped,
                "erase_frames": extra,
                "occluded_frames": sorted(i for i in mixed if (moving, i) in changed),
            }
        )

    # Construct new rows rather than mutating the donor rows while reading them.
    corrected, copies = [], []
    for row in raw["tracks"]:
        name, i = row["id"], row["frame_index"]
        donor = changed.get((name, i), row)
        if donor is None:
            corrected.append(
                dict(
                    row,
                    status="occluded",
                    present=None,
                    bbox_px=None,
                    center_px=None,
                    confidence=0.0,
                    mask_path=None,
                )
            )
            continue
        result = dict(donor, id=name, frame_index=i)
        if donor["status"] == "visible":
            mask = f"masks/{name}/{i:05d}.png"
            copies.append((source / donor["mask_path"], out / mask))
            result["mask_path"] = mask
            if donor is not row:
                result["confidence"] = min(0.75, donor["confidence"])
        corrected.append(result)
    for name in rows:
        (out / "masks" / name).mkdir(parents=True, exist_ok=True)
    # Frozen runs often reside on a network mount. Read independent masks
    # concurrently and keep the resulting review independent of the source.
    with ThreadPoolExecutor(max_workers=6) as pool:
        list(pool.map(lambda args: shutil.copyfile(*args), copies))
    report = {"repairs": report, "focused_keyframes": keys}
    write_json(out / "tracks.json", dict(raw, tracks=corrected, focused_keyframes=keys))
    write_json(out / "report.json", report)
    return report
