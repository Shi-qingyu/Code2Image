"""Bidirectional instance tracking from anonymous frames and visual observations."""

from dataclasses import dataclass
from io import BytesIO
import json
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image

from .. import segmentation
from ..runtime import write_json


def _prompts(inventory, count, size):
    prompts, first = {}, {}
    for item in inventory["objects"]:
        name = item["id"]
        if (not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,47}", name)
                or "__" in name or name in prompts):
            raise ValueError(f"bad or duplicate ID {name!r}")
        hints = prompts[name] = {}
        first[name] = item.get("first_seen", 0)
        if type(first[name]) is not int or not 0 <= first[name] < count:
            raise ValueError(f"{name}: invalid first_seen")
        for obs in [dict(frame_index=item["keyframe"], bbox_2d=item["bbox_2d"]),
                    *item.get("observations", [])]:
            i = obs["frame_index"]
            if type(i) is not int or not first[name] <= i < count or i in hints:
                raise ValueError(f"{name}: bad or duplicate frame index {i!r}")
            hints[i] = np.array(segmentation.pixel_box(obs["bbox_2d"], size))
    if not prompts:
        raise ValueError("No objects to track")
    return prompts, first


def _iou(a, b):
    overlap = np.maximum(0, np.minimum(a[2:], b[2:]) - np.maximum(a[:2], b[:2])).prod()
    return overlap / ((a[2:] - a[:2]).prod() + (b[2:] - b[:2]).prod() - overlap)


def _bins(rgb):
    r, g, b = np.moveaxis(rgb.astype(np.int32) // 32, -1, 0)
    return r * 64 + g * 8 + b


@dataclass
class _Mask:
    box: np.ndarray
    pixels: np.ndarray   # cropped to the half-open, integer xyxy box
    area: int
    colors: np.ndarray
    quality: float
    changed: float

    @property
    def center(self):
        return (self.box[:2] + self.box[2:]) / 2

    def fraction(self, bins):
        return np.square(self.colors[bins]).sum()

    def overlap(self, other, shift=(0, 0), *, containment=False):
        """Mask IoU with a possibly motion-compensated earlier observation."""
        origin = other.box[:2] + shift
        lo = np.maximum(self.box[:2], origin)
        hi = np.minimum(self.box[2:], other.box[2:] + shift)
        if (hi <= lo).any():
            return 0.0
        x, y = lo - self.box[:2]
        u, v = lo - origin
        w, h = hi - lo
        n = np.count_nonzero(self.pixels[y:y+h, x:x+w] & other.pixels[v:v+h, u:u+w])
        return n / (min(self.area, other.area) if containment else self.area + other.area - n)


def _detect(segment, i, frame, boxes, changed):
    size = frame.size
    prompts = []
    for box in boxes:
        box = np.clip(box, 0, size * 2)
        if np.all(box[2:] > box[:2]):
            prompts.append(box.tolist())
    if not prompts:
        return []
    rgb = np.asarray(frame)
    result = []
    for detection, _ in zip(segment(i, frame, prompts), prompts, strict=True):
        mask, quality = detection if isinstance(detection, tuple) else (detection, 1.0)
        if not 0 <= quality <= 1:
            raise ValueError("Invalid SAM mask confidence")
        mask = np.asarray(mask, dtype=bool)
        if mask.shape != rgb.shape[:2]:
            raise ValueError(f"Bad mask size at frame {i}: {mask.shape}")
        bounds = Image.fromarray(mask).getbbox()
        if bounds is None:
            continue
        x, y, r, b = bounds
        crop = mask[y:b, x:r].copy()
        pixels = rgb[y:b, x:r][crop]
        hist = np.bincount(_bins(pixels), minlength=512)
        support = changed[y:b, x:r][crop].mean()
        result.append(_Mask(np.array(bounds), crop, len(pixels), np.sqrt(hist / len(pixels)),
                            quality, support))
    return result


@dataclass
class _State:
    anchor: _Mask
    last: _Mask
    index: int
    velocity: np.ndarray

    @property
    def moving(self):
        return self.anchor.changed > .4 or self.last.changed > .4

    def shift(self, i):
        return np.rint(self.velocity * min(6, abs(i - self.index))).astype(int)

    def predict(self, i):
        return self.last.box + np.tile(self.shift(i), 2)

    def score(self, i, candidate, hint):
        # Keep a fixed appearance reference to limit drift after partial occlusions.
        color = max(candidate.colors @ self.anchor.colors, candidate.colors @ self.last.colors)
        area = min(candidate.area, self.anchor.area) / max(candidate.area, self.anchor.area)
        shift = self.shift(i)
        distance = np.linalg.norm(candidate.center - self.last.center - shift)
        proximity = np.exp(-distance / np.sqrt(self.anchor.area))
        overlap = candidate.overlap(self.last, shift)
        guidance = _iou(candidate.box, hint) if hint is not None else 0.0
        proximity = max(proximity, guidance)
        if abs(i - self.index) > 3 and area > .68 and color > .9 and candidate.quality > .7:
            # After a long absence the stale velocity estimate is no longer useful.
            proximity = max(proximity, .35)
        # A transparent object can be similar in color to the wall or floor.
        # Do not follow unchanged pixels away from the original observation.
        support = candidate.changed if self.moving else None
        if (support is not None and support < .22 and candidate.overlap(self.anchor) < .5
                and not (overlap > .75 and area > .80 and color > .90 and candidate.quality > .8)
                or candidate.area / candidate.pixels.size < .28 * self.anchor.area / self.anchor.pixels.size
                or color < .32 or area < .19 or proximity < .11
                or candidate.quality < .32 and guidance < .45):
            return 0.0
        score = (.30 * color + .16 * area + .23 * proximity + .15 * overlap
                 + .16 * candidate.quality)
        return score if support is None else .8 * score + .2 * support

    def search(self, i, frame, changed):
        """Re-prompt SAM near the best local window of anchor colors after a miss."""
        box = self.predict(i)
        extent = self.anchor.box[2:] - self.anchor.box[:2]
        lo = np.maximum(box[:2] - 2 * extent, 0)
        hi = np.minimum(box[2:] + 2 * extent, frame.size)
        if abs(i - self.index) > 3:
            lo, hi = np.zeros(2, dtype=int), np.array(frame.size)
        if np.any(hi - lo < extent):
            return self.last.box
        step = max(1, min(extent) // 12)
        patch = np.asarray(frame.crop((*lo, *hi)))[::step, ::step]
        bins = _bins(patch)
        # Downweight colors common in the search region (e.g. a transparent
        # container can show almost the same background as its surroundings).
        frequency = np.bincount(bins.ravel(), minlength=512) / bins.size
        weights = (self.anchor.colors / np.sqrt(frequency + 0.002))[bins]
        if self.moving:
            weights *= changed[lo[1]:hi[1]:step, lo[0]:hi[0]:step]
        summed = np.pad(weights.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
        w, h = extent // step
        totals = summed[h:, w:] - summed[:-h, w:] - summed[h:, :-w] + summed[:-h, :-w]
        y, x = np.unravel_index(totals.argmax(), totals.shape)
        corner = lo + np.array([x, y]) * step
        return np.r_[corner, corner + extent]

    def retry_boxes(self, i, frame, changed):
        yield self.search(i, frame, changed)
        center = self.last.center + self.shift(i)
        extent = self.last.box[2:] - self.last.box[:2]
        if self.moving:
            yield self.last.box
            yield self.anchor.box + np.tile(center - self.anchor.center, 2)
        # Cover a sudden change in direction or rotation even when box aspect
        # ratio changes substantially. SAM still supplies every visible pixel.
        if extent.max() > 1.5 * extent.min():
            yield np.r_[center - extent[::-1] / 2, center + extent[::-1] / 2]
            offset = np.zeros(2)
            offset[extent.argmin()] = extent.max() * .4
            for point in (center - offset, center + offset):
                yield np.r_[point - extent * .6, point + extent * .6]
        yield np.r_[center - extent, center + extent]


def _entry_signature(before, frame, anchor):
    """Identify colors shared by the incoming border patch and clear observation."""
    rgb = np.asarray(frame)
    moved = _changes(frame, np.array(before, dtype=np.int16))
    strip = max(1, min(frame.size) // 16)
    moved[strip:-strip, strip:-strip] = False
    if not moved.any():
        return None
    border = np.bincount(_bins(rgb[moved]), minlength=512) / moved.sum()
    background = np.bincount(_bins(np.asarray(before)).ravel(), minlength=512) / moved.size
    distinctive = np.square(anchor.colors) * border / (background + .001)
    bins = distinctive > max(.15, distinctive.max() * .2)
    return bins if anchor.fraction(bins) >= .08 else None


def _entry_prompts(frame, changed, bins, anchor):
    """Cover a distinctive patch, and the larger object extending towards the interior."""
    y, x = np.where(changed)
    match = bins[_bins(np.asarray(frame)[y, x])]
    if match.sum() < .005 * anchor.area:
        return []
    points = np.stack((x[match], y[match]), axis=1)
    center = np.median(points, axis=0)
    scale = np.sqrt(anchor.area)
    near = points[np.linalg.norm(points - center, axis=1) < scale * .8]
    if not len(near):
        return []
    lo, hi = np.quantile(near, [.02, .98], axis=0)
    axis = np.minimum(center, frame.size - center).argmin()
    inward = np.zeros(2)
    inward[axis] = np.sign(frame.size[axis] / 2 - center[axis]) * scale * 1.45
    rad = .36 * scale
    return [np.r_[lo - .1 * scale, hi + .1 * scale],
            np.r_[np.minimum(center, center + inward) - rad,
                  np.maximum(center, center + inward) + rad]]


def _assign(i, active, prompts, candidates, occupied, entrants):
    # SAM may return the same instance for multiple prompts, especially at contact.
    # Rank all ID/mask pairs and reserve a physical mask just once.
    pairs = []
    for name, state in active.items():
        for mask in candidates:
            score = state.score(i, mask, prompts[name].get(i))
            for other, bins in entrants.items():
                fraction = mask.fraction(bins)
                if name == other:
                    if fraction < .03 or mask.changed < .35:
                        score = 0
                    elif score or mask.area >= .05 * state.anchor.area and mask.quality >= .4:
                        # A partially entering object can be far from the later
                        # observation and have very little visible area.
                        score = (.45 * score + .25 * min(1, fraction / .12)
                                 + .15 * mask.quality + .15 * mask.changed)
                elif fraction > .12 and state.anchor.fraction(bins) < .04:
                    score = 0
            pairs.append((score, name, mask))
    matches = {}
    used = list(occupied)
    for score, name, mask in sorted(pairs, key=lambda row: -row[0]):
        if score < 0.52:
            break
        if name not in matches and not any(mask.overlap(m) > 0.6 for m in used):
            matches[name] = (mask, score)
            used.append(mask)
    return matches


def _reject_merged(group, entrants):
    """A larger merged mask can have low IoU while swallowing a smaller object."""
    rejected = []
    for name, (mask, score) in group.items():
        for other in entrants:
            if name == other or other not in group:
                continue
            incoming, confidence = group[other]
            if confidence <= score or mask.area > 6 * incoming.area:
                continue
            if (mask.overlap(incoming, containment=True) > .6
                    or (score < .65 and _iou(mask.box, incoming.box) > .1)
                    or (score < .7 and mask.area < .3 * mask.pixels.size and mask.changed < .6)):
                rejected.append(name)
                break
    return rejected


def _read(path, size):
    with Image.open(path) as image:
        if image.size != size:
            raise ValueError("Source frame dimensions changed")
        return image.convert("RGB")


def _changes(image, reference):
    # The fixed-camera pilot has an anonymous pre-motion reference. Compare
    # within this image only, never across clips or against an edited target.
    return np.abs(np.asarray(image) - reference).max(axis=2) > 20


def _seeds(frames, size, segment, prompts, visible, failures, reference):
    """Keep useful observations on both sides of abrupt motion or occlusion."""
    seeds, anchors = {}, {}
    for name, hints in prompts.items():
        options = []
        for i, box in hints.items():
            image = _read(frames[i], size)
            candidates = _detect(segment, i, image, [box], _changes(image, reference))
            mask = candidates[0] if candidates else None
            if (mask is None or _iou(mask.box, box) < .18 or mask.quality < .3
                    or any(mask.overlap(m) > .6 for m, _ in visible[i].values())):
                failures.append(dict(id=name, frame_index=i, reason="seed not matched"))
                continue
            # Prefer a clear, unoccluded shape. A sharp visual change at this
            # location often indicates contact or motion blur. A moving
            # instance with no stable anchors can still seed on its best box.
            fill = mask.area / mask.pixels.size
            j = i - 1 if i else min(1, len(frames) - 1)
            before = _read(frames[j], size).crop(tuple(mask.box))
            delta = np.abs(np.asarray(image.crop(tuple(mask.box)), dtype=np.int16) - np.asarray(before))
            stability = np.exp(-delta[mask.pixels].mean() / 20)
            confidence = .48 * _iou(mask.box, box) + .24 * mask.quality + .13 * fill + .15 * stability
            options.append((i, mask, confidence))
        if options:
            i, mask, score = max(options, key=lambda row: row[2])
            seeds[name] = (i, mask)
            anchors[name] = {}
            for j, candidate, confidence in options:
                # A weak intermediate box is still available as a prompt but
                # must not replace an established high-quality track.
                displaced = np.linalg.norm(candidate.center - mask.center) > np.sqrt(mask.area)
                extent = candidate.box[2:] - candidate.box[:2]
                rotated = np.max(extent / (mask.box[2:] - mask.box[:2])) > 1.5
                if (j == i or (confidence >= .67 and candidate.quality >= .55
                               and _iou(candidate.box, hints[j]) >= .52
                               and (displaced or rotated or confidence > .78))):
                    anchors[name][j] = candidate
                    visible[j][name] = (candidate, confidence)
    return seeds, anchors


def _intervals(frames, anchors, first):
    """Assign each frame to one anchor, respecting long stationary prefixes."""
    intervals = {}
    for name, observations in anchors.items():
        indices = sorted(observations)
        begin = first[name]
        for k, i in enumerate(indices):
            end = len(frames) - 1
            if k + 1 < len(indices):
                j = indices[k + 1]
                end = (i + j) // 2
                # When a body is initially at rest, use the pre-motion seed
                # until it leaves that position and track the fast action
                # backwards from the next clear view.
                box = tuple(observations[i].box)
                with Image.open(frames[i]) as frame:
                    patch = np.array(frame.crop(box).resize((24, 24)), dtype=np.int16)
                for t in range(j - 1, end, -1):
                    with Image.open(frames[t]) as frame:
                        current = np.array(frame.crop(box).resize((24, 24)))
                    if (np.abs(current - patch).max(axis=2) > 20).mean() <= .20:
                        end = t
                        break
            intervals[name, i] = begin, end
            begin = end + 1
    return intervals


def _reuse(previous, names, visible, size, out):
    """Reuse a complete prior pass only if its masks do not compete with new IDs."""
    expected = {(name, i) for name in names for i in range(len(visible))}
    out.mkdir(parents=True, exist_ok=True)
    # Do not leave stale PNGs in the full-pass output if a later frame conflicts.
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        for name in names:
            (stage / "masks" / name).mkdir(parents=True)
        try:
            prior = json.loads((previous / "tracks.json").read_text())
            if (prior["schema_version"] != 1 or not isinstance(prior["failures"], list)
                    or not prior["seed_frames"].keys() <= names
                    or not prior["anchor_frames"].keys() <= names):
                return None
            for row in prior["tracks"]:
                name, i = row["id"], row["frame_index"]
                expected.remove((name, i))
                if type(i) is not int or not 0 <= row["confidence"] <= 1:
                    return None
                if row["status"] != "visible":
                    if (row["mask_path"] is not None
                            or row["status"] not in ("unknown", "out_of_view", "occluded")):
                        return None
                    continue
                path = f"masks/{name}/{i:05d}.png"
                box = np.asarray(row["bbox_px"])
                if (row["mask_path"] != path or box.shape != (4,) or len(row["center_px"]) != 2
                        or np.any(box[:2] < 0) or np.any(box[2:] > size) or np.any(box[2:] <= box[:2])):
                    return None
                data = (previous / path).read_bytes()
                with Image.open(BytesIO(data)) as im:
                    if im.size != size or im.mode != "L" or im.format != "PNG":
                        return None
                    # Most pairs are spatially disjoint. Only decode the old
                    # pixels when they could claim the same physical mask.
                    candidates = [m for m, _ in visible[i].values() if _iou(m.box, box) > 0]
                    if candidates:
                        pixels = np.asarray(im)
                        area = np.count_nonzero(pixels)
                        for m in candidates:
                            x, y, r, b = m.box
                            overlap = np.count_nonzero(pixels[y:b, x:r][m.pixels])
                            if overlap > .6 * (area + m.area - overlap):
                                return None
                    else:
                        im.verify()
                (stage / path).write_bytes(data)
        except OSError as exc:
            if exc.errno is not None and not isinstance(exc, FileNotFoundError):
                raise  # A write failure or a storage outage cannot be fixed by re-tracking.
            return None
        except (ValueError, KeyError, TypeError, AttributeError, SyntaxError):
            return None
        if expected:
            return None
        (stage / "masks").rename(out / "masks")
    return prior


def track(frames: list[Path], inventory: dict, out: Path, segment, *, previous=None, added_ids=()) -> dict:
    """segment(index, RGB image, boxes) returns masks or (mask, IoU estimate) pairs.

    Each ID propagates both ways from its strongest observations. Use a fresh
    staging directory for each invocation.
    """
    if not frames:
        raise ValueError("No source frames")
    with Image.open(frames[0]) as first:
        size = first.size
        reference = np.array(first.convert("RGB"), dtype=np.int16)
    prompts, first = _prompts(inventory, len(frames), size)
    order = {name: index for index, name in enumerate(prompts)}
    added = set(added_ids)
    # Incoming color signatures influence *every* candidate in _assign.
    # Preserve the joint pass if any object enters after the first frame.
    incremental = previous is not None and bool(added) and added < prompts.keys() and not any(first.values())
    if incremental:
        prompts = {name: hints for name, hints in prompts.items() if name in added}
        first = {name: first[name] for name in prompts}
    visible = [{} for _ in frames]
    failures = []
    seeds, anchors = _seeds(frames, size, segment, prompts, visible, failures, reference)
    intervals = _intervals(frames, anchors, first)
    signatures = {}
    for name, start in first.items():
        if start and name in anchors and start < min(anchors[name]):
            bins = _entry_signature(_read(frames[start - 1], size), _read(frames[start], size),
                                    seeds[name][1])
            if bins is not None:
                signatures[name] = bins
    missing = {(name, i): "out_of_view" for name, start in first.items() for i in range(start)}

    for direction in (1, -1):
        states = {(name, i): _State(mask, mask, i, np.zeros(2))
                  for name, observations in anchors.items() for i, mask in observations.items()}
        for i in range(len(frames))[::direction]:
            active = {name: state for (name, key), state in states.items()
                      if intervals[name, key][0] <= i <= intervals[name, key][1]
                      and (i - key) * direction > 0}
            if not active:
                continue
            image = _read(frames[i], size)
            changed = _changes(image, reference)
            boxes = [state.predict(i) for state in active.values()]
            boxes.extend(prompts[name][i] for name in active if i in prompts[name])
            entrants = {name: bins for name, bins in signatures.items()
                        if first[name] <= i < min(anchors[name])}
            for name, bins in entrants.items():
                if name in active:
                    boxes.extend(_entry_prompts(image, changed, bins, active[name].anchor))
            candidates = _detect(segment, i, image, boxes, changed)
            occupied = [m for m, _ in visible[i].values()]
            matches = _assign(i, active, prompts, candidates, occupied, entrants)
            retry = [state for name, state in active.items()
                     if name not in matches or matches[name][1] < .82]
            if retry:
                boxes = [box for state in retry for box in state.retry_boxes(i, image, changed)]
                candidates.extend(_detect(segment, i, image, boxes, changed))
                matches = _assign(i, active, prompts, candidates, occupied, entrants)
            visible[i].update(matches)
            for name, state in active.items():
                if name in matches:
                    mask, _ = matches[name]
                    state.velocity = (mask.center - state.last.center) / abs(i - state.index)
                    state.last, state.index = mask, i
                else:
                    last = state.last.box
                    prediction = state.predict(i)
                    boundary = (np.any(last[:2] <= 1) or np.any(last[2:] >= np.array(size) - 1)
                                or np.any(prediction[2:] <= 0) or np.any(prediction[:2] >= size))
                    missing[name, i] = "out_of_view" if boundary else "unknown"
                    failures.append(dict(id=name, frame_index=i, reason="unmatched after re-detection"))

    # Check the joined directions after propagation so early uncertain masks
    # never become apparent observations of two different bodies.
    for i, group in enumerate(visible):
        entrants = [k for k in signatures if first[k] <= i < min(anchors[k])]
        for name in _reject_merged(group, entrants):
            del group[name]
            missing[name, i] = "unknown"
            failures.append(dict(id=name, frame_index=i, reason="ambiguous mask at entry"))

    prior = None
    if incremental:
        prior = _reuse(Path(previous), order.keys() - added, visible, size, out)
        if prior is None:
            print("[SAM 3] prior tracks incomplete or masks compete, tracking all IDs", flush=True)
            return track(frames, inventory, out, segment)
        print(f"[SAM 3] reused {len(order) - len(added)} tracks, added {len(added)}", flush=True)
    rows = []
    for name in prompts:
        observed = [i for i, group in enumerate(visible) if name in group]
        # Bound short gaps by real detections. Never synthesize a mask in the gap.
        for start, end in zip(observed, observed[1:]):
            if end - start <= 5:
                for i in range(start + 1, end):
                    if missing.get((name, i)) == "unknown":
                        missing[name, i] = "occluded"
        folder = out / "masks" / name
        folder.mkdir(exist_ok=True, parents=True)
        for i, group in enumerate(visible):
            row = dict(frame_index=i, id=name, status=missing.get((name, i), "unknown"),
                       confidence=0.0, bbox_px=None, center_px=None, mask_path=None, present=None)
            if name in group:
                mask, score = group[name]
                path = folder / f"{i:05}.png"
                full = Image.new("L", size)
                full.paste(Image.fromarray(mask.pixels.astype("uint8") * 255), tuple(mask.box[:2]))
                full.save(path)
                row.update(status="visible", confidence=round(float(score), 4), present=True,
                           bbox_px=mask.box.tolist(), center_px=mask.center.tolist(),
                           mask_path=path.relative_to(out).as_posix())
            rows.append(row)
    anchor_frames = {name: sorted(items) for name, items in anchors.items()}
    seed_frames = {name: i for name, (i, _) in seeds.items()}
    if prior is not None:
        rows.extend(prior["tracks"])
        failures = prior["failures"] + failures
        anchor_frames = prior["anchor_frames"] | anchor_frames
        seed_frames = prior["seed_frames"] | seed_frames
    rows.sort(key=lambda row: (row["frame_index"], order[row["id"]]))
    return dict(schema_version=1, tracks=rows, failures=failures,
                anchor_frames=anchor_frames, seed_frames=seed_frames)


class _SAM3:
    """One model per worker. A re-detection on the same frame reuses its features."""

    def __init__(self, model):
        self.processor, self.tracker, self.device = model
        self.index = None

    def __call__(self, i, frame, boxes):
        if self.index != i:
            inputs = self.processor(images=frame, return_tensors="pt").to(self.device)
            self.features = self.tracker.get_image_embeddings(inputs["pixel_values"])
            self.index = i
        prompts = self.processor(original_sizes=[[frame.height, frame.width]],
                                 input_boxes=[boxes], return_tensors="pt")
        result = self.tracker(image_embeddings=self.features,
                              input_boxes=prompts["input_boxes"].to(self.device),
                              multimask_output=False)
        masks = self.processor.post_process_masks(result.pred_masks.cpu(), prompts["original_sizes"])[0]
        if tuple(masks.shape) != (len(boxes), 1, frame.height, frame.width):
            raise RuntimeError(f"Unexpected SAM 3 output shape {tuple(masks.shape)}")
        return zip(masks[:, 0].numpy(), result.iou_scores.flatten().tolist(), strict=True)


def load_model(job):
    return segmentation.load_tracker(job["model"], job["device"])


def run(job, model=None):
    import torch

    torch.set_num_threads(2)
    torch.manual_seed(job["seed"])
    out = Path(job["out"])
    with torch.inference_mode():
        # Embeddings are clip-specific. Keep only the processor and network resident.
        segment = _SAM3(load_model(job) if model is None else model)
        tracks = track([Path(p) for p in job["frames"]], job["inventory"], out, segment,
                       previous=job.get("previous"), added_ids=job.get("added_ids", ()))
        write_json(out / "tracks.json", tracks)


if __name__ == "__main__":
    run(json.load(sys.stdin))
