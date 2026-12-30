"""Infer and replay contact-triggered starts in image space, independent of object labels."""

import numpy as np

from .data import boxes


def _gap(track, fixed):
    """Signed separation of xyxy boxes. A negative value denotes overlap."""
    return np.maximum(track[:, :2] - fixed[2:], fixed[:2] - track[:, 2:]).max(axis=1)


def _starts(track, history):
    """Find sustained departures from rest, including changes in extent such as tipping."""
    n = len(track)
    # Don't infer rest through an occlusion or from just two coincident observations.
    steps = np.abs(np.diff(track, axis=0)).max(axis=1)
    for index in np.flatnonzero(steps > .25):
        t = int(index)
        if t < 2 or t >= n-2:
            continue
        before = track[max(0, t-history):t+1]
        future = track[t+1:min(t+history+1, n)]
        if not np.isfinite(before).all() or not np.isfinite(future[:2]).all():
            continue
        size = min(track[t, 2:] - track[t, :2])
        noise = np.clip(.03 * size, .5, 4.)
        if np.max(np.ptp(before, axis=0)) > noise:
            continue
        displacement = np.max(np.abs(future - track[t]), axis=1)
        if displacement[0] <= noise * .5 or displacement[1] <= noise:
            continue
        if np.count_nonzero(displacement > 1.5 * noise) < 2:
            continue
        # An oscillating segmentation boundary alone is weak evidence of a launch.
        if np.abs(np.nanmedian(future - track[t], axis=0)).max() <= 1.5 * noise:
            continue
        yield t


def _approach(track, rest, t, history):
    """Require an incoming edge that closes a gap near the observed launch."""
    # Allow the silhouettes to start overlapping shortly before the receiver moves.
    first = max(0, t-history-2)
    window = track[first:t+2]
    if not np.isfinite(window).all():
        return None
    gap = _gap(window, rest)
    nearest = int(np.argmin(gap[-3:])) + len(gap) - 3
    other = window[nearest]
    axis = np.argmax(np.maximum(other[:2] - rest[2:], rest[:2] - other[2:]))
    size = min(rest[axis+2] - rest[axis], other[axis+2] - other[axis])
    closing = gap[0] - gap[nearest]
    # Allow projection / sampling error, bounded by the smaller object's size.
    tolerance = max(1., min(.35 * size, .10 * size + .5 * np.max(-np.diff(gap))))
    if gap[nearest] > tolerance or gap[0] < -.1 * size or closing < max(1., .08 * size):
        return None
    if gap[max(0, nearest-2):nearest].max() <= gap[nearest]:
        return None
    return dict(gap_px=round(float(gap[nearest]), 2), closing_px=round(float(closing), 2))


def infer_contacts(source, fps=24):
    """Return time-ordered hypotheses. Only boxes and circles can be passive receivers."""
    history = max(3, round(fps * .2))
    tracks = {k: boxes(a).astype(float) for k, a in source.items() if a.ndim == 2}
    events = []
    for receiver, track in tracks.items():
        last = -history
        for t in _starts(track, history):
            if t - last < history:
                continue
            drivers = {}
            for key, other in tracks.items():
                if key == receiver:
                    continue
                evidence = _approach(other, track[t], t, history)
                if evidence:
                    drivers[key] = evidence
            if drivers:
                events.append(dict(frame=t, receiver=receiver, drivers=drivers))
                last = t
    return sorted(events, key=lambda e: (e["frame"], e["receiver"]))


def downstream(events, roots, start):
    """The eligible response set is separate from the directly edited objects."""
    affected = set(roots)
    for event in events:
        if event["frame"] >= start and affected.intersection(event["drivers"]):
            affected.add(event["receiver"])
    return sorted(affected.difference(roots))


def _trigger(key, t, rest, source, target, removals, history):
    """Classify the edited approach without confusing tracking gaps with deletion."""
    if removals.get(key, t+1) <= t:
        return "removed"
    if np.array_equal(source[key][:t+1], target[key][:t+1], equal_nan=True):
        return "preserved"
    edited = boxes(target[key])
    if _approach(edited, rest, t, history):
        return "preserved"
    if not np.isfinite(edited[max(0, t-history-2):t+2]).all():
        return "uncertain"
    # An earlier/later contact may require retiming. Do not erase that response.
    for other in range(2, len(edited)-1):
        if _approach(edited, rest, other, history):
            return "retimed"
    return "missed"


def resolve(source, target, info):
    """Propose a correction and report unhandled consequences on the supplied candidate.

    Work on copies in event order so a canceled launch also removes its outgoing impacts.
    An explicit new response, a surviving driver, or missing evidence wins over prediction.
    """
    video = info["video"]
    fps = video.get("fps", 24)
    history = max(3, round(fps * .2))
    events = info.get("contact_events")
    if events is None:
        events = infer_contacts(source, fps)
    objects = {o["key"]: o for o in info["objects"]}
    removals = {k: o["remove_from"] for k, o in objects.items() if "remove_from" in o}
    result = {k: a.copy() for k, a in target.items()}
    report = dict(events=[], violations=[])
    for event in events:
        t, key = event["frame"], event["receiver"]
        end = removals.get(key, len(source[key]))
        if end <= t+1:
            continue
        rest = boxes(result[key])[t]
        causes = {driver: _trigger(driver, t, rest, source, result, removals, history)
                  for driver in event["drivers"]}
        # A redirected or newly inserted object may supply the missing impulse.
        if "preserved" not in causes.values():
            for driver, track in result.items():
                if driver == key or driver in causes or track.ndim != 2:
                    continue
                if not np.array_equal(track[:t+2], source[driver][:t+2], equal_nan=True):
                    if _approach(boxes(track), rest, t, history):
                        causes[driver] = "replacement"
        row = dict(frame=t, receiver=key, drivers=causes)
        report["events"].append(row)
        if {"preserved", "replacement"}.intersection(causes.values()):
            row["response"] = "supported"
            continue
        if any(s in ("uncertain", "retimed") for s in causes.values()):
            row["response"] = "review"
            continue
        if not objects[key].get("editable", True):
            row["response"] = "locked"
            continue
        # Preserve missing observations. A later impact is evaluated separately.
        stop = next((e["frame"] + 1 for e in events
                     if e["receiver"] == key and e["frame"] > t), end)
        stop = min(stop, end)
        window = slice(t+1, stop)
        observed = np.isfinite(source[key][window]).all(axis=1)
        old = source[key][window][observed]
        new = result[key][window][observed]
        if not len(old):
            row["response"] = "review"
            continue
        if np.array_equal(new, np.broadcast_to(result[key][t], new.shape), equal_nan=True):
            row["response"] = "held"
            continue
        # Compare the actual launch relative to its baseline. Changing a distant
        # frame or translating the whole track cannot explain the copied impulse.
        launch = old[:history] - source[key][t]
        proposed = new[:history] - result[key][t]
        if not np.allclose(launch, proposed, atol=.25, rtol=.01):
            row["response"] = "edited"
            continue
        row["response"] = "unsupported"
        report["violations"].append(dict(frame=t, receiver=key, drivers=causes,
                                         message="Source launch copied after losing its incoming impact"))
        result[key][window][observed] = result[key][t]
    return result, report
