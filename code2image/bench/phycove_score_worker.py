"""One long-lived PhyCoVE judge per device group. No SGLang dependency."""

import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from ..runtime import write_json


def save(path, record):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as tmp:
        staged = Path(tmp) / path.name
        write_json(staged, record)
        staged.replace(path)


def decode(ffmpeg, video):
    import numpy as np

    # Align by timestamp. In particular, never compress H3's extra tail into
    # the 4-second reference clip, or pad a truncated candidate to pass.
    proc = subprocess.run([
        ffmpeg, "-nostdin", "-v", "error", "-xerror", "-threads", "2", "-i", str(video),
        "-map", "0:v:0", "-an", "-vf", "setpts=PTS-STARTPTS,fps=24,scale=640:360:flags=lanczos",
        "-threads", "1", "-frames:v", "96", "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
    ], capture_output=True, timeout=120)
    if proc.returncode:
        raise ValueError(f"FFmpeg failed for {video}: {proc.stderr.decode(errors='replace')[-500:]}")
    if len(proc.stdout) != 96 * 360 * 640 * 3:
        raise ValueError(f"Expected 96 frames at 24 fps in {video}")
    return np.frombuffer(proc.stdout, dtype=np.uint8).reshape(96, 360, 640, 3)


def score_case(row, job, judge):
    from .phycove_cf_proxy import score as proxy

    folder = Path(job["out"]) / "cases" / row["id"]
    frames = {}
    results = {}
    for axis in row["pending"]:
        record = dict(id=row["id"], axis=axis, signature=row["keys"][axis], attempt=row["attempt"])
        try:
            # Decode a clip at most once, even when both judge passes are pending.
            roles = ("candidate",) if axis == "pc" else ("source", "target", "candidate")
            for role in roles:
                if role not in frames:
                    frames[role] = decode(job["ffmpeg"], row[role])
            if axis == "cf_proxy":
                arrays = (frames[k][:, ::2, ::2] for k in roles)
                result = proxy(*arrays, onset=row["onset"])
            else:
                # Never give the PC pass a reference, the edit instruction, or EA feedback.
                pc = axis == "pc"
                for attempt in range(job["retries"] + 1):
                    try:
                        result = judge.score(axis, None if pc else frames["source"],
                                             None if pc else frames["target"], frames["candidate"],
                                             "" if pc else row["instruction"], row["onset"])
                        value = result["score"]
                        if type(value) is not int or not 1 <= value <= 5:
                            raise ValueError("Judge score must be an integer from 1 to 5")
                        break
                    except Exception:
                        if attempt == job["retries"]:
                            raise
                        time.sleep(2 ** attempt)
            record.update(result=result)
            results[axis] = result["cf_proxy" if axis == "cf_proxy" else "score"]
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {str(exc)[:700]}"
            results[axis] = record["error"]
        save(folder / f"{axis}.json", record)
    return results


def run(job):
    judge = None
    if any(axis != "cf_proxy" for item in job["items"] for axis in item["pending"]):
        from .phycove_score_judge import Judge
        judge = Judge(job["judge"], job["model"], job["effort"], Path(job["repo"]))
    for i, row in enumerate(job["items"], 1):
        scores = score_case(row, job, judge)
        print(f"[{job['group']} {i}/{len(job['items'])}] {row['id']} {scores}", flush=True)


if __name__ == "__main__":
    run(json.load(sys.stdin))
