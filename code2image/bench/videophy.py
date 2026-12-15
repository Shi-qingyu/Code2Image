"""Single-GPU adapter for the official VideoPhy-1 VideoCon-Physics scripts."""

import csv
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory


def _read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.reader(stream, strict=True))


def _write(path, records):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["videopath", "caption"])
        writer.writerows(records)


def evaluate(rows: list[dict], repo: Path, checkpoint: Path, python: str,
             gpu: str, batch_size: int) -> list[dict]:
    """Return continuous PC and SA probabilities in the original video order.

    Supports Hritikbansal/videophy at 01d366c979e4a82875852adbf427ccc036e7373a.
    The scorer runs under its own Python interpreter, isolated from H3.
    """
    if not rows:
        return []
    if batch_size < 1 or not str(gpu).strip() or "," in str(gpu):
        raise ValueError("VideoPhy needs a positive batch size and a single GPU per worker")

    prepare = repo / "utils/prepare_data.py"
    infer = repo / "videocon/training/pipeline_video/entailment_inference.py"
    for path in (prepare, infer, checkpoint / "config.json"):
        if not path.is_file():
            raise FileNotFoundError(f"Missing VideoPhy file: {path}")
    videos = [str(row["video"]) for row in rows]
    for video in videos:
        if not Path(video).is_file():
            raise FileNotFoundError(f"Missing input video: {video}")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))

    # The official writer appends headerless rows. A fresh directory keeps
    # parallel runs and retries from accidentally incorporating stale scores.
    with TemporaryDirectory(prefix="videophy-") as tmp:
        folder = Path(tmp)
        raw, combined, output = folder / "raw.csv", folder / "both.csv", folder / "scores.csv"
        _write(raw, zip(videos, (row["caption"] for row in rows)))
        subprocess.run([python, prepare, "--input_csv", raw, "--output_folder", folder],
                       env=env, check=True)

        # Both tasks use the same model. Concatenate official templates to
        # load the checkpoint once per worker and keep the last small batch.
        expected = []
        for filename in ("physics_testing.csv", "sa_testing.csv"):
            table = _read(folder / filename)
            if (not table or table[0] != ["videopath", "caption"]
                    or any(len(record) != 2 or not record[1] for record in table[1:])
                    or [record[0] for record in table[1:]] != videos):
                raise ValueError(f"VideoPhy {filename} does not match the input videos")
            expected.extend(table[1:])
        _write(combined, expected)
        subprocess.run([python, infer, "--input_csv", combined, "--checkpoint", checkpoint,
                        "--output_csv", output, "--batch_size", str(batch_size)],
                       env=env, check=True)

        scores = _read(output)
        if len(scores) != len(expected):
            raise ValueError(f"VideoPhy returned {len(scores)} scores, expected {len(expected)}")
        results = [{} for _ in rows]
        for i, (record, pair) in enumerate(zip(scores, expected)):
            if len(record) != 3 or record[:2] != pair:
                raise ValueError(f"VideoPhy score row {i} has a mismatched video or prompt")
            score = float(record[2])
            if not 0 <= score <= 1:
                raise ValueError(f"Invalid VideoPhy probability at row {i}: {score}")
            task, index = divmod(i, len(rows))
            results[index][("pc", "sa")[task]] = score
        return results
