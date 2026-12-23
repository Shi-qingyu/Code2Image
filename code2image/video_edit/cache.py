"""Publish stage receipts last so interrupted runs cannot hit a partial cache."""

from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import time

from ..runtime import write_json


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def signature(data) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(path.read_text("utf-8"))


def _artifacts(folder, names):
    files = {}
    for name in names:
        path = folder / name
        paths = sorted(path.rglob("*")) if path.is_dir() else [path]
        if not paths:
            raise ValueError(f"Empty artifact {name}")
        for item in paths:
            if item.is_symlink():
                raise ValueError(f"Unexpected symlink in {name}")
            if not item.is_dir():
                files[str(item.relative_to(folder))] = digest(item)
    return files


class Stage:
    def __init__(self, root, folder, name, inputs, config, outputs, *, dry=False):
        self.root, self.folder, self.name = root, folder, name
        self.dry, self.outputs = dry, outputs
        self.receipt = folder / ".stages" / (name + ".json")
        self.key = signature([name, inputs, config])
        self.record = dict(stage=name, subject=str(folder.relative_to(root)),
                           inputs=inputs, config=config, signature=self.key, artifacts=outputs)

    def hit(self):
        try:
            cached = read(self.receipt)
            return (cached["signature"] == self.key
                    and _artifacts(self.folder, self.outputs) == cached["sha256"])
        except (OSError, ValueError, KeyError, TypeError):
            return False

    def log(self, status, reason=None):
        print(f"{self.record['subject']} {self.name}: {status}" + (f" ({reason})" if reason else ""),
              flush=True)
        if not self.dry:
            self.root.mkdir(parents=True, exist_ok=True)
            entry = dict(self.record, status=status, reason=reason, time_ns=time.time_ns())
            with (self.root / "manifest.jsonl").open("a", encoding="utf-8") as out:
                out.write(json.dumps(entry, ensure_ascii=False, allow_nan=False) + "\n")

    def save_attempts(self, attempts):
        if attempts.is_dir():
            target = self.folder / "attempts" / self.name / str(time.time_ns())
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copytree(attempts, target)

    @contextmanager
    def publish(self):
        """Stage on the destination filesystem. Move an older directory out of the way."""
        self.folder.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=self.folder) as tmp:
            work = Path(tmp)
            try:
                yield work
                hashes = _artifacts(work, self.outputs)
                written = work / "receipt.json"
                write_json(written, dict(self.record, sha256=hashes))
                self.receipt.parent.mkdir(exist_ok=True)
                for name in self.outputs:
                    dest = self.folder / name
                    if dest.is_dir():
                        dest.replace(work / ("old-" + name))
                    os.replace(work / name, dest)
                written.replace(self.receipt)
            except Exception as exc:
                self.log("failed", str(exc))
                raise
            finally:
                self.save_attempts(work / "attempts")
        self.log("complete")
