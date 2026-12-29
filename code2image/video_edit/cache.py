"""Publish stage receipts last so interrupted runs cannot hit a partial cache."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from threading import Lock
import time

from ..runtime import write_json

_manifest_lock = Lock()

# Exact revisions before/after introducing process reuse. A validated past full
# SAM pass can still supply the complete tracks for a scene. Only accept in this
# direction: a new partial pass must never masquerade as an old full pass.
_PREVIOUS_WORKER = {
    # Qwen observation, SAM 3 tracking, H3 draft initialization, H3 dual references.
    "e64ecb7330ee1a57b1e243225c6e448fb31f07561a53d73cb331f713b0a8ba6d":
        "ca027c382fe29dd476abd8cff0e64b76bc0114f04d9d304fb04dc1d78252120e",
    "b7541798a7117ea2e8ad29d1b6e6ab4a138e4f714773129fece501944582d9d0":
        "f5de83455e4c62c713ef2a9fe6e368a056bd9e50b63c0d76d57b9fc3501ad6d3",
    "39ae31dee19aed4621fd5b80b27de012b1a4ab3000a24b1ac18d45e275d6d07d":
        "a81dda592f80168eab77afcf22b2237f7d905c4f8769ce6b5291ed66898ab37b",
    "d620a0af80c3223e4fcaf6f30ac8ff63ae3a423ffe90a674b34676eb21136b98":
        "0d53cc9fb9f658306b74acb6940e2d6110fdb157d14334bfde1461d8736ddd96",
}


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def signature(data) -> str:
    return hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest()


def read(path):
    return json.loads(path.read_text("utf-8"))


def _artifacts(folder, names):
    files = []
    for name in names:
        path = folder / name
        paths = sorted(path.rglob("*")) if path.is_dir() else [path]
        if not paths:
            raise ValueError(f"Empty artifact {name}")
        for item in paths:
            if item.is_symlink():
                raise ValueError(f"Unexpected symlink in {name}")
            if not item.is_dir():
                files.append(item)
    if len(files) < 32:
        return {str(p.relative_to(folder)): digest(p) for p in files}
    # Network metadata reads dominate verification for hundreds of small masks.
    with ThreadPoolExecutor(max_workers=4) as pool:
        return {str(p.relative_to(folder)): h for p, h in zip(files, pool.map(digest, files), strict=True)}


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
            key, config = self.key, self.record["config"]
            if cached["signature"] != key:
                previous = _PREVIOUS_WORKER.get(config.get("code"))
                if not previous:
                    return False
                config = dict(config, code=previous)
                key = signature([self.name, self.record["inputs"], config])
                if cached["signature"] != key:
                    return False
            if _artifacts(self.folder, self.outputs) != cached["sha256"]:
                return False
            # Downstream stages key on the exact receipt that produced these artifacts.
            self.key = key
            self.record.update(signature=key, config=config)
            return True
        except (OSError, ValueError, KeyError, TypeError):
            return False

    def log(self, status, reason=None):
        print(f"{self.record['subject']} {self.name}: {status}" + (f" ({reason})" if reason else ""),
              flush=True)
        if not self.dry:
            self.root.mkdir(parents=True, exist_ok=True)
            entry = dict(self.record, status=status, reason=reason, time_ns=time.time_ns())
            with _manifest_lock, (self.root / "manifest.jsonl").open("a", encoding="utf-8") as out:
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
