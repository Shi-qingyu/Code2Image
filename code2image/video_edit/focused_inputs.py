"""Read-only source views for reviewed tracks, including previously frozen runs."""

from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from .cache import read


def published_review(source):
    receipt = source / ".stages/assets.json"
    if receipt.is_file() and "focused_tracks" in read(receipt)["artifacts"]:
        return source / "focused_tracks"
    return None


@contextmanager
def source_view(source, review):
    """Expose corrected masks to readers without changing the raw SAM stage."""
    if review is None:
        yield source
        return
    with TemporaryDirectory() as tmp:
        view = Path(tmp)
        for name in (
            "frames",
            "frames.json",
            "scene_plan.json",
            "inventory.json",
            "initial",
            "keyframes",
            "scene_assets.json",
        ):
            if (source / name).exists():
                (view / name).symlink_to((source / name).resolve())
        for name in ("tracks.json", "masks", "report.json", "erase"):
            if (review / name).exists():
                (view / name).symlink_to((review / name).resolve())
        yield view


@contextmanager
def render_source(source):
    """Old direct runs may have frozen an incorrect ID. Repair a temporary copy only."""
    from .focused_tracks import candidates, repair

    with TemporaryDirectory() as tmp:
        review = published_review(source)
        if review is None and (source / "scene_plan.json").is_file() and candidates(source):
            review = Path(tmp) / "review"
            review.mkdir()
            repair(source, review)
        with source_view(source, review) as view:
            yield view, read(review / "report.json")["repairs"] if review else []
