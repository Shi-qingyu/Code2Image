"""Make a local inference config from the official SAM 3D Objects downloads."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml


def prepare(repo):
    root = repo / "checkpoints"
    src = root / "hf-download/checkpoints"
    target = root / "hf"
    if target.exists():
        raise FileExistsError(f"refusing to replace existing configuration {target}")
    for path in (root / "moge-vitl/model.pt", root / "dinov2/hubconf.py"):
        if not path.is_file():
            raise FileNotFoundError(path)
    # The worker always runs from the official repo, even on another node.
    config = yaml.safe_load((src / "pipeline.yaml").read_text())
    config["depth_model"]["model"]["pretrained_model_name_or_path"] = "checkpoints/moge-vitl/model.pt"
    with TemporaryDirectory(dir=root) as temp:
        stage = Path(temp) / "hf"
        stage.mkdir()
        for key, name in config.items():
            if not key.endswith(("_config_path", "_ckpt_path")):
                continue
            if not isinstance(name, str) or Path(name).name != name or not (src / name).is_file():
                raise ValueError(f"missing or unexpected checkpoint {name!r}")
            if name not in ("ss_generator.yaml", "slat_generator.yaml"):
                (stage / name).symlink_to(Path("../hf-download/checkpoints") / name)
                continue
            generator = yaml.safe_load((src / name).read_text())
            embedders = generator["module"]["condition_embedder"]["backbone"]["embedder_list"]
            for model, _ in embedders:
                if model.get("dino_model") == "dinov2_vitl14_reg":
                    # Both generator checkpoints contain the full DINOv2 state dict.
                    model.update(source="local", repo_or_dir="checkpoints/dinov2",
                                 backbone_kwargs={"pretrained": False})
            (stage / name).write_text(yaml.safe_dump(generator, sort_keys=False))
        (stage / "pipeline.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
        stage.rename(target)
    return target / "pipeline.yaml"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=Path("third_party/sam-3d-objects"))
    print(prepare(parser.parse_args().repo.resolve()))
