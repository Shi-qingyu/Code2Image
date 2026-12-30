"""Call-level evidence for the two SAM workers, without importing their GPU stacks."""

from contextlib import contextmanager, suppress
from hashlib import blake2b
from itertools import count
from pathlib import Path

import numpy as np
from PIL import Image

from ...runtime import write_json


def _array(value):
    if hasattr(value, "detach"):
        value = value.detach().cpu()
        if str(value.dtype) == "torch.bfloat16":
            value = value.float()
        value = value.numpy()
    data = np.asarray(value)
    if data.dtype.kind not in "biuf":
        raise TypeError("Expected a numeric array")
    return data


class _Archive:
    def __init__(self, root, stage):
        self.calls = Path(root) / stage / "calls"
        self.calls.mkdir(parents=True, exist_ok=True)
        last = max((int(p.name) for p in self.calls.iterdir() if p.name.isdecimal()), default=-1)
        self.numbers = count(last + 1)
        self.context = {}
        self.files = {}

    @contextmanager
    def call(self, operation):
        for i in self.numbers:
            folder = self.calls / f"{i:04d}"
            try:
                folder.mkdir()
                break
            except FileExistsError:
                continue
        inputs, outputs = folder / "input", folder / "output"
        inputs.mkdir()
        outputs.mkdir()

        def status(state, **extra):
            tmp = folder / ".status.tmp"
            write_json(tmp, dict(operation=operation, status=state, **extra))
            tmp.replace(folder / "status.json")

        status("started")
        try:
            yield inputs, outputs
        except BaseException as error:
            # Keep the model exception intact. Its message may include private paths.
            with suppress(OSError):
                status("error", error_type=type(error).__name__)
            raise
        status("ok")

    def save(self, path, data):
        # A re-detection or another instance from the same view still gets a
        # complete input directory. Reuse file contents, never model responses.
        a = np.ascontiguousarray(data)
        key = (path.suffix, a.shape, a.dtype.str, blake2b(a, digest_size=20).digest())
        if key in self.files:
            with suppress(OSError):
                path.hardlink_to(self.files[key])
                return
        if path.suffix == ".npy":
            np.save(path, a, allow_pickle=False)
        else:
            Image.fromarray(a).save(path)
        self.files[key] = path

    def pointmap(self, folder, data, *, chw=False):
        if data is None:
            return None
        native = _array(data)
        # The depth predictor emits CHW. The reconstruction call takes HWC.
        xyz = np.moveaxis(native, 0, -1) if chw and native.shape[0] == 3 else native
        self.save(folder / "pointmap.npy", xyz)
        info = dict(native_shape=list(native.shape), stored_shape=list(xyz.shape),
                    dtype=str(xyz.dtype), file="pointmap.npy")
        if xyz.ndim == 3 and xyz.shape[-1] == 3:
            z = xyz[..., 2]
            valid = np.isfinite(z)
            depth = np.zeros(z.shape, np.uint8)
            if valid.any():
                values = z[valid].astype(float)
                lo, hi = np.percentile(values, [2, 98])
                info["depth_preview_range"] = [float(lo), float(hi)]
                depth[valid] = 1 + 254 * np.clip((values-lo) / max(hi-lo, 1e-12), 0, 1)
            self.save(folder / "depth.png", depth)
        return info


def wrap_segment(segment, root):
    """Record the segmenter result before tracking rejects or assigns any masks."""
    archive = _Archive(root, "02_sam3")

    def recorded(i, frame, boxes):
        with archive.call("segment") as (inputs, outputs):
            archive.save(inputs / "image.png", _array(frame))
            write_json(inputs / "request.json",
                       dict(frame_index=int(i), boxes_xyxy_px=_array(boxes).tolist()))
            result = segment(i, frame, boxes)
            items, candidates = [], []
            try:
                for j, item in enumerate(result):
                    items.append(item)
                    mask, score = item if isinstance(item, tuple) else (item, None)
                    pixels = _array(mask).astype(bool)
                    name = f"mask_{j:04d}.png"
                    archive.save(outputs / name, pixels.astype(np.uint8) * 255)
                    confidence = None if score is None else float(score)
                    if confidence is not None and not np.isfinite(confidence):
                        confidence = str(confidence)
                    candidates.append(dict(prompt_index=j, mask=name, confidence=confidence,
                                           area_px=int(pixels.sum())))
            finally:
                write_json(outputs / "candidates.json", dict(candidates=candidates))
            # The real worker returns a strict zip. Preserve one-shot iteration
            # while returning the original masks and scores without conversion.
            return iter(items) if iter(result) is result else result

    return recorded


def _prediction(archive, outputs, result, *, chw=False):
    """Whitelist camera, pose and geometry. Never serialize latent tensors or model objects."""
    info = {}
    for key in ("intrinsics", "rotation", "translation", "scale"):
        if result.get(key) is not None:
            a = _array(result[key])
            if a.size <= 64:
                info[key] = a.tolist() if np.isfinite(a).all() else None
    if result.get("pointmap") is not None:
        info["pointmap"] = archive.pointmap(outputs, result["pointmap"], chw=chw)
    mesh = result.get("mesh")
    if isinstance(mesh, (tuple, list)):
        mesh = mesh[0] if mesh else None
    fields = mesh if isinstance(mesh, dict) else {
        key: getattr(mesh, key, None) for key in ("vertices", "faces")
    }
    arrays = {k: _array(fields[k]) for k in ("vertices", "faces") if fields.get(k) is not None}
    colors = getattr(getattr(result.get("glb"), "visual", None), "vertex_colors", None)
    if colors is not None:
        arrays["vertex_colors"] = _array(colors)
    if arrays:
        np.savez_compressed(outputs / "mesh.npz", **arrays)
        info["mesh"] = {k: len(v) for k, v in arrays.items()}
        vertices = arrays.get("vertices")
        if vertices is not None and vertices.size and np.isfinite(vertices).all():
            info["mesh"]["bounds_xyz"] = [vertices.min(0).tolist(), vertices.max(0).tolist()]

    # Capture the decoder's local representation before _observe rotates,
    # rescales and centres it. Keep every colour coefficient and the native shape.
    gs = result.get("gs")
    raw = {}
    for key in ("xyz", "scaling", "rotation", "features", "opacity"):
        field = getattr(gs, "get_" + key, None)
        if field is not None:
            raw[key] = _array(field)
    if raw:
        np.savez_compressed(outputs / "raw_gaussians.npz", **raw)
        info["raw_gaussians"] = {k: list(v.shape) for k, v in raw.items()}
        if "xyz" in raw:
            info["gaussians"] = len(raw["xyz"])
    if arrays or raw:
        info["asset_space"] = "sam3d_before_registration"
    write_json(outputs / "prediction.json", info)


class _Proxy:
    def __init__(self, model, archive):
        self._model, self._archive = model, archive

    def __getattr__(self, name):
        return getattr(self._model, name)


class _Pipeline(_Proxy):
    def compute_pointmap(self, image, *args, **kwargs):
        archive = self._archive
        with archive.call("compute_pointmap") as (inputs, outputs):
            rgba = _array(image)
            archive.save(inputs / "image.png", rgba[..., :3])
            if rgba.shape[-1] == 4:
                archive.save(inputs / "mask.png", rgba[..., 3])
            pointmap = args[0] if args else kwargs.get("pointmap")
            write_json(inputs / "request.json",
                       dict(archive.context, pointmap=archive.pointmap(inputs, pointmap)))
            result = self._model.compute_pointmap(image, *args, **kwargs)
            _prediction(archive, outputs, result, chw=True)
            return result


class _Reconstructor(_Proxy):
    def __init__(self, model, archive):
        super().__init__(model, archive)
        self._pipeline = _Pipeline(model._pipeline, archive)

    def set_context(self, *, frame_index, object_id=None):
        self._archive.context = dict(frame_index=int(frame_index), object_id=object_id)

    def __call__(self, image, mask, *args, **kwargs):
        archive = self._archive
        with archive.call("reconstruct") as (inputs, outputs):
            archive.save(inputs / "image.png", _array(image))
            if mask is not None:
                archive.save(inputs / "mask.png", _array(mask).astype(bool).astype(np.uint8) * 255)
            seed = args[0] if args else kwargs.get("seed")
            pointmap = args[1] if len(args) > 1 else kwargs.get("pointmap")
            write_json(inputs / "request.json", dict(
                archive.context, seed=None if seed is None else int(seed),
                pointmap=archive.pointmap(inputs, pointmap)))
            result = self._model(image, mask, *args, **kwargs)
            _prediction(archive, outputs, result)
            return result


def wrap_reconstructor(model, root):
    """Wrap the public operations invoked by video_edit.assets.reconstruct."""
    return _Reconstructor(model, _Archive(root, "03_sam3d"))
