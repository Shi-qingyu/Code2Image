"""Refine M5 drafts with a local H3 initializer or the legacy dual-reference arm."""

from copy import copy
from functools import partial
import os
from pathlib import Path
from tempfile import TemporaryDirectory

from ..bench import h3, inference, phycove_media, phycove_render
from ..runtime import write_json
from .cache import Stage, digest, read
from .h3_draft import PIPELINE, SGLANG_VERSION
from .pipeline import _code


def _draft_parameters(args, item, spec):
    # The draft is used exclusively for latent initialization. Avoid both the
    # reference-motion default prefix and a second motion description from PE.
    caption = (
        "subject_definitions:\n<Video 1> provides object identities, shapes, materials, "
        "textures, lighting, background and camera framing only.\n\n"
        f"summary:\n[video editing] {item['instruction']}\n\n"
        "retention_analysis:\nPreserve the edited trajectories, timing, contacts and visibility "
        "already present in the shot. Do not copy conflicting motion from <Video 1>.\n\n"
        "detailed_description:\n[Shot 1] One continuous photorealistic 4-second shot at 24 fps. "
        "Refine surface details, shadows and edges. No cuts, overlays or retiming."
    )
    return dict(model=args.model, seed=args.seed, steps=args.steps, seconds=4,
                caption=caption, reference=Path(item["source"]), reference_prefix="",
                draft_init=spec)


def _draft_spec(stage, item):
    # A sweep can run multiple strengths in one server session. The stage key
    # and spec must be identical for a prepared request and a live request.
    config = stage.record["config"]
    spec = dict(id=stage.key, path=item["draft"], draft_sha256=item["draft_sha256"],
                strength=config["strength"])
    if config.get("noise_schedule") == "exact":
        spec["schedule"] = "exact"
    return spec


def _generate_from_drafts(args, root, pending):
    if args.ref2va_url:
        raise ValueError("Draft initialization requires the local H3 extension")
    command = inference.server_command(args, "ref2va") + ["--pipeline-class-name", PIPELINE]
    jobs = {stage.key: _draft_spec(stage, item) for stage, item in pending}
    with TemporaryDirectory(dir=root) as tmp:
        session = Path(tmp).resolve()
        write_json(session / "jobs.json", jobs)
        paths = [str(Path(__file__).resolve().parents[2])]
        if os.getenv("PYTHONPATH"):
            paths.append(os.environ["PYTHONPATH"])
        env = dict(PYTHONPATH=os.pathsep.join(paths), CODE2IMAGE_H3_SESSION=str(session),
                   SGLANG_EXTERNAL_MODEL_PACKAGE="code2image.video_edit.h3_draft_pipeline")
        with inference.local_service(args, "ref2va_draft", command, args.devices, args.port,
                                     env_overrides=env) as url:
            for stage, item in pending:
                spec = jobs[stage.key]
                print(f"[H3 draft init] {item['case']} strength={spec['strength']}", flush=True)
                with stage.publish() as work:
                    params = _draft_parameters(args, item, spec)
                    output = work / "output.mp4"
                    inference.generate_video(args, url, output, params)
                    # A stock H3 service may ignore diffusers_kwargs. Only publish
                    # after the sampler has acknowledged this exact request.
                    receipt = session / (stage.key + ".json")
                    if not receipt.is_file():
                        raise RuntimeError("H3 did not acknowledge draft initialization")
                    actual = read(receipt)
                    expected = dict(spec, pipeline=PIPELINE, sglang=SGLANG_VERSION,
                                    seed=args.seed, full_steps=args.steps)
                    if spec.get("schedule") == "exact":
                        expected["video_sigma"] = spec["strength"]
                    if any(actual.get(k) != v for k, v in expected.items()):
                        raise RuntimeError("H3 draft initialization receipt does not match request")
                    phycove_media.remove_audio(output)
                    phycove_render.check_generated(output)
                    print(f"[H3] k={actual['start_index']} sigma={actual['video_sigma']:.4f} "
                          f"updates={actual['denoise_steps']}", flush=True)
                    receipt.replace(work / "draft_init.json")


def _generate_dual(args, root, pending):
    # Keep PE files separate from older, already published results until H3 succeeds.
    pe = copy(args)
    pe.arms = ["dual"]
    pe.pe_model, pe.pe_python = args.qwen_model, args.qwen_python
    with TemporaryDirectory(dir=root) as tmp:
        pe.out = Path(tmp)
        phycove_render.enhance(pe, [item for _, item in pending])
        with inference.server(args, "ref2va") as url:
            for stage, item in pending:
                print(f"[H3] {item['case']}", flush=True)
                with stage.publish() as work:
                    params = phycove_render.parameters(pe, item, "dual")
                    inference.generate_video(args, url, work / "output.mp4", params,
                                             verify=phycove_render.check_generated)
                    (pe.out / "cases" / item["case"] / "pe_dual.json").replace(work / "pe_dual.json")


def _h3_baseline(args, case):
    if args.split == "custom":
        return None
    path = args.h3_baseline_root / args.split / case.name / "edited.mp4"
    return path if path.is_file() else None


def run(args, cases):
    run_splits(args, [(args, cases)])


def run_splits(args, batches):
    """Pool draft requests into one H3 session while retaining per-split stage roots."""
    pending, comparisons = [], []
    for part, cases in batches:
        jobs, compare = _prepare(part, cases)
        pending.extend(jobs)
        if compare is not None:
            comparisons.append(compare)
    if pending:
        root = args.out / args.mode
        if args.split != "both":
            root /= args.split
        root.mkdir(exist_ok=True, parents=True)
        generate = _generate_from_drafts if args.noise_mode == "global" else _generate_dual
        generate(args, root, pending)
    for compare in comparisons:
        compare()


def _prepare(args, cases):
    root = args.out / args.mode / args.split
    drafts = args.draft_root or root / "drafts"
    use_draft_init = args.noise_mode == "global"
    request_only = getattr(args, "request_only", False)
    if request_only and not use_draft_init:
        raise ValueError("Request preparation requires --noise-mode global")
    schedule = getattr(args, "noise_schedule", "nearest")
    custom = args.split == "custom"
    if args.dry_run:
        relation = "=" if schedule == "exact" else "≈"
        method = f"source + draft init, sigma{relation}{args.noise_strength}" if use_draft_init else "dual"
        for case in cases:
            if request_only:
                print(f"requests/{case.name} request: planned (H3 {method})")
                continue
            middle = "Draft" if custom else "Target"
            if _h3_baseline(args, case):
                middle += " | H3 baseline"
            print(f"cases/{case.name} refine: planned (H3 {method}, Source | {middle} | Output)")
        return [], None

    data = args.data if args.split == "simulation" else args.data / "real"
    edits = {} if custom else {(e["scene"], e["case_id"]): e
                               for e in read(data / "benchmark_manifest.json")["edits"]}
    config = dict(model=args.model, steps=args.steps, seed=args.seed, noise_mode=args.noise_mode)
    files = ["refine.py", "../bench/phycove_render.py", "../bench/phycove_media.py",
             "../bench/h3.py", "../bench/inference.py"]
    if use_draft_init:
        config.update(arm="source_draft_init", strength=args.noise_strength,
                      noise_schedule=schedule, pipeline=PIPELINE, sglang=SGLANG_VERSION)
        files.extend(["h3_draft.py", "h3_draft_pipeline/__init__.py"])
        detail = "draft_init.json"
    else:
        config.update(arm="dual", pe_model=str(args.qwen_model), samples=args.pe_samples)
        files.append("../bench/phycove_pe.py")
        detail = "pe_dual.json"
    config["code"] = _code(*files)
    pending = []
    for case in cases:
        source = case.source.resolve()
        draft = (drafts / (case.name + ".mp4")).resolve()
        if not draft.is_file():
            raise FileNotFoundError(f"Missing published M5 draft: {draft}")
        source_hash, draft_hash = digest(source), digest(draft)
        if draft_hash == source_hash:
            raise ValueError(f"{case.name}: expected a distinct M5 draft")
        if not custom:
            edit = edits[case.scene, case.case_id]
            if draft_hash == edit.get("video_sha256") or draft == (data / edit["edited_video"]).resolve():
                raise ValueError(f"{case.name}: expected a distinct M5 draft")
        # Only these fields can reach PE and H3. Target pixels are decoded after generation.
        item = dict(case=case.name, instruction=case.instruction, source=str(source),
                    draft=str(draft), source_sha256=source_hash, draft_sha256=draft_hash)
        stage = Stage(root, root / "cases" / case.name, "refine", item, config,
                      [detail, "output.request.json", "output.mp4"])
        # Keep offline plans separate so preparing a different strength never
        # alters a published output or marks its GPU refinement complete.
        dest = (Stage(root, root / "requests" / case.name, "request", item, config,
                      ["output.request.json"]) if request_only else stage)
        if args.resume and dest.hit():
            dest.log("cached")
            continue
        phycove_media.check_clip(source)
        phycove_media.check_clip(draft)
        if request_only:
            params = _draft_parameters(args, item, _draft_spec(stage, item))
            with dest.publish() as work:
                write_json(work / "output.request.json", h3.payload(**params))
        else:
            pending.append((stage, item))

    if request_only:
        return [], None
    return pending, partial(_compare, args, cases, root, drafts, data, edits, custom)


def _compare(args, cases, root, drafts, data, edits, custom):
    for case in cases:
        folder = root / "cases" / case.name
        output = folder / "output.mp4"
        panels = [("Source", case.source)]
        if custom:
            panels.append(("Draft", drafts / (case.name + ".mp4")))
        else:
            target = data / edits[case.scene, case.case_id]["edited_video"]
            phycove_media.check_clip(target)
            phycove_render.check_generated(output)
            panels.append(("Target", target))
            baseline = _h3_baseline(args, case)
            if baseline:
                phycove_render.check_generated(baseline)
                panels.append(("H3 baseline", baseline))
        panels.append(("Output", output))
        phycove_media.compare(panels, folder / "comparison.mp4")
        print(f"[comparison] {folder / 'comparison.mp4'}", flush=True)
