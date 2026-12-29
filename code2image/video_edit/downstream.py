"""Shared keyframe assets, optional dense fitting, then one simulation per edit."""

from functools import partial
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from .. import runtime, sam3d_backend
from . import direct, direct_fit, editor, focused_inputs, gpt_tasks, inverse, inverse_metrics, keyframe_scene, physics
from .cache import digest, read, signature
from .pipeline import _code


def _file_info(path):
    path = Path(path)
    return [str(path), digest(path) if path.is_file() else None]


def _identity(stage, dirty):
    # Key on actual accepted results, too. Two GPT responses can differ even
    # when the request, model and seed are identical.
    hashes = None if dirty else read(stage.receipt)["sha256"]
    return signature([stage.key, hashes])


class VideoStages:
    def __init__(self, pipeline):
        self.p = pipeline
        self.source = pipeline.source
        self.track_review = None
        args = self.args = pipeline.args
        self.direct = args.workflow in ("direct", "focused")
        self.procedural = args.asset_mode != "sam3d"
        self.gpt = dict(model=args.gpt_model, effort=args.gpt_effort, api=args.gpt_api,
                        endpoint=signature(args.gpt_base_url), repairs=args.repairs,
                        code=_code("gpt_tasks.py", "../gpt.py"))
        self.sim = dict(backend=args.backend, device=args.genesis_device, seed=args.seed,
                        particle_size=args.particle_size, grid_density=args.grid_density, mpm_bounds=args.mpm_bounds,
                        python=str(args.genesis_python), substeps=args.substeps,
                        code=_code("physics.py", "../genesis_sim.py", "../genesis_program.py",
                                   "interventions.py"))
        if self.procedural:
            self.gs = dict(mode=args.asset_mode, particle_size=args.particle_size,
                           code=_code("physics.py", "primitive_render.py", "particle_render.py", "primitives.py"))
        else:
            self.gs = dict(python=str(args.sam3d_python), device=args.sam3d_device,
                           code=_code("physics.py", "../genesis_render.py"))
        self.tolerance = dict(max_contact_error=args.max_contact_error,
                              max_center_error=args.max_center_error)
        self.run_sim = partial(physics.simulate, args)
        self.render = partial(physics.render, args)
        self.missing = {"gs": []}
        workers = {"sim": args.genesis_python}
        if not self.procedural:
            workers["gs"] = args.sam3d_python
        for key, exe in workers.items():
            self.missing[key] = [] if shutil.which(str(exe)) else [f"missing {exe}"]

    def run(self):
        for _ in self.stages():
            pass

    def stages(self):
        p, args = self.p, self.args
        scene = None if p.dirty else digest(self.source / "scene_plan.json")
        self.upstream = signature([scene, p.prepared, p.observed, p.tracked, p.mask_digest,
                                   signature(p.tracks)])
        stages = (("assets", "keyframes", "program") if self.direct else
                  ("assets", "pose", "program", "fit", "replay"))
        for name in stages:
            try:
                getattr(self, name)()
            except Exception:
                if args.stop_after in ("render", "refine") and not args.dry_run:
                    for case in p.cases:
                        _withdraw(p.root / "drafts" / (case.name + ".mp4"))
                raise
            if args.stop_after == name:
                return
            if name == "assets":
                yield "assets"
        self.branches()

    def branches(self):
        p, args = self.p, self.args
        source_dirty = p.dirty
        for case in p.cases:
            if case.name in p.invalid_intents:
                if not args.dry_run:
                    _withdraw(p.root / "drafts" / (case.name + ".mp4"))
                continue
            p.dirty = source_dirty
            try:
                self.branch(case)
            except Exception as exc:
                p.failed = True
                if not args.dry_run:
                    _withdraw(p.root / "drafts" / (case.name + ".mp4"))
                print(f"{case.name}: {exc}", flush=True)

    def _source(self, name, config, outputs, work, missing=()):
        stage = self.p._stage(name, dict(upstream=self.upstream), config, outputs)
        if self.p._needed(stage, dependencies=missing):
            with stage.publish() as out:
                work(out)
        self.upstream = _identity(stage, self.p.dirty)
        return stage

    def assets(self):
        args = self.args
        outputs = ["scene_assets.json", "camera.json", "assets", "background.png", "background_mask.png"]
        if self.procedural:
            from . import primitive_assets

            geometry = dict(mode=args.asset_mode, width=args.width, fov_y=args.primitive_fov_y,
                            pitch=args.primitive_pitch, camera_height=args.primitive_camera_height)
            config = dict(geometry, source=str(self.source),
                          code=_code("primitive_assets.py", "primitives.py", "assets.py"))
            return self._source("assets", config, outputs,
                                partial(primitive_assets.reconstruct, self.source, **geometry))
        config = dict(code=_code("assets.py", "../sam3d_backend.py", "../genesis_reconstruction.py"),
                      seed=args.seed, device=args.sam3d_device, python=str(args.sam3d_python),
                      width=args.width, config=_file_info(args.sam3d_config),
                      repo=str(args.sam3d_repo), source=str(self.source))
        if args.workflow == "focused" and not self.p.dirty:
            from . import focused_tracks

            if focused_tracks.candidates(self.source):
                self.track_review = self.source / "focused_tracks"
                outputs.append("focused_tracks")
                config["track_review"] = _code("focused_tracks.py", "focused_inputs.py")
        missing = list(self.missing["gs"])
        if not args.sam3d_config.is_file():
            missing.append(f"missing {args.sam3d_config}")

        def reconstruct(out):
            repo, path, python = sam3d_backend.installation(
                args.sam3d_repo, args.sam3d_config, args.sam3d_python)
            job = dict(out=out, source=self.source, width=args.width, config=path, seed=args.seed)
            if not self.track_review:
                self.p.model_worker(python, "video_edit.assets", job, args.sam3d_device, cwd=repo)
                return
            review = out / "focused_tracks"
            review.mkdir()
            focused_tracks.repair(self.source, review)
            with focused_inputs.source_view(self.source, review) as view:
                job.update(focused=True, tracks_source=view)
                self.p.model_worker(python, "video_edit.assets", job, args.sam3d_device, cwd=repo)

        self._source("assets", config, outputs, reconstruct, missing)

    def keyframes(self):
        def initialize(out):
            folder = out / "keyframes"
            folder.mkdir()
            keyframe_scene.initialize(self.source, folder, tracks_source=self.track_review)

        self._source("keyframes", dict(code=_code("keyframe_scene.py")), ["keyframes"], initialize)

    def pose(self):
        def estimate(out):
            job = dict(out=out, source=self.source)
            runtime.run_worker(self.args.sam3d_python, "video_edit.pose", job, self.args.sam3d_device)
            scene = read(out / "scene.json")
            folder = out / "visual_replay"
            physics.check_motion(scene, folder)
            self.render(scene, physics.visual_program(scene), folder, controls=False)

        self._source("pose", dict(code=_code("pose.py"), gs=self.gs),
                     ["scene.json", "poses.npz", "pose_metrics.json", "visual_replay"], estimate,
                     self.missing["gs"])

    def program(self):
        if self.direct:
            def infer(out):
                with focused_inputs.source_view(self.source, self.track_review) as view:
                    direct.author(self.args, view, out, gpt_tasks.make_client(self.args))

            config = dict(workflow="direct", gpt=self.gpt,
                          code=_code("direct.py", "../genesis_program.py", "physics.py", "evidence.py"))
            self._source("program", config, ["initial"], infer)
            return

        def author(out):
            inverse.author(self.args, self.source, out, gpt_tasks.make_client(self.args))

        self._source("program", dict(code=_code("inverse.py", "../genesis_program.py", "physics.py"),
                                     gpt=self.gpt), ["source_candidate.phys", "fit_spec.json"], author)

    def fit(self):
        args = self.args
        config = dict(gpt=self.gpt, sim=self.sim, gs=self.gs, tolerance=self.tolerance,
                      code=_code("inverse.py", "inverse_metrics.py"), trials=args.fit_trials,
                      reviews=args.reviews)

        outputs = ["fitted_scene.json", "fit.json", "physics.phys", "program.json", "replay_review.json"]
        if not args.with_reviews:
            # A completed, matching fit is usable even if the old reviewer rejected
            # it. The reverse is unsafe: a skipped review cannot satisfy strict mode.
            reviewed = self.p._stage("fit", dict(upstream=self.upstream), config, outputs)
            if args.resume and not self.p.dirty and reviewed.hit():
                reviewed.log("cached", "reusing fitted program without review gate")
                self.upstream = _identity(reviewed, False)
                return
            config = dict(config, reviews=None, direct_fit=_code("direct_fit.py"))

        def fit(out):
            if args.with_reviews:
                inverse.fit(args, self.source, out, gpt_tasks.make_client(args), self.run_sim, self.render)
            else:
                direct_fit.fit(args, self.source, out, self.run_sim, self.render)
            physics.validated_program(read(out / "fitted_scene.json"), out)

        stage = self._source("fit", config, outputs, fit, self.missing["gs"] + self.missing["sim"])
        self._check_replay(stage, "replay_review.json")

    def _check_replay(self, stage, report):
        if self.p.dirty or not self.args.with_reviews:
            return
        path = self.source / report
        result = read(path)
        if result["passed"] is True:
            return
        reason = (result.get("diagnosis") or ", ".join(result.get("failures", []))
                  or "source replay rejected")
        # Recheck cached reports under the current policy without changing their contents.
        if self.args.skip_replay_check and result["passed"] is False:
            stage.log("replay_bypassed", reason)
            return
        stage.log("replay_failed", reason)
        raise ValueError(f"Source {stage.name} failed ({path}): {reason}")

    def replay(self):
        def replay(out):
            scene = read(self.source / "fitted_scene.json")
            program = physics.validated_program(scene, self.source)
            folder = out / "replay"
            events = self.run_sim(scene, program, folder)
            self.render(scene, program, folder).replace(folder / "source_replay.mp4")
            metrics = inverse_metrics.evaluate(self.source, scene, folder, events, **self.tolerance)
            runtime.write_json(folder / "metrics.json", metrics)

        stage = self._source("replay", dict(sim=self.sim, gs=self.gs, tolerance=self.tolerance,
                                           code=_code("inverse_metrics.py")), ["replay"], replay)
        self._check_replay(stage, "replay/metrics.json")

    def branch(self, case):
        args, p = self.args, self.p
        folder = p.root / "cases" / case.name
        published = p.root / "drafts" / (case.name + ".mp4")
        if getattr(args, "reuse_direct_run", None):
            return self.focused(case, args.reuse_direct_run, published)
        intent = None if self.direct or p.dirty else digest(folder / "intent.json")
        inputs = dict(frozen=self.upstream, instruction=signature(case.instruction), intent=intent)
        files = ["patch.json", "checks.json", "diff.json", "interventions.json",
                 "scene.json", "physics.phys", "program.json"]
        config = dict(gpt=self.gpt, code=_code("patch.py", "editor.py", "asset_edits.py"),
                      workflow=args.workflow, reviews=args.reviews)
        edit = p._stage("edit", inputs, config, files, case)
        feedback = None
        for attempt in range(args.reviews + 1 if args.with_reviews else 1):
            if p._needed(edit, force=bool(attempt)):
                _withdraw(published)
                with edit.publish() as out, focused_inputs.source_view(self.source, self.track_review) as view:
                    editor.author(args, view, folder, out, gpt_tasks.make_client(args), feedback,
                                  instruction=case.instruction if self.direct else None)
                    physics.validated_program(read(out / "scene.json"), out)
            if args.stop_after == "edit":
                return
            if args.workflow == "focused":
                return self.focused(case, p.root, published)
            edited = _identity(edit, p.dirty)
            sim = p._stage("simulate", dict(edit=edited), self.sim, ["motion", "events.json"], case)
            if p._needed(sim, force=bool(attempt), dependencies=self.missing["sim"]):
                _withdraw(published)
                with sim.publish() as out:
                    scene = read(folder / "scene.json")
                    self.run_sim(scene, physics.validated_program(scene, folder), out,
                                 read(folder / "interventions.json"))
            if args.stop_after == "simulate":
                return
            outputs = ["draft.mp4"] if self.direct else ["draft.mp4", "controls", "edit_review.json"]
            renderer = p._stage("render", dict(simulate=_identity(sim, p.dirty)),
                                dict(review=config if args.with_reviews else None, gs=self.gs,
                                     controls=not self.direct, reviews=args.reviews), outputs, case)
            if p._needed(renderer, force=bool(attempt), dependencies=self.missing["gs"]):
                _withdraw(published)
                with renderer.publish() as out:
                    scene = read(folder / "scene.json")
                    path = self.render(scene, physics.validated_program(scene, folder), out,
                                       motion=folder / "motion", controls=not self.direct)
                    path.replace(out / "draft.mp4")
                    if args.with_reviews:
                        for name in [*files, "intent.json", "events.json", "motion"]:
                            (out / name).symlink_to(folder / name)
                        result = editor.review(args, self.source, out, out, gpt_tasks.make_client(args))
                    else:
                        result = dict(decision="skipped", passed=None)
                    if not self.direct:
                        runtime.write_json(out / "edit_review.json", dict(result, round=attempt))
            if args.dry_run:
                return
            review = read(folder / "edit_review.json") if args.with_reviews else None
            if not args.with_reviews or review["passed"] is True:
                _export(folder / "draft.mp4", published)
                p.published.append(case)
                return
            renderer.log("review_failed", review["feedback"])
            if review["source_model_error"] or review["round"] >= args.reviews:
                raise ValueError(f"Draft rejected: {review['feedback']}")
            feedback = dict(review=review, previous_patch=read(folder / "patch.json"))

    def focused(self, case, inputs, published):
        from . import focused

        stage = focused.stage(self.p, case, inputs)
        if self.p._needed(stage, dependencies=self.missing["sim"]):
            _withdraw(published)
            with stage.publish() as out, self.p.render_slot() as render_args:
                focused.render(render_args, case, inputs, out)
        if not self.args.dry_run:
            _export(stage.folder / "draft.mp4", published)
            self.p.published.append(case)


def _withdraw(path):
    # Keep the previous artifact for inspection without exposing a stale H3 input.
    if path.is_file():
        previous = path.parents[2] / "previous_drafts" / path.parent.name
        previous.mkdir(parents=True, exist_ok=True)
        path.replace(previous / path.name)


def _export(src, dest):
    if dest.is_file() and digest(src) == digest(dest):
        return
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent) as temp:
        pending = Path(temp) / dest.name
        shutil.copyfile(src, pending)
        pending.replace(dest)
