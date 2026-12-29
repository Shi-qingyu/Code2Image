"""Coordinate shared source stages and independently cached edit mentions."""

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory, mkdtemp

from .. import runtime
from . import evidence, gpt_tasks, planning
from .cache import Stage, digest, read, signature

STAGES = ("prepare", "observe", "track", "scene", "assets", "keyframes", "pose", "program", "fit",
          "replay", "edit", "simulate", "render", "refine")
HERE = Path(__file__).parent


def _code(*files):
    return signature([digest(HERE / name) for name in files])


def _model(path):
    # Large local checkpoints can be replaced in-place. Include shard metadata
    # in the revision without loading tens of GB for a dry run.
    files = [(p.name, p.stat().st_size, p.stat().st_mtime_ns)
             for p in sorted(path.glob("*")) if p.is_file()]
    return dict(model=path.name, revision=signature([str(path), files]))


def _copy_files(pairs):
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda pair: shutil.copyfile(*pair), pairs))


def _copy_masks(source, dest):
    paths = []
    dest.mkdir()
    for folder in source.iterdir():
        if not folder.is_dir():
            continue
        target = dest / folder.name
        target.mkdir()
        paths.extend((mask, target / mask.name) for mask in folder.glob("*.png"))
    _copy_files(paths)


class Pipeline:
    def __init__(self, args, cases):
        self.args, self.cases = args, cases
        self.root = args.out / args.mode / args.split
        self.source = self.root / "sources" / cases[0].scene
        self.frames = [self.source / "frames" / f"{i:05d}.png" for i in range(96)]
        self.failed = False
        self.dirty = False
        self.invalid_intents = set()
        self.published = []
        self.workers = None
        self.scratch = self.prior_tracks = None

    @contextmanager
    def _inputs(self):
        """Anonymize paths once per scene. Never share prompt or output directories."""
        with TemporaryDirectory() as tmp:
            root = self.scratch or Path(tmp)
            local = root / "frames"
            paths = [local / f"{i:05d}.png" for i in range(len(self.frames))]
            if not local.exists():
                local.mkdir()
                _copy_files(zip(self.frames, paths, strict=True))
            yield Path(mkdtemp(dir=root)), paths

    def model_worker(self, python, module, job, device, **kwargs):
        runner = self.workers.run_worker if self.workers else runtime.run_worker
        runner(python, module, job, device, **kwargs)

    def render_slot(self):
        return self.workers.render_slot(self.args) if self.workers else nullcontext(self.args)

    def _stage(self, name, inputs, config, outputs, case=None):
        folder = self.source if case is None else self.root / "cases" / case.name
        return Stage(self.root, folder, name, inputs, config, outputs, dry=self.args.dry_run)

    def _needed(self, stage, *, force=False, dependencies=()):
        args = self.args
        step = "observe" if stage.name == "intent" else stage.name
        required = STAGES.index(step) < STAGES.index(args.start_at)
        if not force and not self.dirty and (args.resume or required) and stage.hit():
            stage.log("cached")
            return False
        if required and not force:
            reason = f"missing or stale prerequisite for --start-at {args.start_at}"
            stage.log("missing", reason)
            if not args.dry_run:
                raise ValueError(f"{stage.name}: {reason}")
            self.failed = True
        if args.dry_run:
            if stage.name != "intent":
                self.dirty = True
            stage.log("planned", ", ".join(dependencies) or None)
            return False
        return True

    def run(self):
        for _ in self.stages():
            pass

    def stages(self):
        """Pause between model families when several stages must share a GPU."""
        args = self.args
        if getattr(args, "reuse_direct_run", None):
            from .downstream import VideoStages
            VideoStages(self).branches()
            return
        source = self.cases[0].source
        config = dict(code=_code("evidence.py", "../bench/phycove_media.py"), fps=24, frames=96)
        try:
            sha = digest(source)
        except OSError as exc:
            self._stage("prepare", {}, config, []).log("missing", str(exc))
            raise
        prep = self._stage("prepare", dict(source=sha), config, ["frames.json", "frames"])
        if self._needed(prep):
            with prep.publish() as out:
                evidence.prepare(source, out)
        if args.stop_after == "prepare":
            return
        self.info = read(self.source / "frames.json") if not self.dirty else {}
        self.prepared = prep.key
        with TemporaryDirectory() as tmp:
            # On shared GPUs the scheduler may finish observation for the entire
            # batch first. Do not pin 96 local frames per queued scene in that case.
            if not self.workers or "observe" not in self.workers.plan.barriers():
                self.scratch = Path(tmp)
            self.observe()
            if args.stop_after == "observe":
                return
            yield "observe"
            self.scratch = Path(tmp)
            self.track()
            if args.stop_after == "track":
                return
            self.scene()
        self.scratch = self.prior_tracks = None
        if args.stop_after != "scene":
            yield "track"
            from .downstream import VideoStages
            yield from VideoStages(self).stages()

    def observe(self, review=None, *, additions=None):
        args = self.args
        config = dict(_model(args.qwen_model), devices=args.qwen_devices, seed=args.seed,
                      code=_code("planning.py", "../vlm_worker.py"), repairs=args.repairs,
                      prompt=planning.PROMPT_VERSION)
        obs = self._stage("observe", dict(prepare=self.prepared), config, ["inventory.json"])
        missing = _dependencies(args.qwen_python, args.qwen_model, args.qwen_devices)
        refresh = self._needed(obs, force=bool(review or additions), dependencies=missing)
        if additions:
            # Re-resolve every mention against the expanded inventory. Do not
            # ask the observer to rediscover objects already anchored by GPT.
            self.inventory = gpt_tasks.extend_inventory(self.inventory, additions)
            if args.workflow in ("direct", "focused"):
                # The planner already provided boxes for all added instances.
                # There are no per-edit Qwen requests to run in this workflow.
                with obs.publish() as out:
                    runtime.write_json(out / "inventory.json", self.inventory)
                self.observed = dict(observe=obs.key, inventory=signature(self.inventory))
                return
        elif not self.dirty and (not refresh or review):
            self.inventory = planning.normalize_inventory(read(self.source / "inventory.json"))
        else:
            self.inventory = None

        def intent_stage(case):
            deps = dict(observe=obs.key, inventory=signature(self.inventory),
                        instruction=signature(case.instruction))
            return self._stage("intent", deps, config, ["intent.json"], case)

        # Direct editing resolves the instruction against the frozen assets in GPT.
        # No edit-specific data needs to reach the source perception worker.
        mentions = self.cases if args.workflow == "fitted" else ()
        pending = {f"i{i}": case for i, case in enumerate(mentions)
                   if refresh or self._needed(intent_stage(case), dependencies=missing)}
        if refresh or pending:
            with self._inputs() as (work, frames):
                job = dict(model=args.qwen_model, seed=args.seed, frames=frames, out=work,
                           indices=self.info["indices"], inventory=self.inventory, review=review,
                           entry_index=_entry(self.info["frames"]) if refresh and not additions else None,
                           instructions={k: v.instruction for k, v in pending.items()},
                           repairs=args.repairs)
                try:
                    self.model_worker(args.qwen_python, "video_edit.planning", job, args.qwen_devices)
                except Exception as exc:
                    if refresh:
                        obs.log("failed", str(exc))
                    for case in pending.values():
                        intent_stage(case).log("failed", str(exc))
                    raise
                finally:
                    obs.save_attempts(work / "attempts/observe")
                    for key, case in pending.items():
                        intent_stage(case).save_attempts(work / "attempts" / key)
                if refresh:
                    with obs.publish() as out:
                        if not additions:
                            self.inventory = planning.normalize_inventory(read(work / "inventory.json"))
                        runtime.write_json(out / "inventory.json", self.inventory)
                for key, case in pending.items():
                    try:
                        with intent_stage(case).publish() as out:
                            error = work / f"{key}.error.json"
                            if error.exists():
                                raise ValueError(read(error)["error"])
                            intent = planning.normalize_intent(read(work / f"{key}.json"),
                                                               self.inventory, case.instruction)
                            runtime.write_json(out / "intent.json", intent)
                        self.invalid_intents.discard(case.name)
                    except (OSError, ValueError, KeyError):
                        self.invalid_intents.add(case.name)
        self.observed = dict(observe=obs.key, inventory=signature(self.inventory))

    def track(self, *, force=False, added_ids=None):
        args = self.args
        config = dict(_model(args.sam3_model), devices=args.sam3_devices, seed=args.seed,
                      code=_code("tracking.py", "../segmentation.py", "evidence.py"))
        stage = self._stage("track", self.observed, config, ["tracks.json", "masks", "tracks.mp4"])
        missing = _dependencies(args.sam3_python, args.sam3_model, args.sam3_devices)
        if self._needed(stage, force=force, dependencies=missing):
            with stage.publish() as out, self._inputs() as (work, frames):
                job = dict(frames=frames, out=work, inventory=self.inventory, device="cuda",
                           seed=args.seed, model=args.sam3_model)
                if added_ids:
                    # The previous stage is still published until the merged result passes
                    # validation. Keep benchmark names and case instructions out of the job.
                    previous = self.prior_tracks
                    if previous is None:
                        previous = work / "previous"
                        previous.mkdir()
                        runtime.write_json(previous / "tracks.json", self.tracks)
                        _copy_masks(self.source / "masks", previous / "masks")
                    job.update(previous=previous, added_ids=added_ids)
                self.model_worker(args.sam3_python, "video_edit.tracking", job, args.sam3_devices)
                tracks = read(work / "tracks.json")
                _check_tracks(tracks, self.inventory, work)
                _copy_masks(work / "masks", out / "masks")
                runtime.write_json(out / "tracks.json", tracks)
                evidence.overlay(frames, tracks, work, out / "tracks.mp4")
                if self.scratch:
                    self.prior_tracks = work
        self.tracked = stage.key
        self.tracks = read(self.source / "tracks.json") if not self.dirty else None
        # The planner also sees mask contours. A re-segmentation may change
        # them without changing a single recorded box or center.
        hashes = read(stage.receipt)["sha256"] if not self.dirty else {}
        self.mask_digest = signature({k: v for k, v in hashes.items() if k.startswith("masks/")})

    def scene(self):
        args = self.args
        asset_mode = getattr(args, "asset_mode", "sam3d")
        files = ("gpt_tasks.py", "../gpt.py")
        if asset_mode != "sam3d":
            files += ("primitives.py", "../genesis_program.py")
        config = dict(code=_code(*files), model=args.gpt_model, asset_mode=asset_mode,
                      effort=args.gpt_effort, api=args.gpt_api, endpoint=signature(args.gpt_base_url),
                      prompt=gpt_tasks.PROMPT_VERSION, repairs=args.repairs, reviews=args.reviews)
        missing = []
        if not args.gpt_model:
            missing.append("missing GPT_MODEL or --gpt-model")
        if not (os.getenv("CODEX_API") or os.getenv("OPENAI_API_KEY")):
            missing.append("missing CODEX_API or OPENAI_API_KEY")

        def scene_stage():
            inputs = dict(track=self.tracked, measurements=signature(self.tracks), masks=self.mask_digest)
            return self._stage("scene", inputs, config, ["scene_plan.json"])

        stage = scene_stage()
        if not self._needed(stage, dependencies=missing):
            return
        review = None
        for round_index in range(args.reviews + 1):
            with TemporaryDirectory() as tmp:
                attempts = Path(tmp) / "plan_scene"
                try:
                    result = gpt_tasks.ask(args, self.frames, self.info, self.inventory, self.tracks,
                                           self.source, attempts, review)
                    if "review" in result and round_index == args.reviews:
                        raise ValueError("plan_scene evidence review budget exhausted")
                except Exception as exc:
                    stage.log("failed", ", ".join(missing) if missing else str(exc))
                    raise
                finally:
                    stage.save_attempts(attempts)
            if "review" not in result:
                additions = result.pop("additions", [])
                if additions:
                    stage.log("objects_added", ", ".join(o["id"] for o in additions))
                    self.observe(additions=additions)
                    added = [obj["id"] for obj in additions] if args.workflow in ("focused", "direct") else None
                    self.track(force=True, added_ids=added)
                    stage = scene_stage()
                with stage.publish() as out:
                    runtime.write_json(out / "scene_plan.json", result)
                return
            review = result["review"]
            stage.log("review_requested")
            self.observe(review)
            self.track(force=True)
            stage = scene_stage()


def _dependencies(python, model, devices):
    missing = []
    if not shutil.which(str(python)):
        missing.append(f"missing worker {python}")
    if not (model / "config.json").is_file():
        missing.append(f"missing local model {model}")
    if not devices or not Path("/dev/nvidiactl").exists():
        missing.append("no visible CUDA device")
    return missing


def _check_tracks(tracks, inventory, root):
    expected = {(obj["id"], i) for obj in inventory["objects"] for i in range(96)}
    visible = 0
    for row in tracks["tracks"]:
        name, i = row["id"], row["frame_index"]
        if type(i) is not int or (name, i) not in expected:
            raise ValueError(f"Duplicate or unknown track {name} at {i}")
        expected.remove((name, i))
        if row["status"] not in ("visible", "occluded", "out_of_view", "unknown"):
            raise ValueError(f"Invalid observation status for {name}")
        if not 0 <= row["confidence"] <= 1:
            raise ValueError(f"Invalid confidence for {name}")
        if row["status"] == "visible":
            mask = f"masks/{name}/{i:05d}.png"
            if (row["mask_path"] != mask or not (root / mask).is_file()
                    or len(row["bbox_px"]) != 4 or len(row["center_px"]) != 2):
                raise ValueError(f"Incomplete visible mask for {name} at {i}")
            visible += 1
        elif row["mask_path"] is not None:
            raise ValueError(f"Unexpected invisible mask for {name} at {i}")
    if expected or not visible:
        raise ValueError("Incomplete tracks or no visible observations")


def _entry(frames):
    """An abrupt border-localized change warrants a count before and after it."""
    for row in frames:
        border = row.get("border_motion", 0)
        if border > 0.12 and border > row["motion"] * .45:
            return row["frame_index"]
    return None
