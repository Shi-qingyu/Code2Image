"""Bounded source pipelines with private, reusable GPU workers for focused batches."""

import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from copy import copy
from dataclasses import dataclass
from queue import Queue

from .resident import ResidentPool


def _ids(groups):
    return {item.strip() for group in groups for item in group.split(",") if item.strip()}


@dataclass(frozen=True)
class Layout:
    qwen: str
    sam: str
    assets: tuple[str, ...]
    render: tuple[str, ...]

    def barriers(self):
        """Group successive jobs by model on shared devices to avoid eviction per clip."""
        active = set()
        previous = None
        for stage, devices in (
            ("observe", [self.qwen]),
            ("track", [self.sam]),
            ("assets", self.assets),
            ("render", self.render),
        ):
            group = _ids(devices)
            if active & group:
                yield previous
                active.clear()
            active.update(group)
            previous = stage


def layout(args):
    """Reserve explicit assignments first and distribute the rest in GPU order."""
    devices = list(dict.fromkeys(args.devices))
    if not devices:
        raise ValueError("Focused resident workers require --devices")
    overrides = args.device_overrides
    used = _ids(overrides.values())
    available = [d for d in devices if d not in used]

    def take(field, fallback):
        if field in overrides:
            return overrides[field]
        return available.pop(0) if available else fallback

    qwen = take("qwen_devices", devices[0])
    sam = take("sam3_devices", devices[0])
    assets = [take("sam3d_device", devices[-1])]
    if "sam3d_device" not in overrides and (
        len(available) > 1 or available and "genesis_device" in overrides
    ):
        assets.append(available.pop(0))
    render = [take("genesis_device", devices[0])]
    if "genesis_device" not in overrides:
        render.extend(available)
    return Layout(qwen, sam, tuple(assets), tuple(render))


class _Slots:
    def __init__(self, groups):
        self.queue = Queue()
        for devices in groups:
            self.queue.put(devices)

    @contextmanager
    def acquire(self):
        device = self.queue.get()
        try:
            yield device
        finally:
            self.queue.put(device)


class _Workers:
    def __init__(self, pool, plan):
        self.pool, self.plan = pool, plan
        self.assets = _Slots(plan.assets)
        self.render = _Slots(plan.render)

    def run_worker(self, python, module, job, device, **kwargs):
        if module == "video_edit.assets":
            with self.assets.acquire() as slot:
                self.pool.run_worker(python, module, job, slot, **kwargs)
            return
        slot = {"video_edit.planning": self.plan.qwen, "video_edit.tracking": self.plan.sam}[module]
        self.pool.run_worker(python, module, job, slot, **kwargs)

    @contextmanager
    def render_slot(self, args):
        # GPU compositing uses the SAM 3D interpreter without the reconstruction
        # network. Keep it with the simulation on the reserved GPU.
        with self.render.acquire() as device, self.pool.exclusive(device):
            local = copy(args)
            local.genesis_device = local.sam3d_device = device
            yield local


def _advance(item, barrier=None):
    pipeline, stages = item
    try:
        for completed in stages:
            if completed == barrier:
                return item
    except Exception as exc:  # noqa: BLE001 - failed scenes are independent
        pipeline.failed = True
        print(f"{pipeline.cases[0].scene}: {exc}", file=sys.stderr, flush=True)
    return None


def generate(args, pipelines):
    if not pipelines:
        return
    enabled = args.workflow == "focused" and (
        args.worker_mode == "resident" or args.worker_mode == "auto" and len(pipelines) > 1
    )
    pending = [(p, p.stages()) for p in pipelines]
    if not enabled or args.stop_after == "prepare":
        for item in pending:
            _advance(item)
        return

    plan = layout(args)
    count = min(len(pipelines), args.scene_workers or min(6, len(args.devices) + 1))
    barriers = list(plan.barriers())
    print(
        f"[batch] {count} concurrent sources, Qwen={plan.qwen}, SAM3={plan.sam}, "
        f"SAM3D={list(plan.assets)}, sim/render={list(plan.render)}, "
        f"barriers={barriers}",
        flush=True,
    )
    with ResidentPool() as pool:
        workers = _Workers(pool, plan)
        for p in pipelines:
            p.workers = workers
        # A dry run never starts any worker. Keep its plan in input order.
        executor = ThreadPoolExecutor(max_workers=1 if args.dry_run else count)
        try:
            for barrier in [*barriers, None]:
                tasks = [executor.submit(_advance, item, barrier) for item in pending]
                pending = [item for task in tasks if (item := task.result()) is not None]
        finally:
            executor.shutdown(wait=True, cancel_futures=True)
            for p in pipelines:
                p.workers = None
