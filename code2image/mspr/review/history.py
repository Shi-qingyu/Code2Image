"""Recover auditable planner evidence from existing runs without sending requests."""

import json
from pathlib import Path
import re
import shutil
from types import SimpleNamespace

from code2image.mspr import planner
from code2image.runtime import write_json
from code2image.video_edit.cache import digest, read, signature


def _optional(path, default):
    try:
        value = read(path)
    except (OSError, ValueError):
        return default
    return value if isinstance(value, type(default)) else default


def _context(case, stage, instruction):
    source = case / "source"
    scene = read(source / "scene_assets.json")
    # Supply metadata only. Point the montage lookup at an empty folder so
    # Planner.__init__ cannot regenerate or overwrite the original source.jpg.
    objects = {o["id"]: o for o in scene["objects"]}
    geometry = SimpleNamespace(objects=objects, source=stage, out=stage)
    return planner.Planner(None, geometry, scene, planner.observations(source, instruction), instruction)


def _requests(instance, calls, trials, history):
    """Find the tool-history prefix actually included in each signed request."""
    turns = 0
    for call in calls:
        rnd = call.get("round")
        matches = []
        if (instance and type(rnd) is int and rnd >= 0 and (rnd == 0 or rnd - 1 in trials)
                and turns <= instance.turns):
            # tools.json is flat. Each preceding tool turn contributed 1..4
            # entries. In particular, two turns need not have equal length.
            for end in range(turns, min(len(history), 4 * turns) + 1):
                req = dict(instance.context, previous_attempt=trials.get(rnd - 1) if rnd else None,
                           tool_history=history[:end],
                           remaining_tool_turns=0 if rnd else instance.turns - turns)
                if signature(req) == call.get("request"):
                    matches.append(req)
        yield matches[0] if len(matches) == 1 else None
        turns += call.get("kind") == "tools"


def _response_format(value, expected):
    """Check plausible serializations of saved JSON against the hash of text."""
    if not expected:
        return None
    for name, options in (("compact", {"separators": (",", ":")}), ("default", {}), ("indent2", {"indent": 2})):
        for ascii_only in (False, True):
            text = json.dumps(value, ensure_ascii=ascii_only, allow_nan=False, **options)
            for fence in ("", "json", "plain"):
                lang = "json" if fence == "json" else ""
                candidate = f"```{lang}\n{text}\n```" if fence else text
                if signature(candidate) == expected:
                    return dict(style=name, ensure_ascii=ascii_only, fence=fence)
    return None


def _image(case, folder, call, hashes, missing):
    name = call.get("image")
    if "image" in call and name is None:
        return None
    # Only the two filename forms emitted by Planner and Geometry are valid.
    if isinstance(name, str) and re.fullmatch(r"source\.jpg|views_[0-9]{3,}\.png", name):
        original = case / name
        if original.is_file() and not original.is_symlink():
            path = folder / ("image" + original.suffix)
            shutil.copyfile(original, path)
            sha = digest(path)
            receipt = hashes.get(name)
            if receipt and receipt != sha:
                missing.append("图片与批次回执中的哈希不一致。")
            elif not receipt:
                missing.append("原记录仅包含图片文件名，无法核对当时的图片内容。")
            return dict(file=path.name, sha256=sha, receipt_sha256=receipt)
    missing.append("缺少原输入图片或图片文件名异常。")
    return None


def recover_gpt(case: Path, root: Path, instruction: str) -> None:
    """Write only root/04_gpt. Neither a model client nor a tool is invoked."""
    case = case.resolve()
    stage = root.resolve() / "04_gpt"
    stage.mkdir(parents=True, exist_ok=False)
    trace = _optional(case / "trace.json", {})
    calls = trace.get("gpt_calls")
    evidence = dict(status="missing", provenance="依据历史调用记录重建，未调用模型。请求签名仅覆盖 JSON 提示词。",
                    missing=[], calls=0, verified_requests=0, verified_responses=0)
    if not isinstance(calls, list) or not calls or not all(isinstance(c, dict) for c in calls):
        evidence["missing"].append("未找到可用的 GPT 调用记录。")
        write_json(stage / "evidence.json", evidence)
        return

    # Batch layout: <run>/cases/<split>/<scene>/<edit>. Standalone cases
    # can still have valid signed prompts without an enclosing protocol.
    cases = next((p for p in case.parents if p.name == "cases"), None)
    protocol, hashes = {}, {}
    if cases:
        protocol = _optional(cases.parent / "protocol.json", {})
        receipt = cases.parent / "records" / case.relative_to(cases) / "result.json"
        hashes = _optional(receipt, {}).get("hashes") or {}
    system_hash = protocol.get("gpt_prompt")
    settings = protocol.get("settings") or {}
    options = {k: settings["gpt_" + k] for k in ("api", "model", "effort") if "gpt_" + k in settings}
    system_ok = signature(planner.SYSTEM) == system_hash if system_hash else None
    evidence.update(status="partial", calls=len(calls), system_signature=system_hash, system_verified=system_ok)
    evidence["missing"].append("历史批次未保存 GPT 原始回复文本和 HTTP 报文。response.json 仅包含结构化内容。")
    if system_ok is not True:
        evidence["missing"].append("无法核对原始系统提示词。")
    if hashes.get("trace.json") and digest(case / "trace.json") != hashes["trace.json"]:
        evidence["missing"].append("trace.json 与批次回执的哈希不一致。")
    instance = None
    try:
        instance = _context(case, stage, instruction)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        evidence["missing"].append("缺少重建提示词所需的源片元数据。")
    trials = {t["round"]: t for t in trace.get("attempts") or []
              if isinstance(t, dict) and type(t.get("round")) is int}
    history = _optional(case / "tools.json", [])
    requests = list(_requests(instance, calls, trials, history))
    for i, (call, request) in enumerate(zip(calls, requests, strict=True)):
        folder = stage / "calls" / f"{i:04d}"
        inputs, outputs = folder / "input", folder / "output"
        inputs.mkdir(parents=True)
        outputs.mkdir()
        missing = []
        status = dict(status="partial", record=call, round=call.get("round"), missing=missing,
                      request_verified=request is not None,
                      system_verified=system_ok, response_verified=False, raw_response_available=False)
        if system_ok is not False:
            (inputs / "system.txt").write_text(planner.SYSTEM, encoding="utf-8")
        if system_ok is not True:
            missing.append("缺少匹配的系统提示词签名。若提供 system.txt，内容为当前本地版本。")
        if request is None:
            missing.append("无法唯一匹配请求签名，已省略未证实的提示词。")
        else:
            evidence["verified_requests"] += 1
            # The signature covers the JSON value, excluding system and image.
            (inputs / "prompt.json").write_text(json.dumps(request, ensure_ascii=False), encoding="utf-8")
        status["image"] = _image(case, inputs, call, hashes, missing)
        settings_for_call = options.copy()
        if status["image"]:
            settings_for_call["image"] = status["image"]["file"]
        write_json(inputs / "request.json", settings_for_call)
        metadata = {k: call[k] for k in ("model", "usage") if k in call}
        if metadata:
            write_json(outputs / "metadata.json", metadata)

        trial = trials.get(call.get("round"), {})
        if call.get("kind") == "candidate" and "proposal" in trial:
            value = trial["proposal"]
            status["provenance"] = "取自 trace.json 对应轮次的 proposal。"
        elif call.get("kind") == "tools" and request is not None and i + 1 < len(calls) and requests[i + 1]:
            start = len(request["tool_history"])
            group = requests[i + 1]["tool_history"][start:]
            if 1 <= len(group) <= 4 and all(isinstance(q, dict) and "query" in q for q in group):
                value = {"tools": [q["query"] for q in group]}
                status["provenance"] = "由两个已核对请求间新增的工具查询还原。"
                write_json(outputs / "tool_history.json", group)
        if "provenance" in status:
            write_json(outputs / "response.json", value)
            fmt = _response_format(value, call.get("response"))
            status.update(matching_serialization=fmt, response_verified=fmt is not None)
            if fmt:
                evidence["verified_responses"] += 1
            else:
                missing.append("结构化回复按常见格式序列化后未匹配原始文本签名。")
        else:
            if call.get("kind") == "request_error":
                status["status"] = "error"
            missing.append("没有可归属于该次调用的结构化回复。")
            if trial.get("issues") and call.get("kind") != "tools":
                write_json(outputs / "attempt_issues.json", trial["issues"])
        write_json(folder / "status.json", status)
    if any(req is None for req in requests):
        evidence["missing"].append("部分请求未能通过签名核验，详见对应的 status.json。")
    write_json(stage / "evidence.json", evidence)
