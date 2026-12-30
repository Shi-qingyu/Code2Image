"""Offline Chinese review pages for recorded MSPR inputs and outputs."""

import json
from collections import Counter, defaultdict
from html import escape
from pathlib import Path
from urllib.parse import quote

STAGES = {
    "01_qwen": "Qwen 目标定位",
    "02_sam3": "SAM 3 分割与跟踪",
    "03_sam3d": "SAM 3D 资产重建",
    "04_gpt": "GPT 物理建模",
    "05_simulation": "仿真与渲染",
}
IMAGES = {".jpg", ".jpeg", ".png", ".webp", ".gif", ".avif"}
TEXT = {".json", ".jsonl", ".txt", ".log", ".md", ".csv", ".yaml", ".yml"}

STYLE = """
*{box-sizing:border-box}
body{margin:auto;padding:24px 4vw 64px;max-width:1300px;background:#f3f6f8;color:#182d40;
  font:15px/1.65 system-ui,sans-serif;overflow-wrap:anywhere}
h1,h2,h3,p{margin:0 0 .65em}h1{font-size:1.8rem}h2{font-size:1.25rem}h3{font-size:1rem}
header,section,article{background:white;border:1px solid #d9e1e8;border-radius:10px;
  margin:14px 0;padding:clamp(12px,2vw,24px)}
header{border-top:4px solid #06796b}
nav,.gallery,.badges{display:flex;gap:10px;flex-wrap:wrap}
a{color:#075fa0;text-underline-offset:3px}a:hover,summary:hover{color:#04564f}
nav a,.badge{background:#e8f0f6;padding:3px 10px;border-radius:6px}
.ok{background:#d9f3e9;color:#075b43}.warn{color:#8c360d;background:#fff0dc}
.muted,small{color:#536879}.instruction{white-space:pre-wrap;font-size:1.05rem}
summary{cursor:pointer;font-weight:600;padding:.4em 0}
.call{border-top:1px solid #d9e1e8;padding:6px 0}
.call[open]{padding:8px 12px;background:#f7fafb}
.group{margin:12px 0}.links{list-style:none;padding:0;margin:6px 0;columns:310px}
li{break-inside:avoid;margin-bottom:5px}li small{display:inline-block;min-width:4em}
.gallery a{width:180px;font-size:.85rem}img,video{display:block;width:100%;
  background:#162637;border-radius:6px;object-fit:contain}
img{height:118px}video{width:min(100%,480px);max-height:300px}
article h2{font-size:1rem}.badges{margin-bottom:8px}
"""


def _write(root, title, body):
    path = root / "index.html"
    path.write_text(f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline';
 img-src 'self' file:; media-src 'self' file:; base-uri 'none'; form-action 'none'">
<title>{title}</title><style>{STYLE}</style></head>
<body>{body}</body></html>
""", encoding="utf-8")
    return path


def _text(value):
    return escape(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False))


def _url(root, path):
    return quote(path.relative_to(root).as_posix(), safe="/")


def _metadata(folder):
    info = {}
    warnings = []
    for name in ("evidence.json", "status.json", "info.json"):
        path = folder / name
        if not path.is_file() or path.is_symlink():
            continue
        try:
            record = json.loads(path.read_text(encoding="utf-8-sig"))
            if not isinstance(record, dict):
                raise ValueError
            info.update(record)
        except (OSError, ValueError):
            warnings.append(f"{name} 无法读取")
    info["_warnings"] = warnings
    return info


def _status(value):
    css = ""
    if value in ("ok", "success", "completed", "checks_passed"):
        css = "ok"
    elif value in ("failed", "error", "missing", "partial", "interrupted", "unverified", "fallback"):
        css = "warn"
    return f'<span class="badge {css}">{_text(value or "状态未知")}</span>'


def _notes(info):
    notes = [f'<p class="warn">{msg}</p>' for msg in info["_warnings"]]
    if info.get("provenance"):
        notes.append(f'<p>来源　{_text(info["provenance"])}</p>')
    if info.get("error_type"):
        notes.append(f'<p class="warn">异常　{_text(info["error_type"])}</p>')
    missing = info.get("missing")
    if missing:
        items = missing if isinstance(missing, list) else [missing]
        notes.extend(f'<p class="warn">缺失　{_text(item)}</p>' for item in items)
    return "".join(notes)


def _files(root, folder, paths, preview):
    """Limit decoded previews independently of the exhaustive file list."""
    links, docs, gallery = [], [], []
    pictures = videos = 0
    for path in paths:
        label = escape(path.relative_to(folder).as_posix())
        url = _url(root, path)
        ext = path.suffix.lower()
        kind = "文件"
        if ext in IMAGES:
            kind = "图像"
            if preview and pictures < 6:
                gallery.append(f'<a href="{url}"><img loading="lazy" decoding="async" '
                               f'src="{url}" alt="{label}">{label}</a>')
                pictures += 1
        elif ext == ".mp4":
            kind = "视频"
            if preview and videos < 2:
                gallery.append(f'<video controls preload="none" src="{url}" title="{label}"></video>')
                videos += 1
        elif ext in TEXT:
            kind = "文本"
        target = docs if ext in TEXT or ext == ".mp4" else links
        target.append(f'<li><small>{kind}</small><a href="{url}">{label}</a></li>')

    def listing(rows, title):
        if not rows:
            return ""
        html = f'<ul class="links">{"".join(rows)}</ul>'
        if len(rows) > 12:
            return f'<details><summary>{title}（{len(rows)}）</summary>{html}</details>'
        return html

    return (listing(docs, "文本与视频") + f'<div class="gallery">{"".join(gallery)}</div>'
            + listing(links, "图像与其他文件"))


def _contents(root, folder, files, *, preview=True):
    groups = defaultdict(list)
    for path in files:
        parts = path.relative_to(folder).parts
        key = parts[0] if len(parts) > 1 and parts[0] in ("input", "output") else ""
        groups[key].append(path)
    sections = []
    for key, label in (("input", "输入"), ("output", "输出"), ("", "记录与附件")):
        if key in groups:
            listing = _files(root, folder / key, groups[key], preview)
            sections.append(f'<div class="group"><h3>{label}（{len(groups[key])}）</h3>{listing}</div>')
    return "".join(sections)


def _stage(root, stage, title, groups):
    folder = root / stage
    info = _metadata(folder)
    heading = f'<h2>{stage[:2]} · {title} {_status(info["status"]) if info.get("status") else ""}</h2>'
    body = _notes(info) + _contents(root, folder, groups.get(folder, []))
    calls = sorted(p for p in groups if p.parent == folder / "calls")
    if calls:
        rows = []
        for i, call in enumerate(calls):
            record = _metadata(call)
            # SAM 3 may have hundreds of calls. Keep all links, preview only a few.
            preview = len(calls) <= 12 or i < 3 or i == len(calls) - 1
            contents = _contents(root, call, groups[call], preview=preview)
            operation = _text(record.get("operation", ""))
            rows.append(f'<details class="call"><summary>调用 {escape(call.name)}　{operation} '
                        f'{_status(record.get("status"))} · {len(groups[call])} 个文件</summary>'
                        f'{_notes(record)}{contents}</details>')
        hint = "（仅预览前三次和最后一次的媒体）" if len(calls) > 12 else ""
        body += f'<h3>逐次调用（{len(calls)}）{hint}</h3>'
        for offset in range(0, len(rows), 32):
            chunk = "".join(rows[offset:offset + 32])
            if len(rows) > 32:
                end = min(offset + 32, len(rows))
                chunk = f'<details><summary>第 {offset + 1} 至 {end} 次</summary>{chunk}</details>'
            body += chunk
    if not body:
        body = '<p class="muted">暂无阶段记录</p>'
    return f'<section id="{stage}">{heading}{body}</section>'


def write_index(root: Path) -> Path:
    """Write model_io/index.html, including incomplete stages and failed calls."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    for path in sorted(root.rglob("*")):
        if path.is_symlink() or path == root / "index.html":
            continue
        parts = path.relative_to(root).parts
        folder = root
        if parts[0] in STAGES:
            folder = root / parts[0]
            if len(parts) >= 3 and parts[1] == "calls" and (len(parts) > 3 or path.is_dir()):
                folder = folder / "calls" / parts[2]
                groups.setdefault(folder, [])
        if path.is_file():
            groups[folder].append(path)
    info = _metadata(root)
    nav = "".join(f'<a href="#{k}">{title}</a>' for k, title in STAGES.items())
    body = (f'<header><h1>MSPR · 模型输入与输出</h1><div class="badges">'
            f'{_status(info.get("status"))} 模式　{_text(info.get("mode", "未记录"))}</div>'
            f'<p class="instruction">{_text(info.get("instruction", "未记录编辑指令"))}</p>'
            f'{_notes(info)}<nav>{nav}</nav>{_contents(root, root, groups.get(root, []))}</header>')
    body += "".join(_stage(root, key, title, groups) for key, title in STAGES.items())
    return _write(root, "MSPR · 模型输入与输出", body)


def write_batch_index(root: Path) -> Path:
    """Index only case pages that have actually been exported."""
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    counts, rows = Counter(), []
    for path in sorted((root / "cases").glob("*/*/*/model_io/index.html")):
        if not path.is_file() or path.is_symlink():
            continue
        case = path.parent.parent.relative_to(root / "cases").as_posix()
        info = _metadata(path.parent)
        status = str(info.get("status") or "状态未知")
        counts[status] += 1
        rows.append(f'<article><h2><a href="{_url(root, path)}">{escape(case)}</a></h2>'
                    f'<div class="badges">{_status(status)} 模式　{_text(info.get("mode", "未记录"))}</div>'
                    f'<p class="instruction">{_text(info.get("instruction", "未记录编辑指令"))}</p>'
                    f'{_notes(info)}</article>')
    totals = "".join(f'<span>{_status(k)} × {n}</span>' for k, n in sorted(counts.items()))
    body = (f'<header><h1>MSPR · 批量审阅</h1><p>已导出 {len(rows)} 个样本</p>'
            f'<div class="badges">{totals}</div></header>{"".join(rows)}')
    return _write(root, "MSPR · 批量审阅", body)
