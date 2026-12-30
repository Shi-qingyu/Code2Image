import json
from html.parser import HTMLParser
from urllib.parse import unquote, urlsplit

from code2image.mspr.review.page import write_batch_index, write_index


def _put(path, value=""):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not isinstance(value, str):
        value = json.dumps(value, ensure_ascii=False)
    path.write_text(value, encoding="utf-8")


class _Tags(HTMLParser):
    def __init__(self, text):
        super().__init__()
        self.tags = []
        self.feed(text)
        self.close()

    def handle_starttag(self, tag, attrs):
        self.tags.append((tag, dict(attrs)))

    def local_files(self, root):
        paths = set()
        for tag, attrs in self.tags:
            assert tag not in {"script", "iframe", "base"}
            assert not any(name.startswith("on") for name in attrs)
            for key in ("src", "href"):
                url = attrs.get(key)
                if not url or url.startswith("#"):
                    continue
                parts = urlsplit(url)
                assert not (parts.scheme or parts.netloc or parts.query or parts.fragment)
                target = root / unquote(parts.path)
                assert target.resolve().is_relative_to(root.resolve())
                assert target.is_file()
                if tag == "a":
                    paths.add(target)
        return paths


def test_review_preserves_links_and_escapes_metadata(tmp_path):
    root = tmp_path / "model_io"
    call = root / "01_qwen/calls/0000"
    _put(root / "info.json", dict(instruction='<script>alert("x")</script>', mode="online", status="failed"))
    _put(root / "01_qwen/input/source.mp4")
    _put(root / "01_qwen/evidence.json", dict(provenance="记录 & 还原", missing=["原始响应"]))
    _put(call / "input/嵌套/帧 #2?.png")
    _put(call / 'output/答案"><img onerror="bad">.txt')
    _put(call / "status.json", dict(status="success"))
    _put(root / "04_gpt/output/reply.json", {"key": "value"})
    _put(root / "05_simulation/output/draft.mp4")
    _put(root / "05_simulation/input/model.json")
    _put(root / "04_gpt/status.json", "{")
    files = {p for p in root.rglob("*") if p.is_file()}
    path = write_index(root)
    assert path == root / "index.html"
    html = path.read_text(encoding="utf-8")
    assert "&lt;script&gt;" in html and "记录 &amp; 还原" in html
    assert "原始响应" in html and "status.json 无法读取" in html
    assert "暂无阶段记录" in html and "调用 0000" in html and "success" in html
    assert "%20%232%3F.png" in html and str(tmp_path) not in html
    tags = _Tags(html)
    assert tags.local_files(root) == files
    assert any(tag == "img" and a["loading"] == "lazy" for tag, a in tags.tags)
    videos = [a for tag, a in tags.tags if tag == "video"]
    assert len(videos) == 2 and all("controls" in a and a["preload"] == "none" for a in videos)
    assert write_index(root).read_text(encoding="utf-8") == html


def test_review_many_masks_keep_all_links_without_loading_every_image(tmp_path):
    root = tmp_path / "model_io"
    stage = root / "02_sam3"
    for i in range(48):
        _put(stage / f"calls/{i:04d}/output/mask.png")
        _put(stage / f"output/masks/object/{i:05d}.png")
    tags = _Tags(write_index(root).read_text(encoding="utf-8"))
    assert tags.local_files(root) == set(stage.rglob("*.png"))
    calls = [a for tag, a in tags.tags if tag == "details" and a.get("class") == "call"]
    assert len(calls) == 48 and all("open" not in a for a in calls)
    assert 0 < sum(tag == "img" for tag, _ in tags.tags) <= 10


def test_review_batch_indexes_only_exported_cases(tmp_path):
    a = tmp_path / "cases/real/场景 #1/编辑/model_io"
    b = tmp_path / "cases/simulation/test/edit/model_io"
    _put(a / "info.json", dict(instruction="<移动> & 停止", status="unverified", mode="replay"))
    _put(tmp_path / "cases/real/test/missing/model_io/info.json", dict(instruction="尚未导出"))
    pages = {write_index(a), write_index(b)}
    html = write_batch_index(tmp_path).read_text(encoding="utf-8")
    assert "已导出 2 个样本" in html and "尚未导出" not in html
    assert "&lt;移动&gt; &amp; 停止" in html and "replay" in html
    assert "unverified" in html and "状态未知" in html
    assert _Tags(html).local_files(tmp_path) == pages
