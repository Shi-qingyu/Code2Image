"""Write a self-contained, local-file-compatible reconstruction browser."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from urllib.parse import quote


def write_gallery(out: Path, rows: list[dict]) -> None:
    out.mkdir(parents=True, exist_ok=True)
    entries = []
    for row in rows:
        item = {k: row.get(k) for k in (
            "benchmark", "split", "sample_id", "status", "frames", "fps", "error"
        )}
        if row["status"] == "done":
            folder = str(row["folder"])
            if "\\" in folder or any(p in ("", ".", "..") for p in folder.split("/")):
                raise ValueError(f"Expected a relative sample directory, got {folder!r}")
            item["base"] = "./" + quote(folder) + "/"
            item["poster"] = (out / folder / "poster.jpg").is_file()
        entries.append(item)
    # Never allow sample IDs, model text or errors to close the data script.
    data = json.dumps(entries, ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    with NamedTemporaryFile("w", dir=out, encoding="utf-8", delete=False) as stream:
        tmp = Path(stream.name)
        stream.write(_PAGE.replace("__ENTRIES__", data))
    tmp.replace(out / "index.html")


_PAGE = r"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CodingDino · 视频重建</title>
<style>
*{box-sizing:border-box}
:root{color-scheme:dark;--bg:#101416;--panel:#191f22;--line:#323a3e;--dim:#9eadb4;--accent:#a7ebc6}
body{margin:0;background:var(--bg);color:#f0f4f2;font:14px/1.55 system-ui,sans-serif}
header,nav,footer,.bar{display:flex;align-items:center;justify-content:space-between;gap:12px;flex-wrap:wrap}
header{padding:20px 3vw;border-bottom:1px solid var(--line)}
h1,h2{margin:0;font-size:20px;font-weight:600;overflow-wrap:anywhere}
h1 b{color:var(--accent);margin-right:16px}h2{font-size:clamp(17px,1.8vw,26px);line-height:1.35}
small,#info,#total,#position,#matched{color:var(--dim);font-size:13px;font-variant-numeric:tabular-nums}
main{display:grid;grid-template-columns:minmax(290px,23vw) minmax(0,1fr);gap:3vw;padding:28px 3vw;max-width:1900px;margin:auto}
aside{display:flex;flex-direction:column;max-height:calc(100vh - 130px);gap:12px}
input,select,button,a{border:1px solid var(--line);background:var(--panel);font:inherit;color:inherit;
 border-radius:8px;padding:8px 12px;min-width:0;text-decoration:none}
button,select,a{cursor:pointer}button:hover:not(:disabled),a:hover,select:hover{border-color:var(--accent)}
:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
button:disabled{opacity:.38;cursor:default}button[aria-pressed=true],a{background:var(--accent);color:#13281f;font-weight:600}
.filters{display:grid;grid-template-columns:1fr 1fr;gap:8px}
input,#bench{grid-column:1/-1}
#list{position:relative;overflow:auto;scrollbar-width:thin;min-height:120px;border-top:1px solid var(--line)}
#list button{text-align:left;display:block;border:0;border-bottom:1px solid var(--line);border-radius:0;
 background:transparent;width:100%;padding:12px 10px;outline-offset:-2px}
#list button:hover{background:#21292d}#list button[aria-current=true]{background:#203731;box-shadow:inset 3px 0 var(--accent)}
#list span{display:block;white-space:nowrap;text-overflow:ellipsis;overflow:hidden}
#list small{display:flex;justify-content:space-between;gap:6px;margin-top:4px}
i{font-style:normal;flex-shrink:0}i.done{color:var(--accent)}i.failed{color:#ff9e86}
section{min-width:0}#info{margin-bottom:6px}nav{margin:20px 0 12px}
.buttons{display:flex;gap:6px;align-items:center}
#screen{display:grid;grid-template:minmax(0,1fr)/minmax(0,1fr);place-items:center;background:#080b0c;border:1px solid var(--line);
 border-radius:12px;overflow:hidden;aspect-ratio:16/9;max-height:65vh}
video{display:block;width:100%;height:100%;min-height:0;object-fit:contain}
#message{white-space:pre-wrap;overflow-wrap:anywhere;overflow:auto;max-height:100%;padding:24px;color:#ccd8d8}
footer{margin-top:14px}#position{text-align:center;min-width:70px}
[hidden]{display:none!important}
@media(max-width:850px){main{display:flex;flex-direction:column;padding:18px;gap:24px}
 section{order:-1}aside{max-height:65vh}header{padding:14px 18px}h1{font-size:17px}
 nav{margin:12px 0}button,a{padding:7px 10px}}
</style>
<header><h1><b>CodingDino</b>视频重建</h1><div id="total"></div></header>
<main>
<aside>
 <div class="filters">
  <input id="query" type="search" aria-label="搜索样本" placeholder="搜索样本 ID 或基准名称">
  <select id="bench" aria-label="基准"></select>
  <select id="split" aria-label="拆分"></select>
  <select id="status" aria-label="状态"></select>
 </div>
 <div id="matched"></div>
 <div id="list" aria-label="样本列表"></div>
</aside>
<section>
 <div id="info"></div><h2 id="name" aria-live="polite"></h2>
 <nav>
  <div class="buttons"><button id="pair">原片与重建对比</button><button id="render">仅重建</button></div>
  <a id="code" hidden>下载代码 ↓</a>
 </nav>
 <div id="screen"><video controls playsinline loop preload="metadata" hidden></video><div id="message"></div></div>
 <footer><small>↑ ↓ 切换样本</small>
  <div class="buttons"><button id="prev">上一条</button><span id="position"></span><button id="next">下一条</button></div>
 </footer>
</section>
</main>
<script type="application/json" id="data">__ENTRIES__</script>
<script>
'use strict';
const $ = id => document.getElementById(id);
const records = JSON.parse($('data').textContent);
const labels = {done:'已完成',failed:'失败',pending:'待处理'};
const player = document.querySelector('video');
let rows = [], index = -1, pair = true;
$('total').textContent = '已完成 ' + records.filter(r=>r.status==='done').length + ' / ' + records.length;
function options(id, title, values, names = {}) {
  const select = $(id), previous = select.value;
  select.replaceChildren(new Option(title, ''));
  for (const v of new Set(values.filter(Boolean))) select.add(new Option(names[v] || v, v));
  if (values.includes(previous)) select.value = previous;
}
function selectSample(i, switching = false) {
  const row = rows[i], ready = row?.status === 'done';
  const resume = !player.paused, time = switching ? player.currentTime : 0;
  const list = $('list');
  if (index >= 0) list.children[index]?.removeAttribute('aria-current');
  index = i;
  if (row) {
    const selected = list.children[i];
    selected.setAttribute('aria-current', 'true');
    if (selected.offsetTop < list.scrollTop || selected.offsetTop + selected.offsetHeight > list.scrollTop + list.clientHeight)
      list.scrollTop = selected.offsetTop - list.clientHeight / 2;
  }
  $('info').textContent = row ? [row.benchmark,row.split,row.frames && row.frames+' 帧',row.fps && row.fps+' fps'].filter(Boolean).join('  /  ') : '';
  $('name').textContent = row ? row.sample_id : '没有匹配的样本';
  $('position').textContent = (i+1) + ' / ' + rows.length;
  $('prev').disabled = i <= 0;
  $('next').disabled = i >= rows.length - 1;
  $('pair').setAttribute('aria-pressed',pair);
  $('render').setAttribute('aria-pressed',!pair);
  $('pair').disabled = $('render').disabled = !ready;
  $('code').hidden = player.hidden = !ready;
  $('message').hidden = ready;
  $('message').textContent = row ? row.error || labels[row.status] : '请调整筛选条件';
  player.pause();
  player.removeAttribute('poster');
  player.onloadedmetadata = player.onerror = null;
  if (!ready) {
    player.removeAttribute('src');
    player.load();
    $('code').removeAttribute('href');
    return;
  }
  $('code').href = row.base + 'scene.html.txt';
  $('code').download = row.sample_id + '.html.txt';
  if (pair && row.poster) player.poster = row.base + 'poster.jpg';
  player.onerror = () => {
    player.hidden = true;
    $('message').hidden = false;
    $('message').textContent = '视频加载失败，请检查输出文件';
  };
  player.onloadedmetadata = () => {
    if (time > 0 && time < player.duration) player.currentTime = time;
  };
  player.src = row.base + (pair ? 'comparison.mp4' : 'render.mp4');
  if (resume) player.play().catch(()=>{});
}
function filter() {
  const current = rows[index], query = $('query').value.trim().toLowerCase();
  const base = records.filter(r=>!$('bench').value || r.benchmark===$('bench').value);
  options('split','全部拆分',base.map(r=>r.split));
  rows = base.filter(r=>(!$('split').value || r.split===$('split').value)
    && (!$('status').value || r.status===$('status').value)
    && [r.benchmark,r.split,r.sample_id].join(' ').toLowerCase().includes(query));
  $('matched').textContent = '匹配 ' + rows.length + ' 条';
  $('list').replaceChildren(...rows.map((r,i)=>{
    const button = document.createElement('button'), id = document.createElement('span');
    const meta = document.createElement('small'), status = document.createElement('i');
    id.textContent = button.title = r.sample_id;
    meta.textContent = [r.benchmark,r.split].filter(Boolean).join(' / ');
    status.className = r.status;
    status.textContent = labels[r.status];
    meta.append(status);
    button.append(id,meta);
    button.onclick = () => selectSample(i);
    return button;
  }));
  const keep = rows.indexOf(current);
  selectSample(!rows.length ? -1 : keep >= 0 ? keep : Math.max(0,rows.findIndex(r=>r.status==='done')));
}
options('bench','全部基准',records.map(r=>r.benchmark));
options('status','全部状态',Object.keys(labels),labels);
for (const id of ['bench','status','split']) $(id).onchange = filter;
$('query').oninput = filter;
$('prev').onclick = () => selectSample(index-1);
$('next').onclick = () => selectSample(index+1);
$('pair').onclick = () => { if (!pair) { pair=true; selectSample(index,true); } };
$('render').onclick = () => { if (pair) { pair=false; selectSample(index,true); } };
document.addEventListener('keydown',e=>{
  if (e.target.matches('input,select,video') || e.altKey || e.metaKey || e.ctrlKey) return;
  if (e.key==='ArrowUp' || e.key==='ArrowDown') {
    e.preventDefault();
    $(e.key==='ArrowUp' ? 'prev' : 'next').click();
  }
});
filter();
</script>
</html>
"""
