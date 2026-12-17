"""Static contact sheet and a local, synchronized view selector. No web server needed."""

from html import escape
import json

from PIL import Image, ImageDraw, ImageFont, ImageOps


def _overview(root, rows, views):
    count = min(len(views), 4)
    angles = [views[i * len(views) // count] for i in range(count)]
    tiles = [("Qwen-Image-2.1", "input.png"), ("Mask", "mask.png"),
             (f"Mesh  {views[0]['azimuth']:g}°", views[0]["mesh"])]
    tiles.extend((f"3DGS  {v['azimuth']:g}°", v["gs"]) for v in angles)
    size, gap, top = 300, 10, 54
    sheet = Image.new("RGB", (gap + len(tiles) * (size + gap), top + len(rows) * (size + gap)), "white")
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.load_default(size=20)
    for col, (label, name) in enumerate(tiles):
        x = gap + col * (size + gap)
        draw.text((x + size / 2, top / 2), label, fill="#24343c", font=font, anchor="mm")
        for row, (folder, _, _) in enumerate(rows):
            with Image.open(folder / name) as image:
                tile = ImageOps.contain(image.convert("RGB"), (size, size), Image.Resampling.LANCZOS)
                sheet.paste(tile, (x, top + row * (size + gap)))
    sheet.save(root / "overview.png")


def _section(folder, sample, info):
    key = folder.name
    downloads = (("Qwen PNG", "qwen.png"), ("Mask", "mask.png"), ("3DGS PLY", "gaussians.ply"),
                 ("Mesh GLB", "mesh.glb"), ("NPZ", "gaussians.npz"), ("相机与姿态", "reconstruction.json"))
    links = "".join(f'<a href="{key}/{path}">{name}</a>' for name, path in downloads)
    return f"""
    <section data-folder="{key}">
      <h2>{key} &nbsp; {escape(sample['subject'])}</h2>
      <p>Seed {sample['seed']} · 掩码来自 {escape(sample['mask_source'])} ·
        {info['gaussians']:,} 个高斯 · {info['vertices']:,} 个顶点 · {info['triangles']:,} 个三角面</p>
      <div class="panels">
        <a href="{key}/input.png"><img src="{key}/input.png" alt="输入图">Qwen-Image-2.1</a>
        <a data-kind="gs"><img alt="高斯渲染">3D Gaussian</a>
        <a data-kind="mesh"><img alt="网格灰模">Mesh · 灰模</a>
      </div>
      <footer>{links}</footer>
    </section>"""


def make_gallery(root, samples):
    rows = []
    for index, sample in enumerate(samples):
        folder = root / f"{index:03d}"
        info = json.loads((folder / "reconstruction.json").read_text())
        rows.append((folder, sample, info))
    views = rows[0][2]["views"]
    _overview(root, rows, views)
    # Only the file names and angles are shared. Camera matrices vary by object.
    controls = [{key: v[key] for key in ("azimuth", "elevation", "gs", "mesh")} for v in views]
    sections = "".join(_section(*row) for row in rows)
    page = _PAGE.replace("{{views}}", json.dumps(controls)).replace("{{sections}}", sections)
    (root / "index.html").write_text(page, encoding="utf-8")


_PAGE = """<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Qwen-Image-2.1 × SAM 3D Objects</title>
<style>
*{box-sizing:border-box}
body{font:15px/1.5 system-ui,sans-serif;margin:0 auto;padding:24px 4vw 60px;max-width:1580px;color:#19323a}
h1{font-size:clamp(24px,4vw,38px);letter-spacing:-.04em;margin:0}
h2{font-size:18px;margin:0;overflow-wrap:anywhere}
p{color:#52676e;margin:6px 0 16px}
a{color:#126663;text-underline-offset:4px}
nav,footer{display:flex;align-items:center;gap:8px;flex-wrap:wrap}
nav{position:sticky;top:0;background:#fff;padding:14px 0;border-bottom:1px solid #dce3e5}
button{font:inherit;cursor:pointer;border:1px solid #dce3e5;background:#fff;border-radius:6px;padding:5px 14px}
button:hover{background:#e9f2f1}
button[aria-pressed=true]{background:#175c58;color:white;border-color:#175c58}
section{padding:28px 0;border-bottom:1px solid #dce3e5}
.panels{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;text-align:center}
.panels a{color:inherit;font-weight:600;text-decoration:none}
img{display:block;width:100%;aspect-ratio:1;object-fit:contain;background:#f3f5f7;margin-bottom:8px;border-radius:8px}
footer{margin-top:18px;gap:8px 20px;font-size:14px}
@media(max-width:600px){.panels{grid-template-columns:1fr 1fr}.panels a:first-child{grid-column:span 2;width:50%;margin:auto}}
</style>
<h1>Qwen-Image-2.1 × SAM 3D Objects</h1>
<p>用左右方向键同步切换视角，点击图片查看原图。角度相对预测的输入朝向，物体已重新居中。
<a href="overview.png">总览图</a></p>
<nav aria-label="方位角"><span id="pitch"></span></nav>
<main>{{sections}}</main>
<script>
const views = {{views}};
const bar = document.querySelector('nav');
let index = 0;
function show(i) {
  index = (i + views.length) % views.length;
  const view = views[index];
  document.querySelector('#pitch').textContent = '仰角 ' + view.elevation + '° · 方位角';
  bar.querySelectorAll('button').forEach((b,j) => b.setAttribute('aria-pressed', String(j === index)));
  document.querySelectorAll('[data-kind]').forEach(a => {
    const path = a.closest('section').dataset.folder + '/' + view[a.dataset.kind];
    a.href = path;
    a.querySelector('img').src = path;
  });
}
views.forEach((v,i) => {
  const button = document.createElement('button');
  button.textContent = v.azimuth + '°';
  button.onclick = () => show(i);
  bar.append(button);
});
document.addEventListener('keydown', e => {
  if (e.key === 'ArrowRight') show(index + 1);
  if (e.key === 'ArrowLeft') show(index - 1);
});
show(0);
</script>
</html>"""
