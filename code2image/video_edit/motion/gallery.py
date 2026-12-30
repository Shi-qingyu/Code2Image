"""Write a self-contained, offline browser for PhyCoVE motion runs."""

import json
from pathlib import Path
import re


def write_gallery(root: Path, summary: dict) -> Path:
    """Embed text only. The browser opens media relative to the selected case."""
    rows = []
    fields = ("status", "operation", "tracking", "validation", "changed", "control",
              "measured_ratio", "error", "small_change", "max_coordinate_delta_px", "visibility_frames",
              "contact_responses")
    for key, result in summary["cases"].items():
        if not re.fullmatch(r"(simulation|real)/[\w-]+/[\w-]+", key, re.ASCII):
            raise ValueError(f"Unexpected PhyCoVE path {key!r}")
        instruction = result.get("instruction", "")
        if not instruction and result["status"] in ("executed", "unchanged"):
            try:
                instruction = (root / key / "instruction.txt").read_text(encoding="utf-8")
            except FileNotFoundError:
                pass
        rows.append(dict(path=key, instruction=instruction, **{k: result[k] for k in fields if k in result}))
    # HTML parsers recognize closing script tags even within JSON string literals.
    encoded = json.dumps(rows, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    path = root / "index.html"
    path.write_text(_PAGE.replace("__CASES__", encoded.replace("<", r"\u003c")), encoding="utf-8")
    return path


_PAGE = r"""<!doctype html>
<html lang="zh-CN">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>PhyCoVE · 运动编辑回放</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#101622;color:#ebf3fc;font:15px/1.55 system-ui,sans-serif}
main{max-width:1440px;margin:auto;padding:22px}header,nav,footer,.filters{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
h1{margin:0;font-size:22px}header{justify-content:space-between}p{margin:9px 0}
small,#summary,#detail{color:#afc1d7}a{color:#84dbf6;text-underline-offset:4px}
select,input,button{font:inherit;color:inherit;background:#1b2537;border:1px solid #394961;border-radius:7px;padding:7px 10px;min-width:0}
input{flex:2 1 270px}select{max-width:100%}button{cursor:pointer}button:hover:not(:disabled){background:#294058}
button:disabled{opacity:.4;cursor:auto}button[aria-pressed=true]{background:#9adcf4;color:#102439}
nav{margin:10px 0 18px}#case{flex:1 1 360px}#counter{min-width:70px;text-align:center;font-variant-numeric:tabular-nums}
section{padding:16px;background:#161f2e;border:1px solid #304157;border-radius:12px}
#prompt{font-size:17px;overflow-wrap:anywhere}#detail{margin:8px 0 14px;overflow-wrap:anywhere}
#media{margin-top:12px;text-align:center}img,video{max-width:100%;max-height:72vh;vertical-align:middle}
footer{margin-top:12px;gap:9px 18px}small{display:block;margin:14px 0}
@media(max-width:700px){main{padding:12px}section{padding:10px}#case{flex-basis:100%}}
</style>
<main>
<header><h1>PhyCoVE · 运动编辑回放</h1><a href="summary.json">运行汇总</a></header>
<p id="summary"></p>
<div class="filters">
<input type="search" id="search" placeholder="搜索场景、用例、对象或英文指令" aria-label="搜索">
<select id="split" aria-label="数据集"><option value="">全部数据</option></select>
<select id="scene" aria-label="场景"></select>
<select id="operation" aria-label="编辑类型"><option value="">全部编辑类型</option></select>
<select id="status" aria-label="执行状态"><option value="">全部状态</option></select>
<select id="response" aria-label="接触响应"><option value="">全部接触响应</option>
<option value="held">取消被动运动</option><option value="review">接触需复核</option>
<option value="supported">触发条件保留</option></select>
<label><input type="checkbox" id="small">仅看变化小于 2 像素的用例</label>
<button id="reset">重置</button>
</div>
<nav>
<select id="case" aria-label="用例"></select>
<button id="prev">↑ 上一项</button><span id="counter" aria-live="polite"></span><button id="next">↓ 下一项</button>
</nav>
<section>
<div id="prompt"></div><div id="detail"></div>
<div id="contacts"></div>
<div id="tabs" class="filters"></div><div id="media"></div><footer id="links"></footer>
</section>
<small>蓝色表示源轨迹，橙色表示编辑轨迹，白色表示未改动对象。执行状态记录程序运行结果，检查范围见各项详情。物理合理性仍需复核。可用方向键 ↑ ↓ 切换用例。</small>
</main>
<script type="application/json" id="data">__CASES__</script>
<script>
"use strict";
const $ = id => document.getElementById(id);
const rows = JSON.parse($("data").textContent);
const labels = {simulation:"仿真",real:"实拍",executed:"已执行",unchanged:"无变化",failed:"失败",pending:"等待中",
  structure_and_timing:"结构与时序",object_presence_and_timing:"对象增删与时序",preset_metric:"预设指标",
  sam3:"SAM 3",mixed:"混合跟踪",keyframes_rgb:"关键帧与 RGB 跟踪"};
const label = key => Object.hasOwn(labels,key) ? labels[key] : key;
const responses = {held:"取消被动运动",review:"接触需复核",supported:"触发条件保留",edited:"已调整响应",locked:"对象已锁定",
  preserved:"原触发条件保留",removed:"已移除",missed:"未接触",uncertain:"观测不足",retimed:"接触时间改变",replacement:"替代触发"};
for(const row of rows){
  [row.split,row.scene,row.name] = row.path.split("/");
  row.words = [row.path,row.operation,row.instruction,...(row.changed || [])].join(" ").toLowerCase();
}
function options(id,list){
  const values = new Set(list.map(r=>r[id]).filter(Boolean));
  for(const value of [...values].sort()) $(id).add(new Option(label(value),value));
}
for(const id of ["split","operation","status"]) options(id,rows);
function scenes(){
  $("scene").replaceChildren(new Option("全部场景",""));
  options("scene",rows.filter(r=>!$("split").value || r.split===$("split").value));
}
const counts = ["executed","unchanged","failed","pending"].map(s=>[s,rows.filter(r=>r.status===s).length]);
$("summary").textContent = rows.length+" 个用例  ·  "+counts.filter(x=>x[1]).map(([s,n])=>label(s)+" "+n).join("  ·  ")
  +"  ·  变化较小 "+rows.filter(r=>r.small_change).length;
const files = {"preview.png":"轨迹预览","source.jpg":"源帧","control.mp4":"控制视频","edit.py":"编辑代码",
  "source_motion.npz":"源运动","target_motion.npz":"目标运动","objects.json":"物体信息",
  "instruction.txt":"原始指令","report.json":"轨迹报告","result.json":"执行结果"};
let matches=[], index=0, tab="preview.png";
function show(n){
  index=Math.max(0,Math.min(n,matches.length-1));
  const row=matches[index];
  $("case").selectedIndex=index;
  $("prev").disabled=index===0;
  $("next").disabled=index>=matches.length-1;
  $("counter").textContent=(row?index+1:0)+" / "+matches.length;
  for(const id of ["tabs","media","links","detail","contacts"]) $(id).replaceChildren();
  $("prompt").textContent=row ? row.instruction || row.path : "没有匹配的用例，请调整筛选条件。";
  if(!row) return;
  if(location.hash.slice(1)!==row.path) location.replace("#"+row.path);
  const details=[label(row.status),row.operation,label(row.tracking),row.validation&&"检查范围　"+label(row.validation),
    row.changed?.length&&"改动物体　"+row.changed.join("、"),row.error];
  if(row.measured_ratio!=null) details.push("实测倍率　"+row.measured_ratio.toFixed(3));
  if(row.visibility_frames) details.push("可见性变化　"+row.visibility_frames+" 帧");
  else if(row.max_coordinate_delta_px!=null) details.push("最大坐标变化　"+row.max_coordinate_delta_px.toFixed(2)+" px");
  $("detail").textContent=details.filter(Boolean).join("  ·  ");
  for(const event of row.contact_responses || []){
    const line=document.createElement("p");
    const drivers=Object.entries(event.drivers).map(([k,v])=>k+"（"+responses[v]+"）").join("、");
    line.textContent="源帧 #"+event.frame+"　"+drivers+" → "+event.receiver+"　·　"+responses[event.response];
    $("contacts").append(line);
  }
  if(!["executed","unchanged"].includes(row.status)) return;
  const views=["preview.png","source.jpg"];
  if(row.control) views.push("control.mp4");
  if(!views.includes(tab)) tab=views[0];
  for(const file of views){
    const button=document.createElement("button");
    button.textContent=files[file];
    button.setAttribute("aria-pressed",String(tab===file));
    button.onclick=()=>{tab=file;show(index)};
    $("tabs").append(button);
  }
  for(const [file,title] of Object.entries(files)){
    if(file==="control.mp4" && !row.control) continue;
    const link=document.createElement("a");
    link.href="./"+row.path+"/"+file;
    link.textContent=title;link.target="_blank";link.rel="noopener noreferrer";
    $("links").append(link);
  }
  const video=tab==="control.mp4";
  const node=document.createElement(video?"video":"img");
  if(video){node.controls=true;node.preload="metadata"}else node.alt=files[tab];
  node.onerror=()=>{if(node.isConnected) $("media").textContent="无法预览该文件，请使用下方链接打开。"};
  node.src="./"+row.path+"/"+tab;
  $("media").append(node);
}
function filter(){
  const terms=$("search").value.toLowerCase().trim().split(/\s+/);
  matches=rows.filter(r=>["split","scene","operation","status"].every(k=>!$(k).value||$(k).value===r[k])
    &&(!$("response").value||(r.contact_responses||[]).some(e=>e.response===$("response").value))
    &&(!$("small").checked||r.small_change)&&terms.every(t=>r.words.includes(t)));
  $("case").replaceChildren(...matches.map(r=>new Option(label(r.split)+" / "+r.scene+" / "+r.name,r.path)));
  show(matches.findIndex(r=>r.path===location.hash.slice(1)));
}
$("split").onchange=()=>{scenes();filter()};
for(const id of ["scene","operation","status","response"]) $(id).onchange=filter;
$("search").oninput=filter;
$("small").onchange=filter;
$("reset").onclick=()=>{for(const id of ["search","split","status","operation","response"]) $(id).value="";$("small").checked=false;scenes();filter()};
$("case").onchange=()=>show($("case").selectedIndex);
$("prev").onclick=()=>show(index-1);
$("next").onclick=()=>show(index+1);
document.addEventListener("keydown",e=>{
  if(e.target.matches("input, select, video") || e.ctrlKey || e.altKey || e.metaKey) return;
  if(e.key==="ArrowUp" || e.key==="ArrowDown"){e.preventDefault();show(index+(e.key==="ArrowUp"?-1:1))}
});
scenes();filter();
</script></html>
"""
