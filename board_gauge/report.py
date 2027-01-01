"""Generate a self-contained view selector with per-point errors."""
from base64 import b64encode
import json

import cv2 as cv
import numpy as np


def isolate_board(gray, points):
    """Keep only the target. Rotate portrait views for the display."""
    mask = np.zeros_like(gray)
    cv.fillConvexPoly(mask, cv.convexHull(np.rint(points).astype(np.int32)), 255)
    mask = cv.dilate(mask, np.ones((29, 29), np.uint8))
    board = np.where(mask, gray, np.uint8(28))
    h, w = board.shape
    xy = points.copy()
    if np.ptp(xy[:, 1]) > np.ptp(xy[:, 0]):
        board = cv.rotate(board, cv.ROTATE_90_CLOCKWISE)
        xy = np.column_stack((h - 1 - xy[:, 1], xy[:, 0]))
    center = (xy.max(axis=0) + xy.min(axis=0)) / 2
    scale = np.min([560, 400] / np.ptp(xy, axis=0))
    shift = [320, 240] - center * scale
    matrix = np.column_stack((np.eye(2) * scale, shift))
    return cv.warpAffine(board, matrix, (640, 480), borderValue=28), xy * scale + shift


def render(views, records, scores, checks, layouts):
    frames = {}
    for name, (gray, points) in views.items():
        gray, points = isolate_board(gray, points)
        jpg = b64encode(cv.imencode(".jpg", gray)[1]).decode("ascii")
        errors = records[name]["errors"]
        frames[name] = dict(jpg=jpg, points=points.tolist(),
                            errors={m: (e * 100).tolist() for m, e in errors.items()})
    settings = dict(frames=frames, checks=checks.tolist(), layouts=layouts, scores=scores)
    return PAGE.replace("DATA_HERE", json.dumps(settings, allow_nan=False))


PAGE = """<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Board Gauge · Calibration audit</title>
<style>
*{box-sizing:border-box}body{max-width:1220px;margin:auto;background:#101721;color:#eff4fa;
font:16px 'Segoe UI',sans-serif;padding:28px 4%;font-variant-numeric:tabular-nums}
header{color:#74d7cd;font:600 14px Consolas,monospace;letter-spacing:2px}
h1{font-size:34px;letter-spacing:-.7px;margin:10px 0 4px}p{color:#b6c4d2;line-height:1.45;margin:6px 0 16px}
nav,main,.legend{display:flex;align-items:center;gap:22px;flex-wrap:wrap}
select{margin-left:7px;border-radius:6px;border:1px solid #536478;color:white;background:#202e40;
padding:6px 12px;font:inherit}main{align-items:flex-start;margin:20px auto}
figure{margin:0;flex:1;min-width:280px}figcaption{display:flex;justify-content:space-between;
font-size:17px;font-weight:600;margin-bottom:9px}svg{display:block;width:100%;border-radius:8px}
.legend{gap:15px;margin-left:auto;font-size:14px}i{display:inline-block;width:11px;height:11px;
margin-right:5px;border-radius:50%}b{color:#74d7cd}section{border-top:1px solid #344457;padding-top:14px}
table{width:100%;border-collapse:collapse;font-size:15px;text-align:right}th,td{padding:7px 8px}
th{color:#aebfd1}th:first-child,td:first-child{text-align:left}tr.active{background:#1b3341;color:#92e7db}
@media(max-width:850px){.legend{margin:0}body{padding:16px}nav{gap:10px}}
</style>
<header>VISION LAB &nbsp; / &nbsp; BOARD GAUGE &nbsp; / &nbsp; OPENCV</header>
<h1>Where should the four reference points go?</h1>
<p>Each dot measures position error as a percentage of one square's side. Hover for the exact value.</p>
<nav><label>View<select id="photo"></select></label>
<label>Anchors<select id="layout"><option>Wide</option><option>Center</option></select></label>
<div class="legend"><span>□ Anchor</span><span><i style="background:#40dbc5"></i>≤ 2%</span>
<span><i style="background:#ffd069"></i>2–5%</span><span><i style="background:#ff655f"></i>Over 5%</span></div></nav>
<main id="plots"></main><section><header>ALL VIEWS &nbsp; / &nbsp; 13 PHOTOS × 46 CHECKS</header>
<table><thead><tr><th>Mapping</th><th>Median</th><th>95th percentile</th><th>Over 5%</th></tr></thead>
<tbody id="rows"></tbody></table></section>
<script>
const {frames,checks,layouts,scores} = DATA_HERE;
const menu = document.getElementById('photo'), layout = document.getElementById('layout');
for(const name of Object.keys(frames)) menu.add(new Option(name,name));
menu.value='left06.jpg';
function panel(name, title, mode) {
  const frame = frames[name], key = layout.value+' / '+mode;
  const [a,b,c,d]=layouts[layout.value];
  const polygon=[a,b,c,d].map(i=>frame.points[i].join(',')).join(' ');
  const dots=checks.map((id,j)=>{
    const [x,y]=frame.points[id], e=frame.errors[key][j];
    const color=e>5?'#ff655f':e>2?'#ffd069':'#40dbc5';
    return `<circle cx="${x}" cy="${y}" r="6" fill="${color}" stroke="#111923" stroke-width="1.5"><title>${e.toFixed(2)}%</title></circle>`;
  }).join('');
  const boxes=layouts[layout.value].map(i=>{
    const [x,y]=frame.points[i];
    return `<rect x="${x-7}" y="${y-7}" width="14" height="14" fill="#162233" stroke="white" stroke-width="3"/>`;
  }).join('');
  return `<figure><figcaption>${title}<b>p95 &nbsp;${scores[key].view_p95[name].toFixed(2)}%</b></figcaption>
  <svg viewBox="0 0 640 480" role="img" aria-label="${title} errors on ${name}">
  <image width="640" height="480" href="data:image/jpeg;base64,${frame.jpg}"/>
  <polygon points="${polygon}" fill="none" stroke="#fff" stroke-dasharray="6 4" stroke-width="2"/>
  ${dots}${boxes}</svg></figure>`;
}
function draw(){
  document.getElementById('plots').innerHTML=panel(menu.value,'Raw coordinates','raw')+
    panel(menu.value,'After lens correction','corrected');
  document.getElementById('rows').innerHTML=Object.entries(scores).map(([method,s])=>
    `<tr class="${method.startsWith(layout.value)?'active':''}"><td>${method}</td>
    <td>${s.median.toFixed(2)}%</td><td>${s.p95.toFixed(2)}%</td><td>${s.over_five} / 598</td></tr>`).join('');
}
menu.onchange=layout.onchange=draw;
draw();
</script></html>"""
