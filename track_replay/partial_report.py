"""Generate a local threshold explorer. The test table stays locked."""
import json

from benchmark import RESULTS
from report import CSS

EXTRA = """
section{grid-template-columns:56% 44%}table{border-collapse:collapse;width:100%;margin-top:15px}
th,td{text-align:right;font-size:16px;padding:13px 6px;border-bottom:1px solid #dfe6e2}
th:first-child,td:first-child{text-align:left}th{font-size:14px;color:#516666}
tr:nth-child(3){background:#e2f5eb;color:#086350}
#chart{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:20px 0}
#chart div{border-top:1px solid #68888a;padding-top:12px}
strong{font-size:34px;display:block;margin:6px 0;color:#80f2c8}
input{width:100%;accent-color:#80f2c8;margin:15px 0}
button{color:white;background:transparent;border:1px solid #749999;padding:7px 12px;cursor:pointer}
span small{font-weight:normal} .row{margin-top:14px}article p{margin-top:18px}
@media(max-width:850px){section{display:block}article{overflow:auto}}
"""
SCRIPT = """
const slider=document.querySelector('input'), rows=data.curves.Radius;
const set=(key,v)=>document.getElementById(key).textContent=v;
const saved=rows.findIndex(r=>r.threshold===data.chosen.Radius.threshold);
function update(){
  const r=rows[slider.value];
  set("radius",(-r.threshold).toFixed(2)+" m");
  set("precision",(100*r.precision).toFixed(2)+"%");
  set("recall",(100*r.recall).toFixed(2)+"%");
  set("errors",r.absent_link+r.swap);
  set("missed",r.skipped);
  set("status",r.precision>=0.97?"Meets the 97% precision target":"Below the 97% precision target");
}
function resetRadius(){slider.value=saved; update()}
slider.max=rows.length-1;
slider.oninput=update;
document.querySelector("button").onclick=resetRadius;
resetRadius();
"""


def page(data):
    rows = ""
    for name, stats in data["results"].items():
        rows += (f'<tr><td>{name}</td><td>{stats["correct"]:,}</td>'
                 f'<td>{stats["absent_link"]}</td><td>{stats["swap"]}</td>'
                 f'<td>{stats["skipped"]}</td><td>{stats["precision"]:.2%}</td>'
                 f'<td>{stats["recall"]:.2%}</td></tr>')
    radius = -data["chosen"]["Radius"]["threshold"]
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Track replay | Changing rosters</title><style>{CSS}{EXTRA}</style><main>
    <header><span><b>VISION LAB</b> &nbsp; TRACK REPLAY &nbsp; / &nbsp; 02</span>
    <span>SkillCorner Open Data &nbsp; · &nbsp; Match 2017461</span></header>
    <h1>When should a track stay unmatched?</h1>
    <p>After a one-second gap, {data["absent"]} of {data["tracks"]:,} tracks have no endpoint.
    Another {data["arrivals"]} detections have no eligible history.</p>
    <section><article><div class="tag">Second half &nbsp; / &nbsp; {data["test"]} windows &nbsp; / &nbsp; fixed settings</div>
    <h2>Identity recovery on unseen frames</h2>
    <table><tr><th>Rule</th><th>Right</th><th>Absent</th><th>Swaps</th><th>Skips</th><th>Precision</th><th>Recall</th></tr>
    {rows}</table>
    <p><b>Absent</b> counts links made after a player disappears. <b>Swaps</b> assign a visible player the wrong endpoint. <b>Skips</b> leave a visible player unmatched.</p>
    <p class="note">The distance rule uses a {radius:.2f} m radius. Both thresholds were selected on the first half before scoring this table.</p>
    </article><aside><div class="tag">First half &nbsp; / &nbsp; {data["validation"]} validation windows</div>
    <div class="row"><label for="slider">Distance limit &nbsp; <b id="radius"></b></label><button>Reset</button></div>
    <input id="slider" type="range" min="0" step="1">
    <div id="chart" aria-live="polite">
    <div>Precision<strong id="precision"></strong></div><div>Recall<strong id="recall"></strong></div>
    <div>Wrong links<strong id="errors"></strong></div><div>Skipped visible tracks<strong id="missed"></strong></div></div>
    <p id="status"></p></aside></section>
    <footer><span>Melbourne Victory &nbsp; / &nbsp; Auckland FC</span>
    <span>Move the slider to explore validation only</span></footer>
    </main><script>const data={json.dumps(data)};{SCRIPT}</script></html>"""


if __name__ == "__main__":
    scores = json.loads((RESULTS / "partial.json").read_text(encoding="utf-8"))
    (RESULTS / "partial.html").write_text(page(scores), encoding="utf-8")
