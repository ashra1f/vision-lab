"""Build three linked, self-contained result pages from the measured scores."""
import json
from math import dist

from benchmark import RESULTS

CSS = """
*{box-sizing:border-box}body{margin:0;background:#f5f4ed;color:#142e32;font:17px Arial,sans-serif}
main{width:min(1120px,96%);margin:28px auto}header,nav,footer,.row{display:flex;align-items:center;justify-content:space-between}
header,footer,.tag{font: bold 13px Consolas,monospace;letter-spacing:1px;text-transform:uppercase}
header{border-bottom:2px solid;padding-bottom:15px}header b{background:#18353b;color:white;padding:6px 10px}
h1{font-size:38px;letter-spacing:-1.3px;margin:22px 0 7px}h2{font-size:21px;margin:10px 0 14px}
p{margin:0;line-height:1.42}a{text-decoration:none;display:inline-block;color:inherit;padding:10px 15px;border:1px solid #9faeaa}
.active{color:#fff;background:#153b40}section{display:grid;grid-template-columns:52% 48%;margin:24px 0 16px}
article{padding:25px 28px;background:#fff}aside{background:#102e33;color:#fff;padding:25px 28px}
.tag{color:#42736c}aside .tag{color:#a7e7d4}.row{margin-top:16px}.row b{font-size:18px}
.bar{margin-top:6px;background:#e6eeed;height:9px}.bar div{height:100%;background:#789591}
.rule{margin:24px 0 16px;border-top:1px solid #ccd7d5}.note{font-size:15px;color:#516666}
svg{width:100%;height:258px;background-color:#1a4145;background-image:linear-gradient(#2c5055 1px,transparent 1px),linear-gradient(90deg,#2c5055 1px,transparent 1px);background-size:28px 28px}
aside p{font-size:15px;line-height:1.55;margin-top:8px}footer{font-weight:normal;letter-spacing:.3px}
@media(max-width:850px){section{display:block}nav,header,footer{align-items:flex-start;flex-direction:column;gap:14px}}
"""


def diagram(case):
    # Isolate a single wrong association so the assigned and reference endpoints
    # remain legible even when the full frame contains many overlapping players.
    i = next(i for i, j in enumerate(case["assignment"]) if i != j)
    j = case["assignment"][i]
    start, forecast = case["start"][i], case["predicted"][i]
    right, chosen = case["end"][i], case["end"][j]
    points = [start, forecast, right, chosen]
    xs, ys = zip(*points)
    scale = min(320 / max(.01, max(xs)-min(xs)), 180 / max(.01, max(ys)-min(ys)))
    cx, cy = (max(xs)+min(xs))/2, (max(ys)+min(ys))/2

    def xy(p):
        return 240 + (p[0]-cx)*scale, 128 - (p[1]-cy)*scale

    def line(p, q, color, dash=""):
        x, y = xy(p)
        u, v = xy(q)
        return (f'<line x1="{x}" y1="{y}" x2="{u}" y2="{v}" stroke="{color}" '
                f'stroke-width="3" stroke-dasharray="{dash}"/>')

    mint, coral = "#80f2c8", "#ff9576"
    svg = '<svg viewBox="0 0 480 258" role="img" aria-label="One failed player association">'
    svg += line(start, forecast, "#fff", "5 5") + line(start, right, mint)
    svg += line(forecast, chosen, coral)
    for p, label, color, offset in zip(points, ["Start", "Forecast", "True", "Assigned"],
                                        ["white", "white", mint, coral], [-15, 25, -15, 25]):
        x, y = xy(p)
        if label == "Forecast" and y > 205 and dist(xy(forecast), xy(chosen)) < 45:
            offset = -16
        svg += (f'<circle cx="{x}" cy="{y}" r="6" fill="{color}" stroke="#102e33" stroke-width="2"/>'
                f'<text x="{x}" y="{y+offset}" fill="{color}" font-size="15" font-weight="bold" '
                f'text-anchor="middle" stroke="#1a4145" stroke-width="4" paint-order="stroke">{label}</text>')
    return svg + "</svg>", dist(forecast, right), dist(forecast, chosen)


def render(result, all_scores):
    gap, count = result["gap"], result["players"]
    case = result["example"]
    chart, true_dist, assigned_dist = diagram(case)
    links = "".join(f'<a href="gap{r["gap"]}.html" class="{"active" if r == result else ""}">'
                    f'{r["gap"]/10:.1f} s</a>' for r in all_scores)
    bars = ""
    for name, stats in result["models"].items():
        wrong = stats["wrong"]
        pct = 100 * wrong / count
        color = "#058469" if name == "Fitted motion" else "#789591"
        bars += f"""<div class="row"><span>{name}</span><b>{wrong} &nbsp;·&nbsp; {pct:.2f}%</b></div>
        <div class="bar"><div style="width:{pct*5}%;background:{color}"></div></div>"""
    close = result["spacing"][0]
    failed = result["models"]["Fitted motion"]["failed_windows"]
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Track replay | {gap/10:.1f} seconds</title><style>{CSS}</style><main>
    <header><span><b>VISION LAB</b> &nbsp; TRACK REPLAY</span><span>Melbourne V FC &nbsp; / &nbsp; Auckland FC &nbsp; · &nbsp; 17 May 2025</span></header>
    <nav><div><h1>Who comes back after the gap?</h1>
    <p>Fit on the first half. Test on shuffled detections from the second half.</p></div>
    <div>{links}</div></nav>
    <section><article><div class="tag">Wrong identities &nbsp; / &nbsp; {count:,} assignments</div>
    <h2>{gap/10:.1f} s without observations</h2>{bars}
    <div class="rule"></div><div class="tag">Fitted motion &nbsp; · &nbsp; gain {result["gain"]:.3f}</div>
    <h2>{failed} of {result["windows"]} windows contain a mistake</h2>
    <p>With a neighbour under 2 m away at the start, {close["wrong"]} of {close["total"]} assignments are wrong ({100*close["wrong"]/close["total"]:.1f}%).</p>
    </article><aside><div class="tag">Error replay &nbsp; / &nbsp; frames {case["frame"]} – {case["frame"]+gap}</div>
    <h2>One player from the worst window</h2>{chart}
    <p>Distance from forecast to assigned point <b style="color:#ff9576">{assigned_dist:.2f} m</b><br>
    Distance from forecast to true endpoint <b style="color:#80f2c8">{true_dist:.2f} m</b></p></aside></section>
    <footer><span>Data · SkillCorner Open Data &nbsp; / &nbsp; Match 2017461</span>
    <span>Simulated gaps &nbsp; · &nbsp; Detected positions only &nbsp; · &nbsp; Bar scale 0–20%</span></footer>
    </main></html>"""


if __name__ == "__main__":
    scores = json.loads((RESULTS / "scores.json").read_text(encoding="utf-8"))
    for entry in scores:
        (RESULTS / f'gap{entry["gap"]}.html').write_text(render(entry, scores), encoding="utf-8")
