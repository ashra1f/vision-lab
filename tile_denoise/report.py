"""Build two offline reports from the completed experiment."""
import base64
import csv
from pathlib import Path

import cv2 as cv
import numpy as np

OUT = Path("results")
STYLE = """<!doctype html><meta charset="utf-8"><title>Tiled inference</title>
<style>
body{background:#101a25;color:#eff5fa;font:20px 'Segoe UI',sans-serif;margin:38px 52px}
header{font:bold 17px Consolas;color:#5edbc5;letter-spacing:3px}
h1{font-size:38px;letter-spacing:-1px;margin:12px 0}
p{color:#c3d6e5;margin:0 0 22px}main{display:grid;grid-template-columns:repeat(3,1fr);gap:22px}
img{width:100%;display:block;border-radius:6px;margin-bottom:8px}
b{color:#5edbc5}small{color:#c3d6e5;font-size:17px}
table{width:100%;border-spacing:3px}td,th{background:#203349;padding:10px 18px;text-align:right}
td:first-child,th:first-child{text-align:left}th{color:#c3d6e5}
footer{margin-top:22px;color:#c3d6e5;font-size:18px}
</style><header>VISION LAB &nbsp; / &nbsp; PYTORCH &nbsp; / &nbsp; TILED INFERENCE</header>"""


def panel(arr, label, difference=False):
    if difference:
        pixels = np.clip(arr * 2550, 0, 255).astype(np.uint8)
        pixels = cv.applyColorMap(pixels, cv.COLORMAP_INFERNO)
    else:
        pixels = np.rint(arr * 255).astype(np.uint8)
    data = base64.b64encode(cv.imencode(".png", pixels)[1]).decode()
    return f'<article><img src="data:image/png;base64,{data}" alt="{label}">{label}</article>'


def render():
    with (OUT / "metrics.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    a = np.load(OUT / "example.npz")
    page = STYLE + """<h1>Where do the tiles meet?</h1>
    <p>Top row · Chelsea, held out from training &nbsp; / &nbsp; Bottom row · absolute differences from full inference, ×10</p>
    <main>"""
    for key, label in [("clean", "Original photograph"), ("noisy", "Simulated noise · σ = 25/255"),
                       ("full", "Full-frame prediction")]:
        page += panel(a[key], label)
    for h in (0, 2, 4):
        page += panel(a[f"error{h}"], f"Context · {h} px per side", True)
    page += """</main><footer>Dark pixels indicate agreement. Bright lines mark differences at 128 px tile boundaries.
    Photo by Stefan van der Walt (CC0).</footer>"""
    (OUT / "seams.html").write_text(page, encoding="utf-8")
    page = STYLE + """<h1>Four pixels of context, tested on four scenes</h1>
    <p>Image quality in PSNR (dB) · Higher is better. The last column compares the tiled model with Gaussian smoothing.</p>
    <table><tr><th>Scene</th><th>Noisy</th><th>Gaussian</th><th>Tiled CNN</th><th>Gain</th></tr>"""
    for row in rows:
        if row["halo"] != "4":
            continue
        gain = float(row["tiled_db"]) - float(row["gaussian_db"])
        shade = "#5edbc5" if gain >= 0 else "#ffa087"
        page += "<tr><td>" + row["scene"].replace("_", " ").title() + "</td>"
        page += "".join(f"<td>{float(row[k]):.2f}</td>" for k in ("noisy_db", "gaussian_db", "tiled_db"))
        page += f'<td style="color:{shade}">{gain:+.2f} dB</td></tr>'
    page += """</table><br><table><tr><th>Context per side</th><th>Extra pixels</th>
    <th>Mean seam error (0–255)</th><th>Worst difference (0–1)</th></tr>"""
    for h in (0, 2, 4, 8):
        group = [r for r in rows if int(r["halo"]) == h]
        overhead = np.mean([float(r["input_ratio"]) for r in group]) - 1
        seam = np.mean([float(r["seam_mae_255"]) for r in group])
        worst = max(float(r["max_abs"]) for r in group)
        page += f"<tr><td>{h} px</td><td>{overhead:.1%}</td><td>{seam:.4f}</td><td>{worst:.6f}</td></tr>"
    page += "</table><footer>Seam error compares tiled and full-frame output within four pixels of internal cuts. Each scene has equal weight.</footer>"
    (OUT / "quality.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    render()
