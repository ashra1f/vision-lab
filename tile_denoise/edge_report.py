"""Render the session measurements next to a fixed difficult crop."""
import json
from pathlib import Path

OUT = Path("results")


def render(data):
    summary = data["summary"]
    rows = ""
    for key, label in [("FP32", "FP32"), ("Clean", "INT8 / clean"), ("Noisy", "INT8 / noisy")]:
        s = summary[key]
        peak = max(row["max_255"] for row in data["scenes"] if row["model"] == key)
        rows += (f'<tr><th>{label}</th><td>{s["bytes"]:,}</td><td>{s["p50_ms"]:.2f} ms</td>'
                 f'<td>{s["p95_ms"]:.2f} ms</td><td>{s["mean_db"]:.3f} dB</td><td>{peak:.2f}</td></tr>')
    images = "".join(f'<figure><img src="edge_{k}.png" alt="{title}"><figcaption>{title}</figcaption></figure>'
                     for k, title in [("input", "Noisy input"), ("FP32", "FP32 output"),
                                      ("Clean", "Error · clean calibration"),
                                      ("Noisy", "Error · noisy calibration")])
    return f"""<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>INT8 calibration | Vision Lab</title><style>
    *{{box-sizing:border-box}}body{{background:#0d1625;color:#f5f7fb;font:17px Arial,sans-serif;margin:0}}
    main{{max-width:1160px;margin:26px auto;padding:0 20px}}
    header,footer{{display:flex;justify-content:space-between;font:14px Consolas,monospace;color:#c3d2e7}}
    b{{color:#7ee9cc}}h1{{font-size:38px;letter-spacing:-1px;margin:18px 0 15px}}
    table{{width:100%;border-collapse:collapse;font-variant-numeric:tabular-nums}}
    td,th{{text-align:right;padding:10px 16px;border-bottom:1px solid #33425a}}
    th:first-child{{text-align:left}}tr:first-child{{background:#1b2b42;font-size:15px;color:#c3d2e7}}
    tr:nth-child(2){{color:#7ee9cc}}section{{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}}
    img{{width:100%;display:block}}figure{{margin:0;overflow:hidden}}figcaption{{margin-top:9px;font-weight:bold}}
    figure:nth-child(n+3) img{{transform:scale(3);image-rendering:pixelated;clip-path:inset(33.333%)}}
    p{{margin:20px 0 12px;color:#d4deef}}footer{{border-top:1px solid #33425a;margin-top:20px;padding-top:14px}}
    @media(max-width:850px){{section{{grid-template-columns:1fr 1fr}}div{{overflow:auto}}}}
    </style><main><header><b>VISION LAB &nbsp; / &nbsp; DENOISING</b>
    <span>ONNX Runtime {data["ort"]} · CPU · 1 thread</span></header>
    <h1>Does a smaller model run faster?</h1>
    <div><table><tr><th>Model / calibration</th><th>File bytes</th><th>Median</th><th>P95</th>
    <th>Mean PSNR</th><th>Peak error / 255</th></tr>{rows}</table></div>
    <p><b>Hubble Deep Field</b> &nbsp; Error maps zoom 3× into the center. The ring marks the largest clean-calibration error.</p>
    <section>{images}</section>
    <footer><span>{data["runs"]} calls per model · {data["side"]} × {data["side"]} px</span>
    <span>4 test scenes · Absolute error vs FP32, amplified 10×</span></footer></main></html>"""


if __name__ == "__main__":
    data = json.loads((OUT / "edge.json").read_text(encoding="utf-8"))
    (OUT / "edge.html").write_text(render(data), encoding="utf-8")
