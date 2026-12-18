import base64
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from skimage.data import stereo_motorcycle

from stereo import matcher, predict, score


def panel(label, image):
    data = base64.b64encode(cv2.imencode(".png", image)[1]).decode()
    return f'<section><img src="data:image/png;base64,{data}">{label}</section>'


def run():
    cv2.setNumThreads(1)
    a, b, truth = stereo_motorcycle()
    left, right = [cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in (a, b)]
    out = Path("results")
    out.mkdir(exist_ok=True)
    records = {}
    report = """<!doctype html><meta charset="utf-8"><title>Stereo Bench</title>
    <style>body{background:#101a25;color:#eff5fa;font:19px Segoe UI;margin:32px 48px}
    header{font:bold 16px Consolas;color:#5edbc5;letter-spacing:3px}
    h1{font-size:38px;margin:12px 0 18px}main{display:flex;gap:24px}
    section{width:49%;color:#c1cfdf}img{width:100%;display:block;margin-bottom:8px}
    strong{color:#5edbc5}footer{margin-top:16px;color:#c1cfdf;font-size:16px}</style>
    <header>VISION LAB &nbsp; / &nbsp; MIDDLEBURY 2014 &nbsp; / &nbsp; MOTORCYCLE</header>"""
    for method in ("bm", "sgbm"):
        model = matcher(method)
        for _ in range(3):
            predict(model, left, right)
        times = []
        for _ in range(30):
            start = perf_counter()
            pred = predict(model, left, right)
            times.append(1000 * (perf_counter() - start))
        metrics = score(pred, truth)
        metrics.update(p50_ms=float(np.median(times)), p95_ms=float(np.percentile(times, 95)))
        records[method] = metrics
        colors = cv2.applyColorMap(np.nan_to_num(pred * 4).astype("uint8"), cv2.COLORMAP_TURBO)
        colors[~np.isfinite(pred)] = 0
        mask = np.full(colors.shape, (50, 37, 26), dtype="uint8")
        mask[abs(pred - truth) > 2] = (89, 99, 255)
        mask[np.isnan(pred)] = (80, 196, 255)
        mask[~np.isfinite(truth)] = 0
        html = report + f"<h1>{method.upper()} &nbsp; / &nbsp; {metrics['failure']:.1%} failed pixels</h1><main>"
        html += panel("Disparity · blue to red = low to high", colors)
        html += panel("Coral = error > 2 px · gold = no prediction", mask)
        html += f"""</main><p><strong>{metrics['coverage']:.1%}</strong> coverage &nbsp; / &nbsp;
        <strong>{metrics['mae']:.2f} px</strong> mean absolute error on predictions &nbsp; / &nbsp;
        <strong>{metrics['p95_ms']:.1f} ms</strong> p95</p>
        <footer>741 × 500 · CPU · 1 OpenCV thread · 30 runs · Black pixels in the error map have no reference.</footer>"""
        (out / f"{method}.html").write_text(html, encoding="utf-8")
    (out / "metrics.json").write_text(json.dumps(records, indent=2))
    print(records)


if __name__ == "__main__":
    run()
