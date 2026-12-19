"""Replay a fixed inspection budget on the saved ONNX model."""
import json
from pathlib import Path
import sys
from urllib.request import urlopen

import numpy as np
import onnxruntime as ort
from sklearn.model_selection import train_test_split

from train import URL, dataset


def uncertainty(logits):
    if logits.ndim != 2 or logits.shape[1] < 2 or not np.isfinite(logits).all():
        raise ValueError("Expected finite class scores")
    weights = np.exp(logits - logits.max(axis=1, keepdims=True))
    probs = weights / weights.sum(axis=1, keepdims=True)
    top = np.sort(probs, axis=1)[:, -2:]
    return {"confidence": 1 - top[:, 1], "margin": 1 - (top[:, 1] - top[:, 0])}


def evaluate(logits, labels, budget):
    if not 0 <= budget < len(labels) or len(logits) != len(labels):
        raise ValueError("Invalid budget or row count")
    wrong = logits.argmax(axis=1) != labels
    result = {"review": budget, "random_expected": float(budget * wrong.mean())}
    for name, scores in uncertainty(logits).items():
        order = np.argsort(-scores, kind="stable")
        result[name] = dict(flagged=int(wrong[order[:budget]].sum()),
                            remaining_error=float(wrong[order[budget:]].mean()))
    return result


def replay(raw):
    x, y, _ = dataset(raw)
    _, test = train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=42)
    model = ort.InferenceSession("results/steel.onnx", providers=["CPUExecutionProvider"])
    logits = model.run(None, {"features": x[test]})[0]
    rows = [evaluate(logits, y[test], round(p * len(test) / 100)) for p in (0, 10, 20, 30)]
    return dict(total=len(test), errors=int((logits.argmax(1) != y[test]).sum()), rows=rows)


def render(data):
    html = """<!doctype html><meta charset="utf-8"><title>Inspection replay</title>
    <style>body{background:#101a25;color:#eff5fa;font:21px Segoe UI;margin:48px 60px}
    header{font:bold 17px Consolas;color:#5edbc5;letter-spacing:3px}
    h1{font-size:38px;margin:14px 0}table{width:100%;border-spacing:4px}
    td,th{background:#203349;padding:15px;text-align:right}
    th,p{color:#c3d6e5}td:nth-child(3){color:#5edbc5;font-weight:bold}
    footer{margin-top:24px;color:#c3d6e5;font-size:18px}</style>
    <header>VISION LAB &nbsp; / &nbsp; STEEL FAULTS &nbsp; / &nbsp; HUMAN REVIEW</header>
    <h1>How many errors reach the reviewer?</h1>"""
    html += f"<p>{data['total']} held-out cases · {data['errors']} model errors · Same review budget for each ranking</p>"
    html += "<table><tr><th>Cases reviewed</th><th>Random (avg)</th><th>Low confidence</th><th>Small margin</th><th>Auto error rate*</th></tr>"
    for r in data["rows"]:
        c = r["confidence"]
        html += (f"<tr><td>{r['review']}</td><td>{r['random_expected']:.1f}</td>"
                 f"<td>{c['flagged']}</td><td>{r['margin']['flagged']}</td>"
                 f"<td>{c['remaining_error']:.1%}</td></tr>")
    return html + """</table><footer>* Error rate among cases left to automation after low-confidence review routing.
    <br>Counts show incorrect predictions sent for review. Human corrections were not measured.</footer>"""


if __name__ == "__main__":
    data = replay(Path(sys.argv[1]).read_bytes() if len(sys.argv) > 1 else urlopen(URL, timeout=60).read())
    Path("results/review.json").write_text(json.dumps(data, indent=2))
    Path("results/review.html").write_text(render(data), encoding="utf-8")
    print(data)
