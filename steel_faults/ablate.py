"""Run one unseen paired feature ablation, preserving the original test split."""
import hashlib
from itertools import combinations
import io
import json
from pathlib import Path
import sys
from urllib.request import urlopen
import zipfile

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, train_test_split

URL = "https://archive.ics.uci.edu/static/public/198/steel+plates+faults.zip"
SHA = "cb8eb9859198b63f053e443513036b401746fa517ef58bd17c846c6741c93919"
OUT = Path("ablation")
PLAN = [(i,) for i in range(27)] + list(combinations(range(27), 2))


def score(x, y, folds):
    values = []
    for train, valid in folds:
        model = ExtraTreesClassifier(n_estimators=100, random_state=42, n_jobs=1, max_features=5)
        model.fit(x[train], y[train])
        values.append(f1_score(y[valid], model.predict(x[valid]), average="macro"))
    return np.array(values)


def measure(raw, drop):
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("Unexpected UCI archive")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names = z.read("Faults27x7_var").decode().splitlines()
        data = np.loadtxt(z.open("Faults.NNA"), dtype=np.float32)
    assert data.shape == (1941, 34)
    labels = data[:, 27:].argmax(1)
    ids, _ = train_test_split(np.arange(len(labels)), test_size=.2, stratify=labels, random_state=42)
    x, y = data[ids, :27], labels[ids]
    folds = list(StratifiedKFold(5, shuffle=True, random_state=42).split(x, y))
    full = score(x, y, folds)
    reduced = score(np.delete(x, drop, axis=1), y, folds)
    assert len(full) == len(reduced) == 5
    assert np.all((full > 0) & (full <= 1) & (reduced > 0) & (reduced <= 1))
    return dict(removed=[names[i] for i in drop], full=full.tolist(), reduced=reduced.tolist(),
                delta=float((reduced - full).mean()))


def render(rows):
    latest = rows[-1]
    title = " + ".join(latest["removed"])
    table = "".join(f"<tr><td>{i}</td><td>{a:.4f}</td><td>{b:.4f}</td><td>{b-a:+.4f}</td></tr>"
                    for i, (a, b) in enumerate(zip(latest["full"], latest["reduced"]), 1))
    html = """<!doctype html><meta charset="utf-8"><style>
    body{background:#101a25;color:#eff5fa;font:21px Arial;margin:42px 60px}
    header{font:bold 17px monospace;color:#5edbc5;letter-spacing:3px}
    h1{font-size:30px;margin:20px 0}table{width:100%;border-spacing:4px}
    td,th{background:#203349;padding:13px;text-align:right}
    th,p{color:#c3d6e5}td:last-child,b{color:#5edbc5}</style>
    <header>VISION LAB &nbsp; / &nbsp; STEEL FAULTS &nbsp; / &nbsp; FEATURE ABLATION</header>"""
    html += f"<h1>Removed &nbsp; {title}</h1><p>Mean change in macro F1 &nbsp; <b>{latest['delta']:+.4f}</b></p>"
    html += "<table><tr><th>Fold</th><th>All features</th><th>Reduced</th><th>Change</th></tr>"
    html += table + "</table><p>Extra Trees · 1,552 training rows · Identical validation folds · Test set reserved</p>"
    Path("results").mkdir(exist_ok=True)
    Path("results/ablation.html").write_text(html, encoding="utf-8")
    page = """# Which steel measurements matter?

![Latest paired comparison](../screenshots/ablation.png)

Each run removes one feature, then after all 27 singles, one of 351 pairs. Both Extra Trees models use 100 trees, five candidate features per split and seed 42. We reuse five stratified folds on the original 1,552 training rows. The 389 test rows stay outside this experiment.

A negative change means dropping the measurements hurt mean macro F1. Correlated inputs can mask each other. Small changes can reflect tree randomness. Treat this as exploratory evidence, especially when comparing many pairs.

[Fold scores](scores.json) · [Data attribution and original model](../README.md)

| Removed | Mean change in macro F1 |
| --- | ---: |
"""
    for r in sorted(rows, key=lambda x: x["delta"]):
        page += f"| {' + '.join(r['removed'])} | {r['delta']:+.4f} |\n"
    (OUT / "README.md").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    path = OUT / "scores.json"
    rows = json.loads(path.read_text()) if path.exists() else []
    if len(rows) >= len(PLAN):
        raise SystemExit("Study complete. Define a new experiment before continuing.")
    raw = Path(sys.argv[1]).read_bytes() if len(sys.argv) > 1 else urlopen(URL, timeout=45).read()
    rows.append(measure(raw, PLAN[len(rows)]))
    print(rows[-1])
    render(rows)
    path.write_text(json.dumps(rows, indent=2, allow_nan=False) + "\n")
