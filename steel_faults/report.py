import json
from pathlib import Path

root = Path("results")
r = json.loads((root / "metrics.json").read_text())
style = """<!doctype html><meta charset="utf-8"><title>Steel faults</title>
<style>body{background:#101a25;color:#eff5fa;font:21px Segoe UI;margin:42px 60px}
header{font:bold 17px Consolas;color:#5edbc5;letter-spacing:3px}
h1{font-size:38px;margin:12px 0 18px}table{width:100%;border-spacing:4px}
td,th{background:#203349;padding:8px;text-align:center;font-size:19px}
th{color:#c3d6e5}b{color:#5edbc5}p{color:#c3d6e5}
</style><header>VISION LAB &nbsp; / &nbsp; STEEL PLATES &nbsp; / &nbsp; HOLDOUT</header>"""
labels = ["Pastry", "Z scratch", "K scratch", "Stains", "Dirtiness", "Bumps", "Other"]
html = style + "<h1>Which faults look alike?</h1><table><tr><th>True ↓ / Pred →</th>"
html += "".join(f"<th>{s}</th>" for s in labels) + "</tr>"
for i, row in enumerate(r["matrix"]):
    html += f"<tr><th>{labels[i]}</th>"
    for j, n in enumerate(row):
        color = "#146959" if i == j else "#98402d" if n >= 10 else "#203349"
        html += f'<td style="background:{color}">{n or "·"}</td>'
    html += "</tr>"
html += "</table><p>Green = correct &nbsp; / &nbsp; Orange = 10+ errors &nbsp; / &nbsp; Dot = zero</p>"
html += f"<b>Macro F1</b> &nbsp; Logistic regression {r['baseline_f1']:.3f} &nbsp; / &nbsp; PyTorch {r['mlp_f1']:.3f}"
(root / "errors.html").write_text(html, encoding="utf-8")
