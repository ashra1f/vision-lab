"""Build two local HTML views from benchmark outputs."""
import csv
import json
from pathlib import Path

OUT = Path("results")
STYLE = """<!doctype html><meta charset="utf-8"><title>Order OCR</title><style>
body{background:#101a25;color:#eff5fa;font:21px 'Segoe UI',sans-serif;margin:44px 52px}
header{font:bold 17px Consolas;color:#5edbc5;letter-spacing:3px}
h1{font-size:38px;letter-spacing:-1px;margin:16px 0 10px}
p{color:#c3d6e5;margin:0 0 32px}main{display:grid;grid-template-columns:repeat(3,1fr);gap:18px}
article{background:#1b2c3e;border-radius:10px;overflow:hidden}
img{width:100%;display:block}
section{padding:18px 22px 22px}strong{font: bold 26px Consolas;display:block;margin-top:8px}
b,.exact{color:#5edbc5}.wrong{color:#ff998b}.missing{color:#ffcf74}
table{width:100%;border-spacing:3px}td,th{background:#203349;padding:14px 18px;text-align:right}
td:first-child,th:first-child{text-align:left}th{color:#c3d6e5}
footer{margin-top:30px;color:#c3d6e5;font-size:19px;line-height:1.55}
</style><header>VISION LAB &nbsp; / &nbsp; DOCUMENT OCR &nbsp; / &nbsp; TESSERACT</header>"""
NAMES = dict(raw="Original", otsu="Otsu", flattened="Even lighting",
             corrected="Even lighting + deskew", consensus="Require agreement")


def example():
    with (OUT / "trials.csv").open(newline="", encoding="utf-8") as file:
        rows = {r["mode"]: r for r in csv.DictReader(file)
                if r["index"] == "100" and r["case"] == "combined"}
    page = STYLE + "<h1>Can the reader recover all ten digits?</h1>"
    page += f"""<p>Generated label 100 &nbsp; / &nbsp; Shadow and {rows['raw']['skew']}° tilt
    &nbsp; / &nbsp; Expected <b>{rows['raw']['expected']}</b></p><main>"""
    for mode in ("raw", "flattened", "corrected"):
        row = rows[mode]
        page += f"""<article><img src="combined-100-{mode}.png" alt="{NAMES[mode]}">
        <section>{NAMES[mode]}<strong class="{row['status']}">{row['found'] or 'Review'}</strong>
        </section></article>"""
    page += """</main><footer>Green = exact ID &nbsp; · &nbsp; Coral = ten digits, wrong order &nbsp; · &nbsp; Gold = no unique match
    <br>The agreement rule sends the label to review whenever the last two readings differ.</footer>"""
    (OUT / "example.html").write_text(page, encoding="utf-8")


def summary():
    report = json.loads((OUT / "metrics.json").read_text())
    content = STYLE + """<h1>How often does a valid order ID point to the wrong order?</h1>
    <p>24 synthetic labels × 5 conditions &nbsp; / &nbsp; Same 120 images for every method</p>
    <table><tr><th>Method</th><th>Exact</th><th>Wrong ID</th><th>Review</th><th>Text error rate</th></tr>"""
    for key, row in report["synthetic"].items():
        cer = f"{row['cer']:.2%}" if "cer" in row else "—"
        content += f"""<tr><td>{NAMES[key]}</td><td class="exact">{row['exact']}</td>
        <td class="wrong">{row['wrong']}</td><td class="missing">{row['review']}</td><td>{cer}</td></tr>"""
    scan = report["scanned_excerpt"]
    content += f"""</table><footer>Text error rate counts character edits across all four lines.
    Agreement produces a decision on the ID only.<br><b>Separate scan check</b> &nbsp;
    {scan['raw']['chars']} characters · {scan['raw']['edits']} edits before preprocessing ·
    {scan['corrected']['edits']} after correction</footer>"""
    (OUT / "scores.html").write_text(content, encoding="utf-8")


if __name__ == "__main__":
    example()
    summary()
