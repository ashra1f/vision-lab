import csv
from pathlib import Path

OUT = Path("results")
STYLE = """<!doctype html><meta charset="utf-8"><title>Registration audit</title>
<style>
body{background:#101a25;color:#eff5fa;font:20px 'Segoe UI',sans-serif;margin:42px 52px}
header{font:bold 17px Consolas;color:#5edbc5;letter-spacing:3px}
h1{font-size:38px;letter-spacing:-1px;margin:12px 0}
p{color:#c3d6e5;margin:0 0 25px}main{display:flex;gap:26px}
article{width:505px}img{width:100%;display:block;border-radius:8px;margin-bottom:12px}
b{color:#5edbc5}em{color:#ff887a;font-style:normal}small{color:#c3d6e5;font-size:18px}
table{width:100%;border-spacing:3px}td,th{background:#203349;padding:11px 15px;text-align:right}
td:first-child,th:first-child{text-align:left}th{color:#c3d6e5}
td:nth-child(2){color:#5edbc5}td:nth-child(3){color:#ff998b}
footer{margin-top:20px;color:#c3d6e5;font-size:18px}
</style><header>VISION LAB &nbsp; / &nbsp; PLANAR REGISTRATION &nbsp; / &nbsp; OPENCV</header>"""


def read(name):
    with (OUT / name).open() as stream:
        return list(csv.DictReader(stream))


def render():
    cases = read("cases.csv")
    gallery = STYLE + """<h1>Can the center predict the corners?</h1>
    <p>Same warp, same photo. Only the visible area changes.
    &nbsp; <b>Green · known outline</b> &nbsp; <em>Coral · ORB estimate</em></p><main>"""
    for name in ("mild", "window"):
        row = next(r for r in cases if r["scene"] == "coffee" and r["method"] == "ORB"
                   and r["case"] == name)
        status = "<b>Accepted</b>" if row["decision"] == "accept" else "<em>Rejected</em>"
        error = "No fit" if not row["p95_px"] else f'{float(row["p95_px"]):.1f} px'
        gallery += f"""<article><img src="{name}_overlay.png" alt="{name}">{status}
        &nbsp; · &nbsp; {row['inliers']} inliers &nbsp; · &nbsp; {float(row['coverage']):.1%} support
        <br><small>95th percentile grid error &nbsp; {error}</small></article>"""
    gallery += "</main><footer>Reference photograph by Rachel Michetti (CC0) · Simulated occlusion · 9 × 9 evaluation grid</footer>"
    (OUT / "gallery.html").write_text(gallery, encoding="utf-8")
    page = STYLE + """<h1>What does rejecting a match cost?</h1>
    <p>20 known warps and 20 unrelated pairs per method. Good fits stay within 5 px at the 95th percentile.</p>
    <table><tr><th>Acceptance rule</th><th>Good fits</th><th>Bad fits</th><th>Rejected warps</th>
    <th>False matches</th></tr>"""
    for row in read("summary.csv"):
        page += f'<tr><td>{row["method"]} · {row["policy"]}</td>'
        page += "".join(f"<td>{row[k]}</td>" for k in ("good", "bad", "rejected", "false_matches"))
        page += "</tr>"
    page += """</table><footer>Raw accepts every returned matrix. Count requires 12 inliers.
    Guarded also checks coverage and projection.<br>False matches are counted separately on the 20 unrelated pairs.</footer>"""
    (OUT / "scores.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    render()
