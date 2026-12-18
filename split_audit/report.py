"""Build two self-contained HTML views of the demo in a chosen directory."""
import base64
import io
import sys
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

from audit import matches
from demo import benchmark

STYLE = """<!doctype html><meta charset="utf-8"><title>Split Audit</title>
<style>
body{background:#101b28;color:#f1f6fc;font:22px 'Segoe UI',sans-serif;margin:44px 60px}
header{color:#5ce1c4;font:bold 17px Consolas;letter-spacing:3px}
h1{font-size:44px;margin:12px 0 6px}p{color:#b4c6db;margin:0 0 32px}
main{display:flex;gap:26px}article,pre{background:#1b2b3e;padding:24px;border-radius:16px}
article{flex:1}img{display:block;width:220px;margin:0 auto 18px;border-radius:6px}
b{color:#5ce1c4}small{display:block;color:#b4c6db;margin-top:6px}
pre{font:24px/1.65 Consolas;padding:28px 40px}footer{margin-top:24px;color:#b4c6db}
</style><header>VISION LAB &nbsp; / &nbsp; SPLIT AUDIT</header>"""


def render(root, output):
    log = io.StringIO()
    with redirect_stdout(log):
        benchmark(root)
    pairs = list(matches(root / "train", root / "val", 64))
    copies = [p for p in pairs if Path(p["train"]).stem == Path(p["val"]).stem]
    hit = max(copies, key=lambda p: p["distance"])
    other = min((p for p in pairs if p["val"] == hit["val"] and p != hit),
                key=lambda p: p["distance"])

    def card(path, label, caption):
        data = base64.b64encode((root / path).read_bytes()).decode()
        mime = "png" if path.endswith(".png") else "jpeg"
        return (f'<article><img src="data:image/{mime};base64,{data}" alt="{path}">'
                f'{label}<small>{path} &nbsp; {caption}</small></article>')

    gallery = (
        "<h1>Is this frame already in training?</h1>"
        "<p>One validation image, its original and the nearest unrelated scene.</p><main>"
        + card("val/" + hit["val"], "Validation query", "80 × 80")
        + card("train/" + hit["train"], "<b>Match</b>", f'{hit["distance"]} bits')
        + card("train/" + other["train"], "Rejected", f'{other["distance"]} bits')
        + "</main><footer>Decision rule &nbsp; · &nbsp; Flag distances of 5 bits or less for review.</footer>"
    )
    results = (
        "<h1>How much tolerance helps?</h1>"
        "<p>40 originals × 20 resized JPEGs &nbsp; / &nbsp; 800 comparisons on synthetic scenes</p>"
        f"<pre><b>$ python demo.py</b>\n\n{log.getvalue().rstrip()}</pre>"
        "<footer>First column &nbsp; · &nbsp; Maximum number of differing bits in a 64-bit fingerprint.</footer>"
    )
    output.mkdir(parents=True, exist_ok=True)
    for name, body in (("review", gallery), ("benchmark", results)):
        (output / f"{name}.html").write_text(STYLE + body, encoding="utf-8")


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        render(Path(folder), Path(sys.argv[1]))
