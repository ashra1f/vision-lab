"""Offline HTML viewer. Radio buttons switch between complete static reports."""
from base64 import b64encode

import cv2
import numpy as np


def picture(image, alt):
    png = b64encode(cv2.imencode(".png", image)[1]).decode("ascii")
    return f'<img src="data:image/png;base64,{png}" alt="{alt}">'


def percent(value):
    return "—" if value is None else f"{value:.2%}"


def render(results, frames):
    # BGR order follows the integer labels in evaluate.
    palette = np.array([[32, 23, 18], [82, 61, 43], [78, 105, 255], [184, 211, 76]], np.uint8)
    tabs, panels, rules = [], [], []
    for i, (name, rows) in enumerate(results.items()):
        image, maps = frames[name]
        checked = "checked" if name == "Dim" else ""
        tabs.append(f'<input type="radio" name="case" id="c{i}" {checked}><label for="c{i}">{name}</label>')
        rules.append(f"#c{i}:checked ~ #p{i} {{display:block}}")
        figures = ""
        table = ""
        for method, row in rows.items():
            figures += f'<figure>{picture(palette[maps[method]], method)}<figcaption>{method}</figcaption></figure>'
            table += (f'<tr><th>{method}</th><td>{percent(row["coverage"])}</td>'
                      f'<td>{percent(row["risk"])}</td><td>{row["wrong"]:,}</td>'
                      f'<td>{row["missing"]:,}</td><td>{percent(row["usable"])}</td></tr>')
        panels.append(f"""<section id="p{i}">
        <div class="grid"><figure>{picture(image, name)}<figcaption>Right camera</figcaption></figure>
        {figures}</div>
        <div class="legend"><span>Within 2 px</span><span>Error over 2 px</span>
        <span>Missing estimate</span><span>No reference</span></div>
        <table><thead><tr><th>SGBM pipeline</th><th>Coverage</th><th>Error / returned</th>
        <th>Wrong</th><th>Missing</th><th>Correct / all</th></tr></thead>
        <tbody>{table}</tbody></table></section>""")
    return """<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>Stereo Bench | Exposure</title><style>
    *{box-sizing:border-box}body{background:#0b141f;color:#ebf3f8;margin:0 auto;
    font:16px 'Segoe UI',sans-serif;max-width:1300px;padding:32px 4%;font-variant-numeric:tabular-nums}
    header{font:bold 14px Consolas,monospace;color:#4cd3b8;letter-spacing:2px}
    h1{font-size:clamp(25px,3vw,39px);letter-spacing:-1px;margin:12px 0 6px}
    p,footer{color:#afc4d6;line-height:1.55;margin:6px 0 18px}
    label{display:inline-block;border:1px solid #395269;padding:7px 18px;
    margin:3px 8px 3px 0;border-radius:20px;cursor:pointer}
    input{position:absolute;opacity:0}input:checked+label{background:#4cd3b8;color:#0b141f;border-color:#4cd3b8}
    input:focus-visible+label{outline:2px solid white}
    section{display:none;margin-top:22px;overflow:auto}
    .grid,.legend{display:grid;grid-template-columns:repeat(4,1fr);gap:14px}
    figure{margin:0}img{width:100%;display:block;border-radius:6px}
    figcaption{font-weight:600;margin:7px 0}.legend{margin:15px 0 20px;color:#cad9e8;font-size:15px}
    span:before{content:"";display:inline-block;width:11px;height:11px;
    background:#4cd3b8;margin-right:8px;border-radius:2px}
    span:nth-child(2):before{background:#ff694e}span:nth-child(3):before{background:#2b3d52}
    span:last-child:before{background:#121720;outline:1px solid #687c91}
    table{width:100%;border-collapse:collapse;white-space:nowrap}th,td{text-align:right;
    padding:11px 12px;border-bottom:1px solid #27394b}th:first-child{text-align:left}
    thead{background:#162535;color:#bccfe0;font-size:14px}td:last-child{color:#4cd3b8;font-weight:bold}
    footer{margin-top:16px;font-size:14px}
    @media(max-width:800px){.grid,.legend{grid-template-columns:repeat(2,1fr)}}
    """ + "".join(rules) + """</style><body>
    <header>VISION LAB &nbsp; / &nbsp; STEREO BENCH &nbsp; / &nbsp; MIDDLEBURY MOTORCYCLE</header>
    <h1>How much disparity survives a change in light?</h1>
    <p>Only the right view changes. Compare a 0.55× gain, clipping at 1.65× and a left-to-right brightness gradient.</p>
    """ + "".join(tabs + panels) + """
    <footer>Coverage counts every returned estimate. Correct / all counts matches within 2 px across all labeled pixels.
    <br>The extra check drops matches when the reverse view is missing or disagrees by more than 1 px.</footer></body></html>"""
