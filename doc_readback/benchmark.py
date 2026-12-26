"""Paired OCR benchmark with generated labels and a separate real scan check."""
import csv
import json
from pathlib import Path

import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from skimage import data

from readback import consensus, order_id, prepare, recognize, rotate

OUT = Path("results")
MODES = ("raw", "otsu", "flattened", "corrected")
CASES = ("clean", "shadow", "skew", "combined", "lowres")


def edits(a, b):
    a, b = (" ".join(t.split()) for t in (a, b))
    row = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        previous, row = row, [i]
        for j, y in enumerate(b, 1):
            row.append(min(row[-1] + 1, previous[j] + 1, previous[j-1] + (x != y)))
    return row[-1]


def label(index):
    rng = np.random.default_rng(20261222 + index)
    number = "".join(map(str, rng.integers(0, 10, 10)))
    lines = [f"Order {number}", f"Batch {rng.integers(10000, 99999)}",
             f"Units {rng.integers(10, 200)}", f"Dock {rng.integers(10, 90)}"]
    page = Image.new("L", (540, 300), 246)
    draw = ImageDraw.Draw(page)
    font = ImageFont.load_default(size=29 + index % 4)
    for i, line in enumerate(lines):
        draw.text((64, 43 + 54*i), line, font=font, fill=28)
    return np.asarray(page), "\n".join(lines), number


def cases():
    # Keep development IDs 0..11 separate from the 24 evaluation IDs.
    for index in range(100, 124):
        page, truth, number = label(index)
        angle = (-1 if index % 2 else 1) * (3 + index % 6)
        y, x = np.indices(page.shape)
        shadow = .28 + .72 / (1 + np.exp(-(x + .25*y - 190 - 12*(index % 12)) / 18))
        noise = np.random.default_rng(index).normal(0, 4, page.shape)
        for case in CASES:
            skew = angle if case in ("skew", "combined", "lowres") else 0
            image = rotate(page, skew, 246) if skew else page
            if case in ("shadow", "combined", "lowres"):
                image = np.clip(image * shadow + noise, 0, 255).astype(np.uint8)
            if case == "lowres":
                # Downsample the combined case before rescaling to the original canvas.
                small = cv.resize(image, (162, 90), interpolation=cv.INTER_AREA)
                image = cv.resize(small, (540, 300), interpolation=cv.INTER_CUBIC)
            yield index, case, image, truth, number, skew
    # Manually transcribed first two complete lines of the scikit-image page sample.
    scan = cv.resize(data.page()[42:84], None, fx=3, fy=3, interpolation=cv.INTER_CUBIC)
    truth = "Let us first determine markers of the coins and the background. These markers are pixels that we can label"
    yield -1, "scan", scan, truth, None, 0


def run():
    OUT.mkdir(exist_ok=True)
    records, batch = [], []
    for index, case, image, truth, number, skew in cases():
        for mode in MODES:
            prepared, applied = prepare(image, mode)
            batch.append(prepared)
            records.append(dict(index=index, case=case, mode=mode, skew=skew, applied=applied,
                                truth=truth, expected=number))
            if case in ("combined", "lowres"):
                cv.imwrite(str(OUT / f"{case}-{index}-{mode}.png"), prepared)
    for row, text in zip(records, recognize(batch), strict=True):
        found = order_id(text)
        row.update(text=text, found=found, edits=edits(row["truth"], text),
                   chars=len(" ".join(row["truth"].split())))
        if row["expected"] is not None:
            row["status"] = "missing" if found is None else "exact" if found == row["expected"] else "wrong"
        else:
            row["status"] = "scan"
    rows = [r for r in records if r["case"] != "scan"]
    scan = {r["mode"]: dict(edits=r["edits"], chars=r["chars"])
            for r in records if r["case"] == "scan"}
    metrics = {}
    for mode in MODES:
        items = [r for r in rows if r["mode"] == mode]
        metrics[mode] = {**counts(items), "cer": sum(r["edits"] for r in items) /
                         sum(r["chars"] for r in items)}
    pair = []
    look = {(r["index"], r["case"], r["mode"]): r for r in rows}
    for r in rows:
        if r["mode"] == "corrected":
            first = look[r["index"], r["case"], "flattened"]
            found = consensus(first["text"], r["text"])
            status = "missing" if found is None else "exact" if found == r["expected"] else "wrong"
            pair.append(dict(index=r["index"], case=r["case"], expected=r["expected"],
                             mode="consensus", found=found, status=status))
    metrics["consensus"] = counts(pair)
    with (OUT / "trials.csv").open("w", newline="", encoding="utf-8") as stream:
        fields = ["index", "case", "mode", "skew", "applied", "expected", "found",
                  "status", "edits", "chars"]
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows + pair)
    report = dict(synthetic=metrics, scanned_excerpt=scan)
    (OUT / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


def counts(rows):
    return dict(exact=sum(r["status"] == "exact" for r in rows),
                wrong=sum(r["status"] == "wrong" for r in rows),
                review=sum(r["status"] == "missing" for r in rows),
                exact_by_case={c: sum(r["status"] == "exact" and r["case"] == c for r in rows)
                               for c in CASES})


if __name__ == "__main__":
    run()
