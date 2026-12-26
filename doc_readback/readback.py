"""Read a cropped block of dark, horizontal text using local Tesseract."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

import cv2 as cv
import numpy as np


def rotate(image, angle, border=255):
    h, w = image.shape
    matrix = cv.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), angle, 1)
    return cv.warpAffine(image, matrix, (w, h), borderValue=border)


def flatten(gray):
    # Estimate paper brightness by closing small dark strokes.
    background = cv.morphologyEx(gray, cv.MORPH_CLOSE, np.ones((21, 21), np.uint8))
    return cv.divide(gray, np.maximum(background, 1), scale=255)


def correction(gray):
    """Return the rotation maximizing horizontal ink concentration."""
    ratio = min(1., 560 / gray.shape[1])
    small = cv.resize(gray, (min(560, gray.shape[1]), max(1, round(gray.shape[0] * ratio))),
                      interpolation=cv.INTER_AREA)
    mask = cv.threshold(small, 0, 255, cv.THRESH_BINARY_INV | cv.THRESH_OTSU)[1]
    if np.count_nonzero(mask) < 40:
        return 0.

    def score(angle):
        ink = rotate(mask, angle, 0).sum(axis=1, dtype=np.float64)
        return float(np.var(ink))

    coarse = max(range(-8, 9), key=score)
    fine = np.arange(max(-8, coarse - 1), min(8, coarse + 1) + .1, .2)
    return round(float(max(fine, key=score)), 1)


def prepare(gray, mode="corrected"):
    if gray.ndim != 2 or gray.dtype != np.uint8 or min(gray.shape) < 32:
        raise ValueError("Expected uint8 grayscale text block at least 32 x 32")
    if mode == "raw":
        return gray, 0.
    if mode == "otsu":
        return cv.threshold(gray, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)[1], 0.
    if mode not in ("flattened", "corrected"):
        raise ValueError(mode)
    clean = flatten(gray)
    angle = correction(clean) if mode == "corrected" else 0.
    return rotate(clean, angle) if angle else clean, angle


def recognize(images):
    """One local OCR process per batch. A blank page must keep its position."""
    if not images:
        return []
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        names = []
        for i, image in enumerate(images):
            name = f"block-{i}.png"
            if not cv.imwrite(str(folder / name), image):
                raise OSError("Could not encode OCR input")
            names.append(name)
        (folder / "pages.txt").write_text("\n".join(names) + "\n", encoding="ascii")
        proc = subprocess.run(
            ["tesseract", "pages.txt", "stdout", "-l", "eng", "--psm", "6", "--dpi", "300"],
            cwd=folder, env={**os.environ, "OMP_THREAD_LIMIT": "1"},
            capture_output=True, check=True, timeout=max(30, 10 * len(names)))
        pages = proc.stdout.decode("utf-8").split("\f")
        if len(pages) == len(names) + 1 and not pages[-1].strip():
            pages.pop()
        if len(pages) != len(names):
            raise RuntimeError(f"Expected {len(names)} pages, received {len(pages)}")
        return ["\n".join(page.strip().splitlines()) for page in pages]


def order_id(text):
    # Split explicitly: a multiline "$" leaves the carriage return in Windows output.
    lines = [line.strip() for line in text.splitlines()]
    matches = [m[1] for line in lines if (m := re.fullmatch(r"order[ \t]+([0-9]{10})", line, re.I))]
    return matches[0] if len(matches) == 1 else None


def consensus(first, second):
    """Return a candidate only if both readings have the same valid order line."""
    a, b = order_id(first), order_id(second)
    return a if a is not None and a == b else None


def inspect_order(gray, require_agreement=False):
    corrected, angle = prepare(gray)
    if require_agreement:
        first, _ = prepare(gray, "flattened")
        a, b = recognize([first, corrected])
        accepted = consensus(a, b)
    else:
        accepted = order_id(recognize([corrected])[0])
    return dict(rotation_deg=angle, order_id=accepted, review=accepted is None)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--consensus", action="store_true", help="Require agreement before and after deskew")
    args = parser.parse_args()
    gray = cv.imread(str(args.image), cv.IMREAD_GRAYSCALE)
    if gray is None:
        parser.error("Provide a readable image")
    print(json.dumps(inspect_order(gray, args.consensus), indent=2))
