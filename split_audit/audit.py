"""Flag visually similar images across two dataset splits."""
import argparse
import json
from pathlib import Path

from PIL import Image, ImageOps


def fingerprint(path):
    with Image.open(path) as source:
        gray = ImageOps.exif_transpose(source).convert("L")
        grid = gray.resize((9, 8), Image.Resampling.LANCZOS)
    bits = 0
    for y in range(8):
        for x in range(8):
            bits = (bits << 1) | (grid.getpixel((x, y)) > grid.getpixel((x + 1, y)))
    return bits


def scan(root):
    if not root.is_dir():
        raise ValueError(f"Missing directory: {root}")
    paths = sorted(p for p in root.rglob("*") if p.is_file()
                   and p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"})
    if not paths:
        raise ValueError(f"No supported images in {root}")
    return [(p.relative_to(root).as_posix(), fingerprint(p)) for p in paths]


def matches(train, val, threshold=5):
    if not 0 <= threshold <= 64:
        raise ValueError("Threshold must be between 0 and 64")
    reference = scan(train)
    for name, code in scan(val):
        for candidate, other in reference:
            distance = (code ^ other).bit_count()
            if distance <= threshold:
                yield {"train": candidate, "val": name, "distance": distance}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train", type=Path)
    parser.add_argument("val", type=Path)
    parser.add_argument("--threshold", type=int, default=5)
    args = parser.parse_args()
    try:
        for pair in matches(args.train, args.val, args.threshold):
            print(json.dumps(pair))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
