"""Stress stereo matching under a right-camera brightness mismatch."""
import json
from pathlib import Path

import cv2
import numpy as np
from skimage.data import stereo_motorcycle

from stereo import matcher, predict


def exposures(right):
    """Fixed transformations in grayscale code space. No new noise or motion."""
    ramp = np.linspace(0.35, 1, right.shape[1])
    for name, gain in [("Original", 1), ("Dim", 0.55), ("Clipped", 1.65), ("Gradient", ramp)]:
        yield name, np.clip(np.rint(right * np.asarray(gain, dtype=float)), 0, 255).astype("uint8")


def cross_check(forward, reverse, tolerance=1.0):
    """Both maps encode a positive disparity magnitude in their own image."""
    if forward.ndim != 2 or forward.shape != reverse.shape or tolerance < 0:
        raise ValueError("Check disparity shapes and tolerance")
    y, x = np.where(np.isfinite(forward) & (forward >= 0))
    projected = x - forward[y, x]
    inside = (projected >= 0) & (projected <= forward.shape[1] - 1)
    y, x = y[inside], x[inside]
    back = reverse[y, np.rint(projected[inside]).astype(int)]
    keep = (back >= 0) & (abs(back - forward[y, x]) <= tolerance)
    out = np.full_like(forward, np.nan, dtype=np.float32)
    out[y[keep], x[keep]] = forward[y[keep], x[keep]]
    return out


def variants(left, right):
    model = matcher("sgbm")
    yield "Raw", predict(model, left, right)
    a, b = [cv2.equalizeHist(frame) for frame in (left, right)]
    forward = predict(model, a, b)
    yield "Equalized", forward
    # Mirror both views so SGBM can still search in the positive direction.
    reverse = predict(model, cv2.flip(b, 1), cv2.flip(a, 1))[:, ::-1]
    yield "Equalized + check", cross_check(forward, reverse)


UNKNOWN, MISSING, WRONG, CORRECT = range(4)


def evaluate(pred, truth):
    if pred.shape != truth.shape or not np.isfinite(truth).any():
        raise ValueError("Need aligned ground truth with at least one valid pixel")
    labels = np.full(truth.shape, UNKNOWN, dtype=np.uint8)
    known = np.isfinite(truth)
    valid = known & np.isfinite(pred)
    labels[known] = MISSING
    labels[valid] = WRONG
    error = np.abs(np.subtract(pred, truth, dtype=np.float64, where=valid,
                               out=np.full(pred.shape, np.inf)))
    labels[error <= 2] = CORRECT
    _, holes, wrong, good = np.bincount(labels.ravel(), minlength=4).tolist()
    n = holes + wrong + good
    return labels, dict(correct=good, wrong=wrong, missing=holes,
                        coverage=(wrong + good) / n, usable=good / n,
                        risk=wrong / (wrong + good) if wrong + good else None)


def run():
    from exposure_report import render

    cv2.setNumThreads(1)
    a, b, truth = stereo_motorcycle()
    left, right = [cv2.cvtColor(x, cv2.COLOR_RGB2GRAY) for x in (a, b)]
    frames, results = {}, {}
    for case, image in exposures(right):
        maps, rows = {}, {}
        for method, pred in variants(left, image):
            maps[method], rows[method] = evaluate(pred, truth)
            print(f"{case:10} {method:18} {rows[method]}")
        frames[case] = image, maps
        results[case] = rows
    out = Path("results")
    out.mkdir(exist_ok=True)
    (out / "exposure.json").write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
    (out / "exposure.html").write_text(render(results, frames), encoding="utf-8")


if __name__ == "__main__":
    run()
