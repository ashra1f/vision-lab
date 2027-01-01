"""Check planar measurements on corners withheld from the homography."""
from hashlib import sha256
import json
from pathlib import Path

import cv2 as cv
import numpy as np


GRID = np.mgrid[:9, :6].T.reshape(-1, 2).astype(np.float32)
XYZ = np.column_stack((GRID, np.zeros(len(GRID), np.float32)))
# Row-major corner indices, in clockwise order.
LAYOUTS = {"Center": [21, 23, 32, 30], "Wide": [0, 8, 53, 45]}
CHECKS = np.setdiff1d(np.arange(len(GRID)), np.ravel(list(LAYOUTS.values())))


def detect(gray):
    ok, points = cv.findChessboardCorners(gray, (9, 6))
    if not ok:
        raise ValueError("Incomplete checkerboard")
    stop = (cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 40, 0.001)
    return cv.cornerSubPix(gray, points, (5, 5), (-1, -1), stop).reshape(-1, 2)


def load_views():
    views = {}
    for line in Path("SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        path = Path("data") / name
        if sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Unexpected data in {name}")
        gray = cv.imread(str(path), cv.IMREAD_GRAYSCALE)
        if gray is None or gray.shape != (480, 640):
            raise ValueError(name)
        views[name] = gray, detect(gray)
    return views


def fit_camera(views, held):
    training = [corners for name, (_, corners) in views.items() if name != held]
    if held not in views or len(training) < 3:
        raise ValueError("Need a held-out frame and at least three other views")
    rms, camera, distortion, *_ = cv.calibrateCamera(
        [XYZ] * len(training), training, (640, 480), None, None)
    return rms, camera, distortion


def residuals(points, anchors):
    """Report Euclidean error in units of one square, on the same 46 checks."""
    if points.shape != GRID.shape or not np.isfinite(points).all():
        raise ValueError("Need 54 finite image coordinates")
    transform, _ = cv.findHomography(points[anchors], GRID[anchors], method=0)
    if transform is None or np.linalg.matrix_rank(transform) != 3:
        raise ValueError("Degenerate reference points")
    projected = np.column_stack((points[CHECKS], np.ones(len(CHECKS)))) @ transform.T
    if np.any(np.abs(projected[:, 2]) < 1e-10):
        raise ValueError("A check projects to infinity")
    estimates = projected[:, :2] / projected[:, 2:]
    return np.linalg.norm(estimates - GRID[CHECKS], axis=1)


def evaluate(views):
    records = {}
    for name, (_, points) in views.items():
        rms, camera, distortion = fit_camera(views, name)
        corrected = cv.undistortPoints(points, camera, distortion, P=camera).reshape(-1, 2)
        errors = {f"{layout} / {method}": residuals(coords, ids)
                  for layout, ids in LAYOUTS.items()
                  for method, coords in [("raw", points), ("corrected", corrected)]}
        records[name] = dict(train_rms_px=rms, errors=errors)
    return records


def summarize(records):
    summary = {}
    for method in next(iter(records.values()))["errors"]:
        values = np.stack([r["errors"][method] for r in records.values()]) * 100
        summary[method] = dict(median=float(np.median(values)), p95=float(np.percentile(values, 95)),
                               over_five=int((values > 5).sum()),
                               view_p95=dict(zip(records, np.percentile(values, 95, axis=1).tolist())))
    return summary


if __name__ == "__main__":
    from report import render

    cv.ocl.setUseOpenCL(False)
    cv.setNumThreads(1)
    views = load_views()
    records = evaluate(views)
    scores = summarize(records)
    out = Path("results")
    out.mkdir(exist_ok=True)
    (out / "metrics.json").write_text(json.dumps(scores, indent=2, allow_nan=False) + "\n")
    html = render(views, records, scores, CHECKS, LAYOUTS)
    (out / "index.html").write_text(html, encoding="utf-8")
    for key, row in scores.items():
        print(f"{key:20} p95 {row['p95']:.2f}%   over 5%: {row['over_five']}")
