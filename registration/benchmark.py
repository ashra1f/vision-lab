"""Evaluate known planar transforms and cross-scene negative controls."""
import csv
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
from skimage import data

from align import corners, project, register

OUT = Path("results")
METHODS = ("ORB", "SIFT")


def queries(im):
    h, w = im.shape
    for name, points in [
        ("mild", [[.06, .04], [.95, .09], [.87, .92], [.10, .96]]),
        ("tilt", [[.32, .12], [.79, .29], [.99, .88], [.01, .98]]),
        ("blur", [[.08, .02], [.97, .15], [.89, .93], [.11, .83]]),
        ("window", [[.06, .04], [.95, .09], [.87, .92], [.10, .96]]),
    ]:
        dest = np.float32(points) * np.float32([w-1, h-1])
        truth = cv.getPerspectiveTransform(corners(im.shape), dest)
        view = cv.warpPerspective(im, truth, (w, h))
        if name == "blur":
            view = cv.GaussianBlur(view, (11, 11), 2.5)
        if name == "window":
            visible = np.zeros_like(view)
            region = np.s_[h//3:2*h//3, w//3:2*w//3]
            visible[region] = view[region]
            view = visible
        yield name, view, truth


def grid_error(shape, truth, matrix):
    h, w = shape
    grid = np.mgrid[0:w-1:9j, 0:h-1:9j].reshape(2, -1).T
    diff = project(grid, truth) - project(grid, matrix)
    return float(np.percentile(np.linalg.norm(diff, axis=1), 95))


def evaluate(name, ref, case, view, truth, method):
    start = perf_counter()
    result = register(ref, view, method)
    elapsed = (perf_counter() - start) * 1000
    error = None
    if truth is not None and result.matrix is not None:
        error = grid_error(ref.shape, truth, result.matrix)
    row = dict(scene=name, case=case, method=method, matches=result.matches,
               inliers=result.inliers, coverage=round(result.coverage, 4),
               estimated=result.matrix is not None, decision=result.reason,
               p95_px=None if error is None else round(error, 3),
               correct=error is not None and error <= 5, ms=round(elapsed, 2))
    return row, result


def summarize(rows, method, policy):
    subset = [r for r in rows if r["method"] == method]
    tests = {"raw": lambda r: r["estimated"], "count": lambda r: r["inliers"] >= 12,
             "guarded": lambda r: r["decision"] == "accept"}
    accepted = [r for r in subset if tests[policy](r)]
    positives = sum(not r["case"].startswith("other-") for r in subset)
    valid = [r for r in accepted if not r["case"].startswith("other-")]
    good = sum(r["correct"] for r in valid)
    return dict(method=method, policy=policy,
                good=good, bad=len(valid)-good, rejected=positives-len(valid),
                false_matches=len(accepted)-len(valid),
                median_ms=round(float(np.median([r["ms"] for r in subset])), 2))


def run():
    cv.setNumThreads(1)
    cv.setRNGSeed(42)
    OUT.mkdir(exist_ok=True)
    scenes = {f.__name__: f() for f in (data.camera, data.brick, data.grass, data.coffee, data.rocket)}
    scenes = {k: cv.cvtColor(v, cv.COLOR_RGB2GRAY) if v.ndim == 3 else v for k, v in scenes.items()}
    for method in METHODS:
        register(scenes["camera"], scenes["camera"], method)
    rows = []
    for name, ref in scenes.items():
        cases = list(queries(ref))
        cases.extend(("other-"+k, v, None) for k, v in scenes.items() if k != name)
        for case, view, truth in cases:
            for method in METHODS:
                row, result = evaluate(name, ref, case, view, truth, method)
                rows.append(row)
                if name == "coffee" and method == "ORB" and case in {"mild", "window"}:
                    cv.imwrite(str(OUT / "reference.png"), ref)
                    cv.imwrite(str(OUT / f"{case}.png"), view)
                    overlay = cv.cvtColor(view, cv.COLOR_GRAY2BGR)
                    for matrix, color in [(truth, (168, 229, 65)), (result.matrix, (82, 106, 255))]:
                        if matrix is not None:
                            poly = np.rint(project(corners(ref.shape), matrix)).astype(np.int32)
                            cv.polylines(overlay, [poly], True, color, 3, cv.LINE_AA)
                    cv.imwrite(str(OUT / f"{case}_overlay.png"), overlay)
    summary = [summarize(rows, m, g) for m in METHODS for g in ("raw", "count", "guarded")]
    for filename, records in [("cases", rows), ("summary", summary)]:
        with (OUT / (filename+".csv")).open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0], lineterminator="\n")
            writer.writeheader()
            writer.writerows(records)
    print(*summary, sep="\n")


if __name__ == "__main__":
    run()
