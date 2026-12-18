"""Stereo matching and evaluation. All distances are in pixels."""
import cv2
import numpy as np


def matcher(method):
    if method == "bm":
        return cv2.StereoBM_create(numDisparities=64, blockSize=15)
    if method != "sgbm":
        raise ValueError(method)
    return cv2.StereoSGBM_create(
        minDisparity=0, numDisparities=64, blockSize=5,
        P1=8 * 25, P2=32 * 25, uniquenessRatio=10,
        disp12MaxDiff=1, speckleWindowSize=50, speckleRange=2,
    )


def predict(model, left, right):
    if left.shape != right.shape or left.ndim != 2:
        raise ValueError("Expected equally sized grayscale frames")
    result = model.compute(left, right).astype(np.float32) / 16
    result[result < 0] = np.nan
    return result


def score(pred, truth):
    if pred.shape != truth.shape:
        raise ValueError("Shape mismatch")
    known = np.isfinite(truth)
    if not known.any():
        raise ValueError("No reference pixels")
    valid = known & np.isfinite(pred)
    errors = abs(pred[valid] - truth[valid])
    return dict(reference=int(known.sum()), coverage=float(valid.sum() / known.sum()),
                mae=float(errors.mean()) if errors.size else None,
                failure=float(1 - (errors <= 2).sum() / known.sum()))
