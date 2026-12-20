"""Estimate a reference-to-query homography with an option to abstain."""
import argparse
from dataclasses import dataclass
import json

import cv2 as cv
import numpy as np


@dataclass
class Fit:
    matrix: np.ndarray | None
    matches: int
    inliers: int
    coverage: float
    reason: str

    def export(self):
        return dict(matches=self.matches, inliers=self.inliers, coverage=self.coverage,
                    reason=self.reason,
                    homography=self.matrix.tolist() if self.reason == "accept" else None)


def corners(shape):
    h, w = shape[:2]
    return np.float32([[0, 0], [w-1, 0], [w-1, h-1], [0, h-1]])


def project(points, matrix):
    return cv.perspectiveTransform(np.float32(points).reshape(-1, 1, 2), matrix)[:, 0]


def fit(source, target, shape):
    n = len(source)
    if n < 4:
        return Fit(None, n, 0, 0., "few matches")
    matrix, mask = cv.findHomography(source, target, cv.RANSAC, 3.0)
    if matrix is None or not np.isfinite(matrix).all():
        return Fit(None, n, 0, 0., "degenerate")
    support = source[mask.ravel().astype(bool)]
    area = cv.contourArea(cv.convexHull(support)) if len(support) >= 3 else 0
    coverage = area / cv.contourArea(corners(shape))
    quad = corners(shape)
    denominator = quad @ matrix[2, :2] + matrix[2, 2]
    if len(support) < 12:
        reason = "few inliers"
    elif coverage < .15:
        reason = "local support"
    elif (denominator.min() <= 0 <= denominator.max()
          or not cv.isContourConvex(project(quad, matrix))):
        reason = "invalid projection"
    else:
        reason = "accept"
    return Fit(matrix, n, len(support), coverage, reason)


def register(reference, query, method="SIFT"):
    if method == "SIFT":
        detector, norm = cv.SIFT_create(nfeatures=1200), cv.NORM_L2
    elif method == "ORB":
        detector, norm = cv.ORB_create(nfeatures=1200), cv.NORM_HAMMING
    else:
        raise ValueError(method)
    keys, desc = detector.detectAndCompute(reference, None)
    others, candidates = detector.detectAndCompute(query, None)
    if desc is None or candidates is None or len(candidates) < 2:
        return Fit(None, 0, 0, 0., "no descriptors")
    pairs = cv.BFMatcher(norm).knnMatch(desc, candidates, k=2)
    kept = [a for a, b in pairs if a.distance < .75 * b.distance]
    return fit(np.float32([keys[m.queryIdx].pt for m in kept]),
               np.float32([others[m.trainIdx].pt for m in kept]), reference.shape)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference")
    parser.add_argument("query")
    parser.add_argument("--method", choices=["SIFT", "ORB"], default="SIFT")
    args = parser.parse_args()
    images = [cv.imread(p, cv.IMREAD_GRAYSCALE) for p in (args.reference, args.query)]
    if any(im is None or min(im.shape) < 2 for im in images):
        parser.error("Provide two readable images at least 2 x 2 pixels")
    print(json.dumps(register(*images, args.method).export(), indent=2))
