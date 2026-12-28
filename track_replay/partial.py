"""Evaluate track recovery when the visible roster changes during a one-second gap."""
import argparse
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from benchmark import HISTORY, RESULTS, fit_gain, load, windows

GAP = 10
TARGET = 0.97


@dataclass
class Scene:
    frame: int
    start: np.ndarray
    step: np.ndarray
    end: np.ndarray
    truth: np.ndarray  # endpoint column or -1 if the player is missing


def scenes(frames):
    rng = np.random.default_rng(42)
    for t in range(min(frames) + HISTORY, max(frames) - GAP + 1, 30):
        past, now, end = [frames.get(i, {}) for i in (t - HISTORY, t, t + GAP)]
        tracks = sorted(past.keys() & now.keys())
        if not tracks:
            continue
        ids = rng.permutation(sorted(end))
        columns = {key: i for i, key in enumerate(ids)}
        start = np.array([now[k] for k in tracks], dtype=float)
        before = np.array([past[k] for k in tracks], dtype=float)
        yield Scene(t, start, (start - before) * (GAP / HISTORY),
                    np.array([end[k] for k in ids], dtype=float).reshape(-1, 2),
                    np.array([columns.get(k, -1) for k in tracks]))


def rival_margin(cost):
    """Distance to the best alternative minus this distance, clipped in metres."""
    if cost.shape[1] < 2:
        return np.full_like(cost, 10.)
    best = cost.argmin(axis=1)
    alternative = np.broadcast_to(cost.min(axis=1)[:, None], cost.shape).copy()
    alternative[np.arange(len(cost)), best] = np.partition(cost, 1, axis=1)[:, 1]
    return np.clip(alternative - cost, -10., 10.)


def features(start, step, end, gain):
    error = cdist(start + gain * step, end)
    speed = np.broadcast_to(np.linalg.norm(step, axis=1)[:, None], error.shape)
    return np.stack([error, cdist(start, end), speed, rival_margin(error),
                     rival_margin(error.T).T], axis=-1)


def fit(train, gain):
    xs, ys = [], []
    for s in train:
        if not len(s.end):
            continue
        x = features(s.start, s.step, s.end, gain)
        xs.append(x.reshape(-1, x.shape[-1]))
        ys.append((s.truth[:, None] == np.arange(len(s.end))).ravel())
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=500))
    return model.fit(np.concatenate(xs), np.concatenate(ys))


def assign(scores, threshold):
    """A private skip option per track prevents invalid edges from stealing a match."""
    rows, cols = scores.shape
    if threshold is not None:
        dummy = np.full((rows, rows), -np.inf)
        np.fill_diagonal(dummy, threshold)
        scores = np.column_stack((scores, dummy))
    i, j = linear_sum_assignment(scores, maximize=True)
    links = np.full(rows, -1, dtype=int)
    links[i] = np.where(j < cols, j, -1)
    return links


def score_scene(s, model, gain):
    error = cdist(s.start + gain * s.step, s.end)
    if not len(s.end):
        return -error, -error
    x = features(s.start, s.step, s.end, gain)
    logits = model.decision_function(x.reshape(-1, x.shape[-1])).reshape(error.shape)
    return -error, logits


def counts(truth, links):
    correct = (links == truth) & (truth >= 0)
    return np.array([correct.sum(), ((links >= 0) & (truth < 0)).sum(),
                     ((links >= 0) & (truth >= 0) & ~correct).sum(),
                     ((links < 0) & (truth >= 0)).sum()])


def metrics(c):
    tp, ghost, swap, missed = map(int, c)
    return dict(correct=tp, absent_link=ghost, swap=swap, skipped=missed,
                precision=tp / max(1, tp + ghost + swap),
                recall=tp / max(1, tp + swap + missed))


def measure(batch, column, threshold):
    total = np.zeros(4, dtype=int)
    for scene, scores in batch:
        total += counts(scene.truth, assign(scores[column], threshold))
    return dict(threshold=threshold, **metrics(total))


def choose(curve):
    valid = [r for r in curve if r["precision"] >= TARGET]
    if not valid:
        raise ValueError("No validation setting met the precision target")
    return max(valid, key=lambda r: (r["recall"], r["precision"]))


def evaluate_partial(halves):
    first = halves[1]
    cut = min(first) + int(.6 * (max(first) - min(first)))
    gain = fit_gain(w for w in windows(first, GAP) if w[0] + GAP < cut)
    train = [s for s in scenes(first) if s.frame + GAP < cut]
    valid = [s for s in scenes(first) if s.frame - HISTORY >= cut]
    model = fit(train, gain)

    def prepare(group):
        return [(s, score_scene(s, model, gain)) for s in group]

    val = prepare(valid)
    curves = {"Radius": [measure(val, 0, -r / 4) for r in range(1, 25)],
              "Learned": [measure(val, 1, r / 4) for r in range(-20, 25)]}
    chosen = {key: choose(curve) for key, curve in curves.items()}
    test = prepare(scenes(halves[2]))
    results = {"Forced": measure(test, 0, None)}
    for index, name in enumerate(curves):
        results[name] = measure(test, index, chosen[name]["threshold"])
    return dict(gain=gain, cut=cut, train=len(train), validation=len(valid), test=len(test),
                tracks=sum(len(s.truth) for s, _ in test),
                absent=sum(int((s.truth < 0).sum()) for s, _ in test),
                arrivals=sum(len(s.end) - int((s.truth >= 0).sum()) for s, _ in test),
                chosen=chosen, results=results, curves=curves)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("match", type=Path)
    result = evaluate_partial(load(parser.parse_args().match))
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "partial.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k != "curves"}, indent=2))
