"""Offline player association across simulated broadcast gaps, at 10 Hz."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist

URL = "https://media.githubusercontent.com/media/SkillCorner/opendata/master/data/matches/2017461/2017461_tracking_extrapolated.jsonl"
SHA = "59cfa5588efee041da439f44df5b5b92f2b7305571dc831164e3d05f7415787a"
HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
HISTORY = 5
GAPS = (5, 10, 20)


def observed(players):
    return {p["player_id"]: (p["x"], p["y"]) for p in players
            if p["is_detected"] and p["player_id"] is not None
            and p["x"] is not None and p["y"] is not None}


def load(path):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != SHA:
            raise ValueError("Unexpected match file. Use the Git LFS media URL in the README.")
    halves = {1: {}, 2: {}}
    with path.open(encoding="utf-8") as f:
        for row in map(json.loads, f):
            if row["period"] in halves:
                halves[row["period"]][row["frame"]] = observed(row["player_data"])
    return halves


def windows(frames, gap):
    # Same cadence across horizons. Never use a location inside the simulated gap.
    for t in range(min(frames) + HISTORY, max(frames) - gap + 1, 30):
        past, now, end = [frames.get(i, {}) for i in (t - HISTORY, t, t + gap)]
        ids = sorted(past.keys() & now.keys() & end.keys())
        if len(ids) < 2:
            continue
        a, b, c = [np.array([row[key] for key in ids], dtype=float)
                   for row in (past, now, end)]
        yield t, b, (b - a) * (gap / HISTORY), c


def fit_gain(samples):
    # Least squares with a single coefficient shared across axes and players.
    cross = energy = 0.
    for _, start, step, end in samples:
        cross += np.sum(step * (end - start))
        energy += np.sum(step ** 2)
    if not energy:
        raise ValueError("No motion to fit")
    return float(cross / energy)


def associate(predictions, detections):
    cost = cdist(predictions, detections)
    if cost.shape[0] != cost.shape[1]:
        raise ValueError("This benchmark requires equal group sizes")
    _, cols = linear_sum_assignment(cost)
    return cols


def evaluate(halves, gap):
    train = list(windows(halves[1], gap))
    gain = fit_gain(train)
    gains = {"Last position": 0., "Constant velocity": 1., "Fitted motion": gain}
    rng = np.random.default_rng(42)
    totals = {name: {"wrong": 0, "failed_windows": 0} for name in gains}
    count = n = 0
    example = None
    worst = None
    buckets = [{"total": 0, "wrong": 0} for _ in range(3)]
    for frame, start, step, end in windows(halves[2], gap):
        n += 1
        count += len(start)
        shuffle = rng.permutation(len(end))
        detections = end[shuffle]
        matches = {}
        for name, scale in gains.items():
            cols = associate(start + step * scale, detections)
            selected = shuffle[cols]
            wrong = selected != np.arange(len(end))
            matches[name] = (selected, wrong)
            totals[name]["wrong"] += int(wrong.sum())
            totals[name]["failed_windows"] += int(wrong.any())
        fitted, wrong = matches["Fitted motion"]
        # Distance to the nearest other eligible player at the start of the gap.
        dist = cdist(start, start)
        np.fill_diagonal(dist, np.inf)
        closest = dist.min(axis=1)
        for group, bucket in enumerate(buckets):
            mask = np.digitize(closest, [2., 5.]) == group
            bucket["total"] += int(mask.sum())
            bucket["wrong"] += int((mask & wrong).sum())
        if wrong.any() and (worst is None or wrong.sum() > worst):
            worst = wrong.sum()
            example = {"frame": frame, "start": start.tolist(), "end": end.tolist(),
                       "predicted": (start + gain * step).tolist(),
                       "assignment": fitted.tolist()}
    return {"gap": gap, "gain": gain, "train_windows": len(train), "windows": n,
            "players": count, "models": totals, "spacing": buckets, "example": example}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("match", type=Path)
    args = parser.parse_args()
    halves = load(args.match)
    scores = [evaluate(halves, gap) for gap in GAPS]
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / "scores.json").write_text(json.dumps(scores, indent=2), encoding="utf-8")
    for score in scores:
        print({k: v for k, v in score.items() if k != "example"})
        if score["example"]:
            print("Example:", score["example"]["frame"], score["example"]["assignment"])


if __name__ == "__main__":
    main()
