# Who comes back after the gap?

A player disappears for one second. Another player turns up just 24 cm from the forecast. It's a convincing match and it's wrong. The original player ended up 2.05 m from the forecast.

![Single player error from frame 61035, with model comparisons](screenshots/gap10.png)

This experiment isolates **identity association** on [SkillCorner Open Data](https://github.com/SkillCorner/opendata) (MIT), match 2017461, Melbourne Victory vs Auckland FC. The locations come from broadcast tracking. The gaps are simulated.

## Reproduce

Use Python 3.13 from this directory. Download the [original tracking file](https://media.githubusercontent.com/media/SkillCorner/opendata/master/data/matches/2017461/2017461_tracking_extrapolated.jsonl) as `match.jsonl` (about 90 MB). The loader checks its SHA-256 and rejects Git LFS pointers.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python benchmark.py match.jsonl
python report.py
```

Open `results/gap10.html` and switch between the three durations. Each diagram shows the first wrong assignment in the earliest window with the most fitted-model mistakes. The lines connect endpoints, so they don't describe the player's actual path. Counts and coordinates are in `results/scores.json`.

## Where motion helps

Wrong identities on the second half, counted per assignment. Every model sees the same shuffled locations within each window.

| Gap | Assignments | Last position | Constant velocity | Fitted motion | Fitted gain |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.5 s | 6,464 | 76 | 20 | 18 | 0.949 |
| 1 s | 6,081 | 304 | 148 | 131 | 0.896 |
| 2 s | 5,381 | 830 | 797 | 615 | 0.778 |

A short extrapolation does most of the work at half a second. Over two seconds, even the fitted model gets 615 assignments wrong. In crowded starts with another eligible player less than 2 m away, it misses 231 of 769 (30%). With at least 5 m of separation, it misses 69 of 2,380 (2.9%). I would test an appearance cue on crowded starts first.

![Half-second replay](screenshots/gap5.png)
![Two-second replay](screenshots/gap20.png)

## What the numbers mean

- Take a window every 30 frames at 10 Hz. Keep at least two players with detected positions at the start, 0.5 s before it and the endpoint. Discard extrapolated points. Each horizon has a different eligible population.
- Predict the endpoint using the last position plus a scaled velocity estimated over the preceding 0.5 s. Fit one scalar per horizon on first-half displacements by least squares, sharing it across players and axes. The two baselines fix that scalar at zero and one.
- Shuffle the endpoints with seed 42. Minimize total Euclidean distance with SciPy's one-to-one assignment solver. IDs are used to form histories, define the shared roster and score predictions. The matcher gets coordinates alone.
- The roster is known in hindsight. There are no unmatched detections, new entrants or persistent track errors across windows. The published IDs are reference labels from a tracking system. One match with repeated players cannot establish generalization to other teams, camera setups or real dropouts.
