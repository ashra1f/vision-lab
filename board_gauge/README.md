# Board Gauge

Where should four reference points sit on a flat inspection target? I expected a wider rectangle to help. On these photos, moving the anchors apart without correcting the lens made the median error almost twice as large. Once I corrected for distortion, the wider layout won on all 13 views by 95th percentile error.

![View 06 with four corner anchors. Lens correction removes a cluster of large errors near the middle of the board.](screenshots/audit.png)

## Reproduce the audit

From this directory in a fresh Python 3.13 environment, run

```sh
python -m pip install -r requirements.txt
python fetch.py
python -m unittest -v
python gauge.py
```

Open `results/index.html` in a browser. Switch between the 13 views and the two anchor layouts, then hover over a dot to inspect a residual. Both panels plot errors on the same input image so each dot stays in place. The display masks the background and rotates portrait boards. Measurements use the original coordinates.

Compare `results/metrics.json` with [the recorded run](reference.json). The script checks the local images against [SHA256SUMS](SHA256SUMS) before calibration. The reference run used OpenCV 4.13.0 on Windows with one CPU thread and OpenCL disabled. Small floating-point differences are possible across builds.

## Results

Errors are Euclidean distances in board coordinates, expressed as a percentage of one grid interval. The last column counts errors strictly above an illustrative threshold of 5% of that interval.

| Anchors | Lens correction | Median | 95th percentile | Above threshold |
|---|---|---:|---:|---:|
| Center | Off | 3.20% | 12.50% | 204 / 598 |
| Center | On | 1.19% | 4.33% | 15 / 598 |
| Wide | Off | 6.11% | 10.57% | 373 / 598 |
| Wide | On | 0.80% | 1.73% | 0 / 598 |

The four reference points fit almost exactly by construction. Testing the same points would hide the curved residual pattern in view 06. A homography can explain perspective but cannot model radial distortion. With lens correction, spreading the anchors across the target reduces extrapolation from noisy central corners.

## What stays out of the fit

1. Detect the 9 × 6 interior corners and refine them to subpixel precision.
2. Hold out one photo. Fit camera intrinsics and five distortion coefficients on the other 12 with OpenCV. Repeat for every photo.
3. On the held-out view, estimate an image-to-board homography from four corners. Compare a central 2 × 1 rectangle with the outer 8 × 5 rectangle, before and after lens correction.
4. Exclude both sets of anchors from scoring. All four methods use the same 46 checks per view. Pool the 598 distances before computing percentiles.

These images share one target and camera. Checks within a photo are correlated, and the detector sees the whole pattern. The ideal grid assumes flat paper and uniform printing. Zero threshold violations here cannot establish a production tolerance. For physical measurements, repeat with an independently measured target, multiple cameras and a known square size.

## Data

The [OpenCV 4.12.0 sample collection](https://github.com/opencv/opencv/tree/4.12.0/samples/data) provides the left-camera JPEGs numbered 01–09 and 11–14. The preview uses a masked, rotated and annotated crop of [left06.jpg](https://github.com/opencv/opencv/blob/4.12.0/samples/data/left06.jpg). Credit to the OpenCV contributors. See the [upstream license](https://github.com/opencv/opencv/blob/4.12.0/LICENSE). Source photos and generated HTML stay local.
