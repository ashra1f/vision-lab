# Stereo Bench

Can a CPU stereo pipeline keep up with a 30 Hz camera? A frame arrives every 33.3 ms. On the Motorcycle pair, block matching fits that budget in isolation. Semi-global matching loses fewer pixels but takes longer than a frame even at the median.

| Method | Coverage | MAE on predictions | Failed pixels | p50 | p95 |
|---|---:|---:|---:|---:|---:|
| BM, 15 px window | 78.40% | 1.21 px | 27.02% | 16.3 ms | 18.2 ms |
| SGBM, 5 px window | 87.23% | 1.12 px | 18.27% | 61.0 ms | 74.9 ms |

![SGBM produces a denser map but misses thin structures around the front wheel](screenshots/sgbm.png)

![BM leaves larger holes near wheel edges and across the background](screenshots/bm.png)

## Where the errors come from

The gold strip on the left reflects the 64-disparity search range. Close to the border, some candidate correspondences fall outside the right frame. Both algorithms also struggle around spokes and object boundaries. Cropping away the border would improve the headline score while hiding lost field of view.

Of 343,274 pixels with finite ground truth, a failure is an absent estimate or absolute error above 2 px. MAE excludes missing estimates, so read it alongside coverage. These are local metrics on one scene. The two configurations differ in filtering and window size as well as matching strategy.

## Reproduce

From this folder with Python 3.13 in a fresh virtual environment, run

```sh
python -m pip install -r dev.txt
python -m unittest -v
python benchmark.py
```

Open results/bm.html and results/sgbm.html. Compare results/metrics.json with [the recorded run](reference.json). Each matcher gets three warmups and 30 timed calls on the same pair with one OpenCV thread. Timing includes disparity conversion and invalidation. It excludes decoding, grayscale conversion, matcher construction and HTTP. The recorded Windows run used OpenCV 4.13.0 with GUI support. The install file uses its headless variant. Measure again on your target hardware before choosing a frame rate.

Data comes from [Middlebury 2014](https://vision.middlebury.edu/stereo/data/scenes2014/), Scharstein et al., GCPR 2014, via [scikit-image](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.stereo_motorcycle). The demo uses the quarter-resolution rectified Motorcycle pair.

## Exposure mismatch

What happens if the cameras disagree about brightness? I kept the left view and the disparity labels fixed, then changed the right view of the same Motorcycle pair. Equalizing both grayscale histograms separately recovered 30,823 correct matches in the dim case. A horizontal brightness gradient reversed that gain, costing 8,904 correct matches.

![Right view dimmed to 55 percent with error maps for three SGBM pipelines](screenshots/exposure.png)

After installing the development requirements above, run `python exposure.py` and open `results/exposure.html`. Use the four buttons to switch conditions. The report works offline. Compare `results/exposure.json` with [the reference counts](exposure_reference.json).

Each cell below gives the share of all 343,274 labeled pixels with an estimate within 2 px of the reference. Missing estimates count against the score.

| Right view | Raw SGBM | Equalized | Equalized + reverse check |
|---|---:|---:|---:|
| Original | 81.73% | 81.78% | 76.79% |
| Dim, 0.55× gain | 72.77% | 81.75% | 76.76% |
| Clipped, 1.65× gain | 33.39% | 68.97% | 60.09% |
| Linear gain from 0.35× to 1× | 72.42% | 69.83% | 61.64% |

**Why keep fewer pixels?** With clipped highlights, 11.91% of returned estimates were wrong after equalization. The extra check cut that to 6.68%, at the cost of dropping coverage from 78.29% to 64.39%. It removed 17,256 bad matches and 30,462 good ones. For a downstream system that can request another view, that trade can make sense. A dense reconstruction pipeline would need a way to fill the holes.

The extra pass swaps and mirrors the frames, runs the same SGBM matcher, then flips the result back. At each left pixel it looks up the reverse disparity at the nearest right pixel to `x - disparity`. It drops out-of-bounds projections, missing reverse estimates and disagreements above 1 px. The original OpenCV settings, including `disp12MaxDiff=1`, stay fixed. The timing table above excludes this additional pass.

**Limits.** Global equalization can compensate for a uniform gain. It cannot undo local changes in brightness ordering or recover texture lost to saturation. These are synthetic changes to 8-bit intensities on one real pair. They omit sensor noise, motion and automatic exposure dynamics. The scores measure disparity in pixels. Converting these errors to distances would require camera calibration.

## Serve a pair locally

Run `python -m uvicorn api:app` and execute this client in a second terminal.

```python
import cv2
import httpx
import numpy as np
from skimage.data import stereo_motorcycle

left, right, _ = stereo_motorcycle()
payload = b"".join(cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).tobytes() for x in (left, right))
response = httpx.post("http://127.0.0.1:8000/disparity",
                      params=dict(width=741, height=500, method="sgbm"), content=payload)
response.raise_for_status()
disparity = np.frombuffer(response.content, dtype="<f4").reshape(500, 741)
print(np.isfinite(disparity).mean())
```

Send left then right as rectified, row-major grayscale uint8 planes. Supported dimensions are 96–1920 by 32–1080. Choose bm or sgbm. Output is little-endian float32 disparity in pixels with NaN for missing values. Metric depth requires camera calibration. The service builds a matcher per request and has no authentication. Keep it local.

Optional Docker recipe, pending build verification

```sh
docker build -t stereo-bench .
docker run --rm -p 127.0.0.1:8000:8000 stereo-bench
```
