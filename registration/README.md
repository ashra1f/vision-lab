# When should an image registration pipeline abstain?

Imagine transferring an inspection region from a template onto a new frame. A good fit near the center can still put the inspection box on the wrong part at the edge. This tool estimates a planar mapping and returns a reason when the evidence is too weak to use it.

![A coffee photograph under the same known warp, with and without a central visibility restriction](screenshots/gallery.png)

The green line marks the known outline. On the left the estimated outline covers it almost exactly. On the right, **69 ORB inliers** support a transform whose 95th percentile error is **29.6 px**. The convex hull of those points covers just 5.2% of the reference. The fitter sees a small patch and has to extrapolate over the rest of the frame.

## Try it

Run from this directory with Python 3.13 in a fresh virtual environment.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python benchmark.py
python report.py
python align.py results/reference.png results/mild.png --method ORB
python align.py results/reference.png results/window.png --method ORB
```

Open results/gallery.html and results/scores.html to inspect the run. Replace the two PNG paths with your own reference and query to use the CLI. The default method is SIFT. Accepted fits include a 3 × 3 homography mapping reference coordinates into query pixels. A rejected fit returns a null homography and a reason. Request a clearer view before transferring the inspection region.

## What changes when we reject a fit?

![Results for ORB and SIFT under raw, count-only and geometric checks](screenshots/scores.png)

* **Raw** accepts every matrix returned by RANSAC.
* **Count** requires at least 12 inlier correspondences. The one-way matcher allows several reference points to select the same target.
* **Guarded** also requires inlier coverage of at least 15% in the reference, a convex projected outline and no crossing of the projective horizon inside the image.

Each method uses up to 1,200 requested features, brute-force two-neighbor matching, a 0.75 distance ratio and a 3 px RANSAC threshold. ORB uses Hamming distance and SIFT uses L2. The CLI applies the guarded rule. The benchmark scores all three policies on the same estimates.

### Where the extra checks help

The brick-to-rocket negative control produces 49 SIFT inliers covering 71% of the reference. A count check alone accepts it. The projection check rejects it. For ORB, adding the geometry checks to the count rule reduces poor accepted fits from nine to four at the cost of two good fits.

### Where they hurt

With SIFT, the guard rejects five good fits that raw RANSAC would have kept. The masked grass image has only 11.7% coverage but a grid error of 0.43 px. Conversely, the blurred camera image passes the guard despite 7.54 px error. The thresholds are illustrative. A production decision needs an independent validation set and an estimate of the cost of recapturing a frame versus inspecting the wrong location.

## Protocol and limits

Five photographs each produce four query images with known mappings (mild perspective, stronger tilt, blur and partial visibility). All 20 ordered pairs of different photographs serve as negative controls. We project a 9 × 9 grid over the entire reference through both matrices and measure Euclidean distance in query pixels, including hidden regions. A good fit has 95th percentile error at most 5 px. The score uses the known warp only during evaluation.

[Per-pair measurements](cases.csv) · [Policy totals](summary.csv)

One Windows CPU run with OpenCV 4.13.0 and one OpenCV thread gave median times of 23.86 ms for ORB and 123.20 ms for SIFT. The timer covers feature extraction through the geometric checks, with one warmup per method and one measurement per pair. All policies share that timing. The recorded build used opencv-python, while the requirements use the headless build. Results can vary across platforms.

The photographs are real. View changes and occlusions are simulated. The small set shares references across trials and does not establish a field failure rate. A single homography cannot model general scene parallax.

[scikit-image data credits](https://scikit-image.org/docs/stable/api/skimage.data.html) include Camera by Lav Varshney, Coffee by Rachel Michetti, Brick from CC0Textures and Grass from linolafett (CC0), plus Rocket by SpaceX (public domain). The example converts Coffee to grayscale, warps and masks it, then overlays projected boundaries.
