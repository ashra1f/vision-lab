# Vision Lab

Small experiments in computer vision and machine learning. Each folder includes a way to reproduce the result and a test for something that can go wrong.

## [Board Gauge · Camera calibration for planar measurements](board_gauge/)

Four widely spaced anchors gave worse median accuracy on raw images. After lens correction, they beat the central layout on all 13 views by 95th percentile error. Inspect 598 check points in the offline demo.

[![Board Gauge compares raw and lens-corrected positions on a real calibration target](board_gauge/screenshots/audit.png)](board_gauge/)

## [Stereo matching under uneven lighting](stereo_bench/#exposure-mismatch)

Histogram equalization recovered 30,823 correct matches when one camera went dim. Under a brightness gradient it lost 8,904. Compare four lighting conditions and see what a second pass in the opposite direction discards.

[![Right camera and three disparity error maps for a dimmed image](stereo_bench/screenshots/exposure.png)](stereo_bench/#exposure-mismatch)

## [INT8 calibration for image denoising](tile_denoise/#cpu-deployment)

The smaller ONNX graph ran slower on this CPU. Compare latency, reconstruction quality and local errors when calibration uses clean or noisy photographs.

[![Denoising accuracy and latency across three ONNX graphs](tile_denoise/screenshots/edge.png)](tile_denoise/#cpu-deployment)

## [Reconnecting football tracks after a gap](track_replay/)

What happens when the visible players change? On one SkillCorner match, allowing tracks to go unmatched cut false links to absent players from 275 to 12. Explore the validation threshold and compare a distance rule with a learned matcher.

[![Track recovery with changing rosters](track_replay/screenshots/partial.png)](track_replay/#changing-rosters)

## [Reading order IDs with OpenCV and Tesseract](doc_readback/)

A cleaner scan can still yield the wrong order. Compare lighting correction, deskew and a two-pass review rule across 120 generated views, plus a separate check on scanned text.

[![Comparison of exact order IDs, wrong IDs and reviews](doc_readback/screenshots/scores.png)](doc_readback/)

## [Tiled denoising with PyTorch](tile_denoise/)

How much context does a tile need? A four-pixel margin eliminated measurable seams on four test scenes. A separate 16.8 MP disk-backed run checks the output around cuts and corners.

[![Denoising results and tile boundary error maps](tile_denoise/screenshots/seams.png)](tile_denoise/)

## [Planar image registration](registration/)

When 69 matching points still leave a 30-pixel alignment error, should the system request another frame? Compare ORB and SIFT with three acceptance rules across 40 image pairs.

[![Estimated and known outlines on full and partially visible frames](registration/screenshots/gallery.png)](registration/)

## [Steel fault classification](steel_faults/)

[Which steel measurements matter? Explore the ongoing five-fold ablation study.](steel_faults/ablation/)

PyTorch and ONNX Runtime agree on all 389 held-out decisions. [Reviewing 78 cases captures half the model errors in a retrospective simulation.](steel_faults/#review-budget)

[![Steel fault review budgets](steel_faults/screenshots/review.png)](steel_faults/)

## [Stereo Bench](stereo_bench/)

**OpenCV · FastAPI · stereo vision**
Which matcher fits a 33 ms frame budget? Compare two CPU pipelines on a real stereo pair, inspect pixel errors and try the binary inference endpoint.

[![Stereo disparity and error map on Middlebury Motorcycle](stereo_bench/screenshots/sgbm.png)](stereo_bench/)

## [Split Audit](split_audit/)

Can a resized training image slip into validation under a new filename? On a synthetic set, requiring identical visual fingerprints missed 11 of 20 copies. Allowing three bit differences caught all 20.

[![Split Audit compares a validation frame with two training images](split_audit/screenshots/review.png)](split_audit/)

[Run the experiment and inspect the failure cases](split_audit/README.md)
