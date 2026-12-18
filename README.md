# Vision Lab

Small experiments in computer vision and machine learning. Each folder includes a way to reproduce the result and a test for something that can go wrong.

## [Steel fault classification](steel_faults/)

PyTorch and ONNX Runtime agree on all 389 held-out decisions. Explore where the classifier struggles and how the two runtimes compare on CPU.

[![Steel fault confusion matrix](steel_faults/screenshots/errors.png)](steel_faults/)

## [Stereo Bench](stereo_bench/)

**OpenCV · FastAPI · stereo vision**
Which matcher fits a 33 ms frame budget? Compare two CPU pipelines on a real stereo pair, inspect pixel errors and try the binary inference endpoint.

[![Stereo disparity and error map on Middlebury Motorcycle](stereo_bench/screenshots/sgbm.png)](stereo_bench/)

## [Split Audit](split_audit/)

Can a resized training image slip into validation under a new filename? On a synthetic set, requiring identical visual fingerprints missed 11 of 20 copies. Allowing three bit differences caught all 20.

[![Split Audit compares a validation frame with two training images](split_audit/screenshots/review.png)](split_audit/)

[Run the experiment and inspect the failure cases](split_audit/README.md)
