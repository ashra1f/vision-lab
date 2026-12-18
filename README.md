# Vision Lab

Small experiments in computer vision and machine learning. Each folder includes a way to reproduce the result and a test for something that can go wrong.

## [Split Audit](split_audit/)

Can a resized training image slip into validation under a new filename? On a synthetic set, requiring identical visual fingerprints missed 11 of 20 copies. Allowing three bit differences caught all 20.

[![Split Audit compares a validation frame with two training images](split_audit/screenshots/review.png)](split_audit/)

[Run the experiment and inspect the failure cases](split_audit/README.md)
