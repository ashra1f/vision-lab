# Steel fault classification

Once an inspection system has flagged a region, which defect category should an operator review? This experiment uses 27 measurements per region including shape, brightness and steel properties. Every row is already a fault. There are no healthy examples or raw images here.

A two-layer PyTorch network reached **0.776 macro F1** against **0.678** for standardized logistic regression. Macro averaging gives the 11 dirtiness cases the same class weight as the 135 miscellaneous faults.

![Confusion matrix showing 22 mistakes in each direction between bumps and other faults](screenshots/errors.png)

Bumps and Other account for 44 of 94 mistakes between them. Before automating routing, review samples from those two classes with an inspector. A faster model still makes those same errors.

## Reproduce the run

Use Python 3.13 in a fresh virtual environment.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python train.py
python report.py
```

Open results/errors.html. To work offline, pass the original UCI ZIP path to train.py. The loader checks its SHA-256. Training writes results/steel.onnx and results/metrics.json. The latter gives the exact input column order and output labels, including the original spelling K_Scatch. Send a float32 matrix of shape (N, 27) to features and take the argmax of each row of logits. The exported graph includes training-set normalization.

The stratified split uses seed 42, 1,552 training rows and 389 held out. The network uses 64 and 32 hidden units, ReLU and 150 full-batch AdamW steps. Both scalers fit training rows only. A single random split cannot establish transfer across production lines or dates. There is no plate-level grouping in this evaluation.

## Deployment check

[Recorded run](reference.json) on Windows CPU, one inference thread, batch size one. Each backend gets 50 warmups and 1,000 calls on the same row. Timings include Python invocation and returning NumPy output. Inputs are preallocated. Session startup, image processing and network transport are excluded.

| Backend | Median | p95 |
| --- | ---: | ---: |
| PyTorch eager | 75.5 µs | 125.16 µs |
| ONNX Runtime CPU | 21.3 µs | 27.6 µs |

All 389 predictions agreed, with zero observed maximum absolute logit difference. The export check rejects changed decisions even for near ties within numerical tolerance. Timing varies with hardware and background load.

Data and derived results use [Steel Plates Faults](https://doi.org/10.24432/C5J88N), Buscema, Terzi and Tastle (2010), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The pipeline converts one-hot labels to indices and standardizes features.

## Review budget

If an inspector can check only 78 of 389 cases, which ones should enter the queue? After training, run `python review.py` (optionally with the same ZIP path) and open results/review.html. The script replays the saved ONNX graph on the original test rows. See [both policies and residual errors](review.json).

![Inspection workload and error capture for three review budgets](screenshots/review.png)

Rank by lowest maximum softmax score or by smallest gap between the top two scores. Break ties in input order. The random baseline is the expected number of errors in a uniform sample without replacement.

At 78 reviews, the margin queue contains 47 of 94 mistakes versus 18.85 expected at random. The remaining 311 automated cases still contain 47 errors (15.1%). Low confidence routes 46 mistakes. A one-case difference on one split gives little reason to prefer either ranking.

This retrospective comparison assumes the full batch is available. It measures routing, not human accuracy or time saved. Validate the policy on a fresh production batch before choosing a cutoff.

## Feature ablation

[Explore the daily feature study](ablation/README.md). Run `python ablate.py` from this directory to evaluate the next feature or pair. The script accepts the original UCI ZIP as an optional argument. Open results/ablation.html for the latest comparison.

![Latest five-fold ablation](screenshots/ablation.png)
