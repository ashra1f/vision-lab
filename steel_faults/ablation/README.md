# Which steel measurements matter?

![Latest paired comparison](../screenshots/ablation.png)

Each run removes one feature, then after all 27 singles, one of 351 pairs. Both Extra Trees models use 100 trees, five candidate features per split and seed 42. We reuse five stratified folds on the original 1,552 training rows. The 389 test rows stay outside this experiment.

A negative change means dropping the measurements hurt mean macro F1. Correlated inputs can mask each other. Small changes can reflect tree randomness. Treat this as exploratory evidence, especially when comparing many pairs.

[Fold scores](scores.json) · [Data attribution and original model](../README.md)

| Removed | Mean change in macro F1 |
| --- | ---: |
| X_Maximum | -0.0086 |
| X_Minimum | -0.0046 |
