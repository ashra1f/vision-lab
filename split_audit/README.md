# Split Audit

A photo gets exported twice, once as a PNG and once as a small JPEG. The filenames differ. So do the bytes. Before trusting a validation score, check whether the same scene appears in both splits.

![A resized JPEG differs from its original by three bits and from its closest unrelated image by 22 bits](screenshots/review.png)

## Try it

Run from this directory with Python 3.10+ in a virtual environment.

```sh
python -m pip install -r requirements.txt
python demo.py
python -m unittest
```

To reproduce both screenshots, run `python report.py reports` and open `reports/review.html` and `reports/benchmark.html` in a browser. Both reports work offline.

To audit your own dataset, pass two directories. The scanner walks their subdirectories and reads PNG, JPEG and WebP files.

```sh
python audit.py data/train data/val --threshold 5 > candidates.jsonl
```

Each line gives the two relative paths and their distance. Lower scores mean similar horizontal brightness patterns. An empty output with a successful exit means no pair met the threshold. A decoding error stops the scan, so discard partial output on failure.

## How much tolerance helps?

The demo draws 40 scenes from fixed seeds. It shrinks the first 20 from 256 × 256 to 80 × 80 and saves them as JPEGs at quality 45. Each JPEG is compared with all 40 originals. These are the results with Python 3.13 and Pillow 11.3.

| Maximum bit differences | Copies found | Unrelated pairs flagged |
| ---: | ---: | ---: |
| 0 | 9/20 | 0/780 |
| 3 | 20/20 | 0/780 |
| 5 | 20/20 | 0/780 |
| 12 | 20/20 | 0/780 |
| 20 | 20/20 | 4/780 |

![Benchmark output across five bit thresholds](screenshots/benchmark.png)

The first three bits of tolerance recover every missed copy in this small experiment. For a real dataset, label a sample of close pairs before choosing a cutoff. Adjacent video frames can be much harder to distinguish than random shapes.

## Why review the matches?

After correcting EXIF orientation, the scanner reduces each image to a 9 × 8 grayscale grid. Comparing horizontal neighbors gives a 64-bit difference hash. The distance counts the bits that disagree.

A black frame and a white frame both score zero against each other because neither has horizontal edges. Crops and flips can cause the opposite problem. Inspect candidates side by side before changing a split. The tool never edits images.

The exhaustive search uses one comparison per train–validation pair. For 10,000 images on each side that means 100 million comparisons. Start with a subset for large collections.
