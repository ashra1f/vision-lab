# Can an order reader catch a one-digit mistake?

A warehouse scanner reads **4552420999**. The field has exactly ten digits, but the label says **4552420995**. This experiment separates valid-looking mistakes from unreadable fields so a lower text error rate cannot hide an increase in incorrect IDs.

The demo reproduces this case with label 100. Open results/example.html after running the benchmark to see the image before and after each correction.

## Run locally

Use Python 3.13 in a fresh virtual environment. Install [Tesseract OCR](https://tesseract-ocr.github.io/tessdoc/Installation.html) with the English language file and make the executable available on your PATH. Run these commands from this folder.

```sh
tesseract --list-langs
python -m pip install -r requirements.txt
python -m unittest -v
python benchmark.py
python report.py
python readback.py results/combined-100-raw.png
python readback.py results/combined-100-raw.png --consensus
```

Open results/example.html and results/scores.html to inspect the new run. Replace the sample path with a cropped block of dark English text on light paper. Leave enough margin for rotation. The CLI writes JSON with the rotation applied, the candidate ID as a string and a review flag. It runs locally and uses temporary PNG files during OCR.

For the label above, the default command corrects the tilt by −7° and returns 4552420995. The optional agreement rule sends the same label to review because the two readings disagree.

## What changed?

![Four OCR pipelines and an agreement rule compared on identical images](screenshots/scores.png)

[Recorded metrics](metrics.json) · [Per-image decisions](trials.csv) · [Reader](readback.py)

All methods use Tesseract English with page segmentation mode 6. The parser needs exactly one line matching the word Order followed by ten ASCII digits. It keeps leading zeros. Invalid or ambiguous readings go to review. A wrong ID means the parser accepted a number that disagreed with the reference.

1. **Original and Otsu.** Raw grayscale recovers 36 IDs and global binarization recovers 37. Both miss every label with the simulated shadow.
2. **Even lighting.** A 21 × 21 morphological closing estimates the brightness of the paper. Dividing by that estimate recovers all 24 shadow-only labels. Across all conditions, character error drops from 54.50% to 1.74%, yet wrong IDs rise from 4 to 14. More predictions pass the format check.
3. **Deskew.** Rotate an ink mask to maximize the variance of horizontal row sums. Search ±8° in one-degree steps, then refine at 0.2°. Apply the resulting angle to the corrected grayscale image. This recovers 119 of 120 IDs. The only rejection was the low-resolution version of label 113.
4. **Agreement.** Require the same valid ID before and after deskew. This sends 38 images to review, 37 more than deskew alone, with no measured reduction in wrong IDs. Both passes share the same recognizer and can repeat a mistake. For high-cost routing, check the candidate against an independent source such as a barcode or order ledger.

## Scope of the evidence

The benchmark generates 24 different labels (indices 100–123, separate from development indices 0–11) using Pillow's default font in four sizes. Each label appears clean, under a simulated shadow with noise, tilted, with both effects, and with both effects plus a round trip through 162 × 90 pixels. These are **120 correlated synthetic views** of a single layout. The experiment does not estimate a production error rate. Character error is total Levenshtein edits divided by total reference characters after collapsing whitespace. The ID metric preserves line boundaries. Read the expected and found columns as strings when importing CSV.

A separate sanity check uses the first two full body lines of [scikit-image's scanned page](https://scikit-image.org/docs/stable/api/skimage.data.html#skimage.data.page). Row slice 42:84 is enlarged threefold for every method. Against a manual 106-character transcription, the original had 23 edits and the illumination-corrected crop had zero. This single crop contains no order IDs and is excluded from all label totals.

Recorded on Windows with Tesseract 5.3.3.20231005, Pillow 11.3.0 and OpenCV 4.13.0. The dependency list uses the headless OpenCV build. OCR can vary with language weights and versions. The SHA-256 of the recorded eng.traineddata file was `7d4322bd2a7749724879683fc3912cb542f19906c83bcc1a52132556427170b2`.
