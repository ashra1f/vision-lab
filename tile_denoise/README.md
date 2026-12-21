# How much context does a tile need?

A convolutional model trained on small patches can leave a grid on a large image. Each internal cut creates a fake image edge. This experiment trains a grayscale denoiser and compares tiled predictions with the exact same network run on a whole frame.

![Chelsea with synthetic noise, the denoised image, and difference maps for three tile margins](screenshots/seams.png)

The lower row shows absolute differences from the whole-frame prediction, amplified tenfold. With no context the mean PSNR loss is just 0.083 dB, yet a grid is easy to spot in the difference map. Looking only at the whole-image score hides the issue.

## Reproduce

Run from this directory in a fresh Python 3.13 environment. No pretrained weights, external service or GPU are required.

```sh
python -m pip install -r requirements.txt
python -m unittest -v
python demo.py
python report.py
python tiles.py results/noisy.npy results/recovered.npy --size 128
python stress.py
```

Open results/seams.html and results/quality.html. The demo trains and saves results/weights.pt, metrics.csv and sample arrays under results/. The CLI accepts a two-dimensional float32 NumPy file in [0, 1] and writes a new file of the same shape. It refuses to overwrite an existing destination. Use a fresh output name on repeat runs.

## Why four pixels work

Four 3 × 3 convolutions at stride one give each output pixel a 9 × 9 receptive field. Each 128 × 128 output tile therefore reads up to 136 × 136 pixels, then discards the outer predictions. At the actual image border the input slice ends at the edge, so every convolution applies its own zero padding exactly where it would on the full frame. Partial final tiles need no extra padding or blending.

The file path uses memory maps for input and output. Model activations scale with the expanded tile, while the operating system controls file caching. A single 16-channel float32 feature map at 136 × 136 occupies about 1.13 MiB. On a 4097 × 4099 frame that same layer would occupy about 1 GiB. Those are tensor sizes, not measurements of peak process memory.

## Reconstruction quality and processing cost

![Scene-level PSNR and tile seam error at four different context widths](screenshots/quality.png)

[Full measurements](metrics.csv) · [Large-file check](stress.json)

* **Quality.** Across four held-out scenes, mean PSNR was 20.74 dB for the noisy input, 28.75 dB for a fixed 5 × 5 Gaussian filter (sigma 1) and 29.37 dB for the CNN with four pixels of context. The CNN trailed the filter on Brick and Chelsea. The largest gain came from Hubble, where the model beat smoothing by 1.88 dB. Four scenes are too few to claim a general advantage.
* **Seams.** The seam metric averages absolute differences from full inference within four pixels on each side of an internal cut, on a 0–255 scale. Mean error fell from 2.32 without context to 0.41 with two pixels and zero observed with four. The extra pixels processed averaged 10.7% at four and 22.0% at eight. These are input counts, not latency estimates.
* **Scale.** A separate disk-backed run used a 4097 × 4099 mosaic made by repeating the noisy Chelsea frame. Processing and flushing took 4.909 s. The largest difference across sixteen 25 × 25 windows, including corners and seams, was 1.2 × 10⁻⁷ against independently evaluated larger crops. This exercises the I/O path and odd dimensions. It adds no independent test photos. Allow about 130 MiB of temporary disk space.

## Experimental setup

The network predicts a noise residual with three 16-channel ReLU stages and a linear output layer. Training uses 400 Adam steps at 0.002, 12 random 40 × 40 patches per step, mean squared error and seed 42. Inputs have additive Gaussian noise with standard deviation 25/255 and clipping to [0, 1]. Test noise uses a separate seed of 123. Results average per-image metrics equally. Runtime in the CSV is the median of three in-memory calls per configuration, including tile copies. The recorded CPU run used one PyTorch thread on Windows, PyTorch 2.6.0 and OpenCV 4.13.0. The dependency list uses the headless OpenCV build.

This radius applies to this specific network. Attention across tiles, spatial normalization or downsampling can break the equivalence. The demo loads entire test frames to verify the result. Only the CLI and the large-file check exercise disk-backed inference. Real sensor noise and industrial defect preservation have not been evaluated.

## Image credits

All scenes come from [scikit-image's sample collection](https://scikit-image.org/docs/stable/api/skimage.data.html). Training uses Coffee (Rachel Michetti), Grass (linolafett), Gravel (CC0Textures), Camera (Lav Varshney) and Astronaut (NASA). Testing uses Chelsea (Stefan van der Walt, CC0), Brick (CC0Textures), Rocket (SpaceX) and Hubble Deep Field (NASA). The screenshot shows grayscale, noisy and processed versions of Chelsea.
