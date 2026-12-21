"""Train on five scenes and evaluate on four different photographs."""
import csv
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np
from skimage import data
import torch

from tiles import Denoiser, predict, tiled

OUT = Path("results")
TRAIN = ("coffee", "grass", "gravel", "camera", "astronaut")
TEST = ("chelsea", "brick", "rocket", "hubble_deep_field")
SIGMA = 25 / 255
SIZE = 128


def photo(name):
    image = getattr(data, name)()
    if image.ndim == 3:
        image = cv.cvtColor(image, cv.COLOR_RGB2GRAY)
    return image.astype(np.float32) / 255


def train():
    rng = np.random.default_rng(42)
    images = [photo(name) for name in TRAIN]
    model = Denoiser()
    optimizer = torch.optim.Adam(model.parameters(), lr=.002)
    for step in range(400):
        patches = []
        for _ in range(12):
            image = images[rng.integers(len(images))]
            y, x = rng.integers(np.array(image.shape) - 40 + 1)
            patches.append(image[y:y+40, x:x+40])
        clean = torch.from_numpy(np.stack(patches))[:, None]
        noisy = (clean + SIGMA * torch.randn_like(clean)).clamp(0, 1)
        loss = (model(noisy) - clean).square().mean()
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if step % 100 == 99:
            print("step", step + 1, "batch MSE", round(loss.item(), 6), flush=True)
    return model.eval()


def psnr(a, b):
    return float(-10 * np.log10(np.mean((a - b) ** 2, dtype=np.float64)))


def seam_mask(shape, size=SIZE, radius=4):
    h, w = shape
    mask = np.zeros(shape, bool)
    for cut in range(size, h, size):
        mask[max(0, cut-radius):cut+radius, :] = True
    for cut in range(size, w, size):
        mask[:, max(0, cut-radius):cut+radius] = True
    return mask


def benchmark(model):
    rng = np.random.default_rng(123)
    records = []
    for name in TEST:
        clean = photo(name)
        noisy = (clean + SIGMA * rng.standard_normal(clean.shape).astype(np.float32)).clip(0, 1)
        smooth = cv.GaussianBlur(noisy, (5, 5), 1.0)
        full = predict(model, noisy)
        mask = seam_mask(clean.shape)
        demo = {"clean": clean, "noisy": noisy, "full": full}
        for halo in (0, 2, 4, 8):
            out = np.empty_like(noisy)
            times = []
            for _ in range(3):
                start = perf_counter()
                pixels = tiled(model, noisy, out, SIZE, halo)
                times.append(1000 * (perf_counter() - start))
            error = np.abs(out - full)
            if halo >= model.radius:
                np.testing.assert_allclose(out, full, atol=1e-5, rtol=0)
            records.append(dict(scene=name, halo=halo, noisy_db=psnr(clean, noisy),
                                gaussian_db=psnr(clean, smooth), full_db=psnr(clean, full),
                                tiled_db=psnr(clean, out), seam_mae_255=255 * error[mask].mean(),
                                max_abs=error.max(), input_ratio=pixels / noisy.size,
                                median_ms=np.median(times)))
            demo[f"error{halo}"] = error
        if name == "chelsea":
            np.savez(OUT / "example.npz", **demo)
            np.save(OUT / "noisy.npy", noisy)
    with (OUT / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)
    for halo in (0, 2, 4, 8):
        rows = [r for r in records if r["halo"] == halo]
        print(halo, {k: round(float(np.mean([r[k] for r in rows])), 7)
                     for k in rows[0] if k not in ("scene", "halo")})


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    torch.manual_seed(42)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    network = train()
    torch.save(network.state_dict(), OUT / "weights.pt")
    benchmark(network)
