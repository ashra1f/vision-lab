"""Run a local denoiser on memory-mapped grayscale arrays."""
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn


class Denoiser(nn.Module):
    # Four stride-one 3x3 layers give a 9x9 receptive field.
    radius = 4

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 1, 3, padding=1),
        )

    def forward(self, image):
        return image - self.net(image)


@torch.inference_mode()
def predict(model, patch):
    batch = torch.tensor(patch, dtype=torch.float32)[None, None]
    return model(batch)[0, 0].clamp(0, 1).numpy()


def tiled(model, source, output, size=128, halo=4):
    """Write non-overlapping cores. Only true image edges see network padding."""
    if size < 1 or halo < 0:
        raise ValueError("Invalid tile geometry")
    if source.ndim != 2 or source.shape != output.shape or not source.size:
        raise ValueError("Expected equally sized nonempty grayscale arrays")
    if source.dtype != np.float32 or output.dtype != np.float32:
        raise ValueError("Expected float32 arrays")
    if np.shares_memory(source, output):
        raise ValueError("In-place writes would corrupt the next tile")
    height, width = source.shape
    pixels = 0
    for top in range(0, height, size):
        for left in range(0, width, size):
            bottom, right = min(top + size, height), min(left + size, width)
            y, x = max(0, top - halo), max(0, left - halo)
            patch = source[y:bottom + halo, x:right + halo]
            pred = predict(model, patch)
            output[top:bottom, left:right] = pred[top-y:bottom-y, left-x:right-x]
            pixels += patch.size
    return pixels


def run_file(model, source, destination, size):
    image = np.load(source, mmap_mode="r", allow_pickle=False)
    if image.ndim != 2 or image.dtype != np.float32 or not image.size or size < 1:
        raise ValueError("Expected a nonempty 2D float32 .npy file and a positive tile size")
    # Exclusive creation also protects hard links and the input file.
    with Path(destination).open("xb") as stream:
        np.lib.format.write_array_header_1_0(
            stream, dict(descr=image.dtype.str, fortran_order=False, shape=image.shape))
        stream.truncate(stream.tell() + image.nbytes)
    output = np.load(destination, mmap_mode="r+", allow_pickle=False)
    tiled(model, image, output, size, model.radius)
    output.flush()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--weights", default="results/weights.pt")
    parser.add_argument("--size", type=int, default=128)
    args = parser.parse_args()
    network = Denoiser()
    network.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    run_file(network.eval(), args.source, args.destination, args.size)
