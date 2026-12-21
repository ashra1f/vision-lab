"""Exercise disk-backed inference on a large mosaic and check selected windows."""
import json
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np
import torch

from tiles import Denoiser, predict, run_file

OUT = Path("results")


def check(net, shape=(4097, 4099), size=128):
    seed = np.load(OUT / "noisy.npy")
    with tempfile.TemporaryDirectory(dir=OUT) as directory:
        src, dst = Path(directory) / "in.npy", Path(directory) / "out.npy"
        image = np.lib.format.open_memmap(src, mode="w+", dtype=np.float32, shape=shape)
        columns = np.arange(shape[1]) % seed.shape[1]
        for y in range(shape[0]):
            image[y] = seed[y % seed.shape[0], columns]
        image.flush()
        start = perf_counter()
        run_file(net, src, dst, size)
        elapsed = perf_counter() - start
        result = np.load(dst, mmap_mode="r")
        # Use a larger, independently positioned crop around each check.
        errors = []
        for y in (0, size - 7, shape[0] // 2, shape[0] - 25):
            for x in (0, size - 9, shape[1] // 2, shape[1] - 25):
                i, j = max(0, y - 16), max(0, x - 16)
                reference = predict(net, image[i:y+41, j:x+41])[y-i:y-i+25, x-j:x-j+25]
                observed = np.array(result[y:y+25, x:x+25], copy=True)
                np.testing.assert_allclose(observed, reference, rtol=0, atol=1e-5)
                errors.append(float(np.abs(observed - reference).max()))
        del result, image
    return dict(shape=shape, tile=size, halo=net.radius, seconds=round(elapsed, 3),
                checked_windows=len(errors), max_sample_error=max(errors))


if __name__ == "__main__":
    torch.set_num_threads(1)
    model = Denoiser()
    model.load_state_dict(torch.load(OUT / "weights.pt", map_location="cpu", weights_only=True))
    report = check(model.eval())
    print(report)
    (OUT / "stress.json").write_text(json.dumps(report, indent=2) + "\n")
