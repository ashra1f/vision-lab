"""Check the cost of changing calibration data for a small residual CNN."""
import json
from time import perf_counter_ns

import cv2 as cv
import numpy as np
import onnx
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process
import torch

from demo import OUT, SIGMA, TRAIN, TEST, photo, psnr
from tiles import Denoiser, predict

SIDE = 136  # 128 output pixels plus four pixels of context on each side


class Patches(CalibrationDataReader):
    def __init__(self, names, sigma):
        if not names or not set(names).issubset(TRAIN):
            raise ValueError("Calibration requires training scenes only")
        self.feed = self.batches(names, sigma)

    @staticmethod
    def batches(names, sigma):
        rng = np.random.default_rng(77)
        for name in names:
            image = photo(name)
            for _ in range(8):
                y, x = rng.integers(np.array(image.shape) - SIDE + 1)
                patch = image[y:y+SIDE, x:x+SIDE]
                noise = rng.standard_normal(patch.shape).astype(np.float32)
                yield {"image": (patch + sigma * noise).clip(0, 1)[None, None]}

    def get_next(self):
        return next(self.feed, None)


def convert(model, folder):
    raw = folder / "raw.onnx"
    fp = folder / "fp32.onnx"
    dims = {2: "height", 3: "width"}
    torch.onnx.export(model, torch.zeros(1, 1, SIDE, SIDE), str(raw),
                      input_names=["image"], output_names=["restored"], opset_version=17,
                      dynamic_axes={"image": dims, "restored": dims}, dynamo=False)
    quant_pre_process(str(raw), str(fp), skip_optimization=True)
    files = {"FP32": fp}
    for key, sigma in [("Clean", 0.), ("Noisy", SIGMA)]:
        path = folder / f"{key.lower()}.onnx"
        quantize_static(str(fp), str(path), Patches(TRAIN, sigma),
                        quant_format=QuantFormat.QDQ, per_channel=True,
                        activation_type=QuantType.QInt8, weight_type=QuantType.QInt8,
                        op_types_to_quantize=["Conv"])
        graph = onnx.load(path)
        onnx.checker.check_model(graph)
        weights = [w for w in graph.graph.initializer
                   if len(w.dims) == 4 and w.data_type == onnx.TensorProto.INT8]
        if len(weights) != 4:
            raise RuntimeError("Expected four INT8 convolution kernels")
        files[key] = path
    return files


def session(path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def infer(engine, image):
    batch = np.ascontiguousarray(image)[None, None]
    return engine.run(None, {"image": batch})[0][0, 0].clip(0, 1)


def timings(engines, patches, rounds=100):
    rng = np.random.default_rng(14)
    times = {key: [] for key in engines}
    for i in range(-10, rounds):
        patch = patches[i % len(patches)]
        for key in rng.permutation(list(engines)):
            engine = engines[key]
            start = perf_counter_ns()
            infer(engine, patch)
            elapsed = (perf_counter_ns() - start) / 1e6
            if i >= 0:
                times[key].append(elapsed)
    return {key: dict(zip(("p50_ms", "p95_ms"), np.percentile(t, [50, 95]).tolist()))
            for key, t in times.items()}


def evaluate(model, engines):
    rng = np.random.default_rng(123)
    rows, patches = [], []
    for name in TEST:
        clean = photo(name)
        noisy = (clean + SIGMA * rng.standard_normal(clean.shape).astype(np.float32)).clip(0, 1)
        ref = predict(model, noisy)
        y, x = (np.array(noisy.shape) - SIDE) // 2
        patches.append(np.ascontiguousarray(noisy[y:y+SIDE, x:x+SIDE]))
        panels = {"input": noisy, "reference": clean}
        for key, engine in engines.items():
            output = infer(engine, noisy)
            delta = np.abs(output - ref)
            if key == "FP32":
                np.testing.assert_allclose(ref, output, rtol=0, atol=1e-5)
            panels[key] = output
            rows.append(dict(scene=name, model=key, db=psnr(clean, output),
                             mae_255=float(delta.mean() * 255), max_255=float(delta.max() * 255)))
        if name == "hubble_deep_field":
            error = np.abs(panels["Clean"] - panels["FP32"])
            py, px = np.unravel_index(error.argmax(), error.shape)
            y, x = np.clip([py - 80, px - 110], 0, np.array(error.shape) - [160, 220])
            region = np.s_[y:y+160, x:x+220]
            for key, array in panels.items():
                sample = array[region]
                if key in ("Noisy", "Clean"):
                    diff = np.abs(sample - panels["FP32"][region])
                    sample = cv.applyColorMap(np.rint(diff * 10 * 255).clip(0, 255).astype("uint8"),
                                              cv.COLORMAP_INFERNO)
                    cv.circle(sample, (int(px-x), int(py-y)), 8, (255, 255, 255), 1)
                else:
                    sample = np.rint(sample * 255).astype("uint8")
                if not cv.imwrite(str(OUT / f"edge_{key}.png"), sample):
                    raise OSError("Could not save crop")
    return rows, timings(engines, patches)


def main():
    torch.set_num_threads(1)
    model = Denoiser().eval()
    model.load_state_dict(torch.load(OUT / "weights.pt", map_location="cpu", weights_only=True))
    files = convert(model, OUT)
    rows, stats = evaluate(model, {k: session(p) for k, p in files.items()})
    for key, path in files.items():
        stats[key].update(bytes=path.stat().st_size,
                          mean_db=float(np.mean([r["db"] for r in rows if r["model"] == key])))
    result = dict(ort=ort.__version__, side=SIDE, runs=100, summary=stats, scenes=rows)
    (OUT / "edge.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
