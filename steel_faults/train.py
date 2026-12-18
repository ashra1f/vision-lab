"""Classify known steel faults and check the deployment artifact."""
import hashlib
import io
import json
from pathlib import Path
import sys
from time import perf_counter_ns
from urllib.request import urlopen
import zipfile

import numpy as np
import onnxruntime as ort
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import torch
from torch import nn

URL = "https://archive.ics.uci.edu/static/public/198/steel+plates+faults.zip"
SHA = "cb8eb9859198b63f053e443513036b401746fa517ef58bd17c846c6741c93919"


def dataset(raw):
    if hashlib.sha256(raw).hexdigest() != SHA:
        raise ValueError("Unexpected archive")
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        names = z.read("Faults27x7_var").decode().splitlines()
        data = np.loadtxt(z.open("Faults.NNA"), dtype=np.float32)
    return data[:, :27].copy(), data[:, 27:].argmax(1), names


class Classifier(nn.Module):
    def __init__(self, x):
        super().__init__()
        self.register_buffer("center", x.mean(0))
        self.register_buffer("scale", x.std(0).clamp_min(1e-6))
        self.net = nn.Sequential(nn.Linear(27, 64), nn.ReLU(), nn.Linear(64, 32),
                                 nn.ReLU(), nn.Linear(32, 7))

    def forward(self, x):
        return self.net((x - self.center) / self.scale)


def latency(fn):
    for _ in range(50):
        fn()
    samples = []
    for _ in range(1000):
        start = perf_counter_ns()
        fn()
        samples.append((perf_counter_ns() - start) / 1000)
    return np.percentile(samples, [50, 95]).round(2).tolist()


def verify(a, b):
    np.testing.assert_allclose(a, b, atol=1e-4, rtol=1e-5)
    np.testing.assert_array_equal(a.argmax(1), b.argmax(1))
    return float(np.abs(a - b).max())


def run(raw):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    x, y, names = dataset(raw)
    train, test = train_test_split(np.arange(len(y)), test_size=.2, stratify=y, random_state=42)
    baseline = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    linear = baseline.fit(x[train], y[train]).predict(x[test])
    features = torch.from_numpy(x[train])
    target = torch.tensor(y[train], dtype=torch.long)
    model = Classifier(features)
    opt = torch.optim.AdamW(model.parameters(), lr=.01)
    for _ in range(150):
        opt.zero_grad()
        loss = nn.functional.cross_entropy(model(features), target)
        loss.backward()
        opt.step()
    model.eval()
    out = Path("results")
    out.mkdir(exist_ok=True)
    torch.onnx.export(model, features[:1], str(out / "steel.onnx"), opset_version=17,
                      input_names=["features"], output_names=["logits"], dynamo=False,
                      dynamic_axes={"features": {0: "batch"}, "logits": {0: "batch"}})
    cfg = ort.SessionOptions()
    cfg.intra_op_num_threads = 1
    runtime = ort.InferenceSession(str(out / "steel.onnx"), cfg, providers=["CPUExecutionProvider"])
    batch = x[test]
    one = batch[:1]
    tensor = torch.from_numpy(one)
    with torch.inference_mode():
        logits = model(torch.from_numpy(batch)).numpy()
        delta = verify(logits, runtime.run(None, {"features": batch})[0])
        pt = latency(lambda: model(tensor).numpy())
        onnx = latency(lambda: runtime.run(None, {"features": one})[0])
    pred = logits.argmax(1)
    report = dict(train=len(train), test=len(test), features=names[:27], labels=names[27:],
                  baseline_f1=f1_score(y[test], linear, average="macro"),
                  mlp_f1=f1_score(y[test], pred, average="macro"),
                  torch_us=pt, ort_us=onnx, max_delta=delta,
                  matrix=confusion_matrix(y[test], pred).tolist())
    (out / "metrics.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    run(Path(sys.argv[1]).read_bytes() if len(sys.argv) > 1 else urlopen(URL, timeout=60).read())
