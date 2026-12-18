"""Generate scene pairs and measure the effect of the distance threshold."""
import random
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw

from audit import matches


def scene(seed):
    rng = random.Random(seed)
    image = Image.new("L", (256, 256), 32)
    draw = ImageDraw.Draw(image)
    for _ in range(15):
        x, y = rng.randrange(200), rng.randrange(200)
        draw.ellipse((x, y, x + rng.randrange(10, 56), y + 45), rng.randrange(256))
    return image


def benchmark(root):
    train, val = root / "train", root / "val"
    train.mkdir()
    val.mkdir()
    for i in range(40):
        scene(i).save(train / f"{i}.png")
        if i < 20:
            scene(i).resize((80, 80)).save(val / f"{i}.jpg", quality=45)
    pairs = list(matches(train, val, 64))
    for limit in (0, 3, 5, 12, 20):
        hits = [p for p in pairs if p["distance"] <= limit]
        true = sum(Path(p["train"]).stem == Path(p["val"]).stem for p in hits)
        print(f"{limit:2}  {true}/20 recovered  {len(hits)-true}/780 false alarms")


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        benchmark(Path(folder))
