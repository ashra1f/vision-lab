import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from audit import matches
from demo import scene


class AuditTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.a, self.b = [Path(folder.name) / n for n in ("train", "val")]
        self.a.mkdir()
        self.b.mkdir()

    def test_nested_copy(self):
        (self.a / "cat").mkdir()
        scene(2).save(self.a / "cat/a.PNG")
        scene(2).save(self.b / "b.png")
        self.assertEqual(list(matches(self.a, self.b, 0)),
                         [dict(train="cat/a.PNG", val="b.png", distance=0)])

    def test_resize(self):
        scene(3).save(self.a / "x.png")
        scene(4).save(self.a / "y.png")
        scene(3).resize((80, 80)).save(self.b / "z.jpg")
        self.assertEqual([p["train"] for p in matches(self.a, self.b)], ["x.png"])

    def test_flat_images_collide(self):
        Image.new("L", (16, 16), 0).save(self.a / "black.png")
        Image.new("L", (16, 16), 255).save(self.b / "white.png")
        self.assertEqual(next(matches(self.a, self.b))["distance"], 0)

    def test_empty_split(self):
        with self.assertRaisesRegex(ValueError, "No supported"):
            list(matches(self.a, self.b))

    def test_invalid_threshold(self):
        with self.assertRaisesRegex(ValueError, "Threshold"):
            list(matches(self.a, self.b, 65))
