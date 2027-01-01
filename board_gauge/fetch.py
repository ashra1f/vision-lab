"""Download the 13 numbered left-camera views in OpenCV's sample set."""
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen


SOURCE = "https://raw.githubusercontent.com/opencv/opencv/4.12.0/samples/data/"


def fetch(i):
    name = f"left{i:02}.jpg"
    path = Path("data") / name
    if not path.exists():
        with urlopen(SOURCE + name, timeout=30) as response:
            content = response.read()
        if not content.startswith(b"\xff\xd8"):
            raise ValueError(f"{name} is not a JPEG")
        path.write_bytes(content)
    return sha256(path.read_bytes()).hexdigest() + "  " + name


if __name__ == "__main__":
    Path("data").mkdir(exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        for record in pool.map(fetch, [i for i in range(1, 15) if i != 10]):
            print(record)
