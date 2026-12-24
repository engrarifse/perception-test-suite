"""Download the model (20 MB) and the labelled images (7 MB). Run once."""
import io
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).parent.parent
MODEL_URL = "https://github.com/Megvii-BaseDetection/YOLOX/releases/download/0.1.1rc0/yolox_tiny.onnx"
DATA_URL = "https://github.com/ultralytics/assets/releases/download/v0.0.0/coco128.zip"


def fetch(url):
    print("Downloading", url)
    with urllib.request.urlopen(url, timeout=120) as r:
        return r.read()


model, data = ROOT / "models" / "yolox_tiny.onnx", ROOT / "data"
if not model.exists():
    content = fetch(MODEL_URL)
    model.parent.mkdir(exist_ok=True)
    model.write_bytes(content)
if not (data / "coco128" / "labels").exists():
    zipfile.ZipFile(io.BytesIO(fetch(DATA_URL))).extractall(data)
print("Ready. Now run: pytest")
