import hashlib
import io
import json
from pathlib import Path

REVISION = "a4f5be088cc1c47460f0bc07cafe8328e4ac8897"
TITLES = {
    "One Piece - Digital Colored Comics": ("train", 400),
    "Bleach - Digital Colored Comics": ("test", 878),
    "Naruto Full Color": ("train", 2474),
    "Death Note [Colored Edition]": ("train", 258),
    "Hunter X Hunter Full Color": ("train", 6141),
    "Shadows House - Digital Colored Comics": ("validation", 1769),
}


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def decode(value, mode):
    from PIL import Image
    if isinstance(value, dict):
        value = value.get("bytes")
    if not isinstance(value, bytes):
        raise ValueError("Expected embedded image bytes; external paths are not followed")
    with Image.open(io.BytesIO(value)) as im:
        im.load()
        return im.convert(mode)


def config(path):
    c = json.loads(Path(path).read_text())
    if c["architecture"] != "tinycnn-v1.00" or c["channels"] != [1, 16, 16, 3]:
        raise ValueError("Architecture changes require a new version")
    if c["kernel_size"] != 3 or not c["bias"]:
        raise ValueError("v1.00 requires 3x3 kernels and biases")
    if c["scaling"] != "zero_one" or c["precision"] != "fp32":
        raise ValueError("Only zero_one/FP32 implemented")
    if c["output_activation"] not in ("identity", "sigmoid"):
        raise ValueError("Unsupported output activation")
    if c["loss"] not in ("l1", "mse") or c["spatial_mode"] not in ("native", "crop"):
        raise ValueError("Unsupported loss/spatial mode")
    if c["dataset_revision"] != REVISION:
        raise ValueError("Dataset revision mismatch")
    for k in ("batch_size", "epochs", "shuffle_buffer", "logging_every_steps"):
        if c[k] < 1: raise ValueError(f"{k} must be positive")
    if c["workers"] < 0 or c["learning_rate"] <= 0:
        raise ValueError("Invalid loader/optimizer settings")
    if c["max_steps"] is not None and c["max_steps"] < 1:
        raise ValueError("max_steps must be null or positive")
    if len(c["crop_hw"]) != 2 or min(c["crop_hw"]) < 1:
        raise ValueError("Invalid crop dimensions")
    return c
