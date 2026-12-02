"""Extract aligned, web-sized previews from the checked-in final project archive."""

import base64
from io import BytesIO
import json
from pathlib import Path

from PIL import Image


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "Final_Project"
DESTINATION = ROOT / "dashboard/public/final-project"
V2_PAGE_IDS = (228, 51, 563, 501, 457, 285, 209, 1116, 178, 864)


def save_webp(image, path):
    image = image.convert("RGB")
    image.thumbnail((640, 640), Image.Resampling.LANCZOS)
    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, "WEBP", quality=87, method=5)


def crop_grid(image, expected_size, tile, x_positions, y_positions, rows, columns, directory):
    if image.size != expected_size:
        raise ValueError(f"{directory} source dimensions changed. Check the panel boundaries.")
    for page, top in zip(rows, y_positions, strict=True):
        for label, left in zip(columns, x_positions, strict=True):
            save_webp(image.crop((left, top, left + tile, top + tile)),
                      DESTINATION / directory / str(page) / f"{label}.webp")


def main():
    notebook = json.loads((SOURCE / "training_GAN.ipynb").read_text())
    cells = notebook["cells"]
    # The displayed prediction title is Experiment 6 even though the cell source says 8.
    saved_grid = base64.b64decode(cells[9]["outputs"][0]["data"]["image/png"], validate=True)
    with Image.open(BytesIO(saved_grid)) as grid:
        crop_grid(grid, (1460, 4990), 462, (10, 500, 990),
                  (round(32 + row * 498.5) for row in range(10)),
                  range(1, 11), ("input", "prediction", "reference"), "notebook")

    with Image.open(SOURCE / "Pretrained_V2/V2_comparison.png") as grid:
        crop_grid(grid, (2921, 9977), 923, (20, 1000, 1979),
                  (62 + row * 997 for row in range(10)),
                  V2_PAGE_IDS, ("input", "prediction", "reference"), "v2")

    with Image.open(SOURCE / "all_7_experiments_comparison.png") as grid:
        crop_grid(grid, (7131, 7978), 723,
                  (20, 816, 1612, 2409, 3205, 4001, 4797, 5593, 6389),
                  (63 + row * 797 for row in range(10)), V2_PAGE_IDS,
                  ("input", *(f"experiment-{i}" for i in range(1, 8)), "reference"), "experiments")

    for index, name in enumerate(("gan-loss", "pixel-loss")):
        output = base64.b64decode(cells[10]["outputs"][index]["data"]["image/png"], validate=True)
        (DESTINATION / f"{name}.png").write_bytes(output)
    manifest = DESTINATION.parent.parent / "lib/final-project-pages.json"
    manifest.write_text(json.dumps({"v2": V2_PAGE_IDS, "notebook": list(range(1, 11))}) + "\n")


if __name__ == "__main__":
    main()
