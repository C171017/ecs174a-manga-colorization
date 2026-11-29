"""Fine-tune two copies of the archived MobileNetV3 generator on matched pages."""

import argparse
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import tarfile
import time

from .common import REVISION, digest, save_json

PARENT = "unet-mobilenetv3-large-v1"
CONTROL = PARENT + "-l1-ft-v1"
TREATMENT = PARENT + "-patchgan-v1"
ARMS = (("l1", CONTROL), ("l1+patchgan", TREATMENT))
START_SHA256 = "040fbb9fe48fd1631e624ef4761491b42dfe8ddec2db5184a4bf40faf7457456"
SPLIT_SHA256 = "9f9148a5c64b0e2131a04595e592bd8f0def8868cbbc9ec273912553e7eea7be"
TRAIN_PAGES, VALIDATION_PAGES, EPOCHS = 9255, 1769, 5


def validate_launch(config, out, deadline):
    if not math.isfinite(deadline) or deadline <= time.time():
        raise ValueError("A future absolute deadline is required")
    volume = Path(config["volume_root"]).resolve(strict=True)
    mountinfo = Path("/proc/self/mountinfo")
    if not mountinfo.is_file():
        raise ValueError("The RunPod volume mount must be verifiable on Linux")
    mount_paths = {Path(re.sub(r"\\([0-7]{3})", lambda m: chr(int(m[1], 8)), line.split()[4]))
                   for line in mountinfo.read_text().splitlines()}
    if volume == Path("/") or volume not in mount_paths or not os.access(volume, os.W_OK):
        raise ValueError("Point volume_root at the writable persistent volume mount")
    paths = [out.resolve(), *(Path(config[key]).resolve(strict=True)
                              for key in ("dataset_root", "manifest", "initial_checkpoint"))]
    if not all(path.is_relative_to(volume) for path in paths):
        raise ValueError("Output, dataset, split manifest and checkpoint must be on the verified volume")


def epoch_rows(directory):
    with (directory / "metrics.jsonl").open() as file:
        return [row for line in file if (row := json.loads(line))["kind"] == "epoch"]


def verify_matched_orders(control, treatment):
    def trace(rows):
        return [(row["epoch"], row["step"], row["train_order_sha256"], row["validation_order_sha256"])
                for row in rows]

    expected = [(index, index * TRAIN_PAGES) for index in range(1, EPOCHS + 1)]
    left, right = trace(control), trace(treatment)
    if left != right or [row[:2] for row in left] != expected:
        raise ValueError("Both arms must finish all epochs in the same training and validation page order")


def archive_comparison(directory):
    archive = directory.parent / (directory.name + ".tar")
    temporary = archive.with_suffix(".tar.tmp")
    with tarfile.open(temporary, "x") as writer:
        writer.add(directory, arcname=directory.name)
    checksum = digest(temporary)
    temporary.rename(archive)
    if digest(archive) != checksum:
        raise OSError("Archive failed persistent-volume readback")
    save_json(archive.with_suffix(".verified.json"), {"sha256": checksum, "bytes": archive.stat().st_size})


def run_comparison(config, out, deadline):
    import torch
    from .patchgan import ADVERSARIAL_WEIGHT, DISCRIMINATOR_LR
    from .train import run, verify_dataset

    validate_launch(config, out, deadline)
    checkpoint_path = Path(config["initial_checkpoint"])
    if digest(checkpoint_path) != START_SHA256:
        raise ValueError("Initial checkpoint differs from the archived MobileNetV3 epoch-4 checkpoint")
    initial = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if (initial["config"]["architecture"] != PARENT or initial["epoch"] != 4
            or initial["step"] != 37020 or initial["config"]["manifest_sha256"] != SPLIT_SHA256):
        raise ValueError("Incorrect MobileNetV3 checkpoint metadata")

    recipe = dict(architecture=PARENT, dataset_root=config["dataset_root"], manifest=config["manifest"],
                  initial_checkpoint_sha256=START_SHA256, dataset_revision=REVISION, manifest_sha256=SPLIT_SHA256,
                  epochs=EPOCHS, batch_size=1, workers=2, seed=42, spatial_mode="native", precision="bf16",
                  encoder_lr=0.00001, decoder_lr=0.0001, weight_decay=0.0001, gpu_model=config["gpu_model"])
    out.mkdir(parents=True, exist_ok=False)
    save_json(out / "comparison.json", recipe)
    save_json(out / "source.json", {q.name: digest(q) for q in Path(__file__).parent.glob("*.py")})
    verify_dataset(recipe, deadline)
    manifest = json.loads(Path(recipe["manifest"]).read_text())
    counts = [sum(row["usable"] and row["split"] == split for row in manifest["rows"])
              for split in ("train", "validation")]
    if counts != [TRAIN_PAGES, VALIDATION_PAGES]:
        raise ValueError("Unexpected matched split sizes")

    for loss, arm in ARMS:
        if time.time() >= deadline:
            raise TimeoutError("Deadline before starting " + arm)
        directory = out / arm
        directory.mkdir()
        arm_config = dict(recipe, loss=loss, adversarial_weight=ADVERSARIAL_WEIGHT if loss != "l1" else 0,
                          discriminator_lr=DISCRIMINATOR_LR if loss != "l1" else None)
        save_json(directory / "config.json", arm_config)
        run(arm_config, directory, deadline, initial_state=initial["model"])
        result = json.loads((directory / "result.json").read_text())
        if result["status"] != "complete" or result["completed_epoch"] != EPOCHS:
            raise RuntimeError("Fixed-budget comparison incomplete: " + arm)
    verify_matched_orders(*(epoch_rows(out / arm) for _, arm in ARMS))
    save_json(out / "result.json", {"status": "complete", "epochs_per_arm": EPOCHS,
                                   "finished_at": datetime.now(timezone.utc).isoformat()})
    archive_comparison(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--deadline", required=True, type=float)
    args = parser.parse_args()
    run_comparison(json.loads(args.config.read_text()), args.out, args.deadline)


if __name__ == "__main__":
    main()
