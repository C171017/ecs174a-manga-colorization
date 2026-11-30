"""Export both completed, update-matched MobileNetV3 arms for Manga Lab."""

import argparse
import hashlib
import io
import json
from pathlib import Path
import tarfile

from PIL import Image
import torch

from scripts.export_runpod_session import immutable, number
from unet_training.common import REVISION, digest
from unet_training.compare_patchgan import (
    ARMS, EPOCHS, PARENT, SPLIT_SHA256, START_SHA256, TREATMENT, VALIDATION_PAGES,
    epoch_rows, verify_matched_orders,
)
from unet_training.patchgan import PatchGAN

DATASET = "MichaelP84/manga-colorization-dataset@" + REVISION
SPLIT = "sha256:" + SPLIT_SHA256
PANELS = ["input", "prediction", "target"]


def architecture_for(parent, loss, arm):
    architecture = {key: value for key, value in parent.items() if not key.startswith("_")}
    suffix = "L1 + PatchGAN" if arm == TREATMENT else "L1 fine-tune"
    architecture.update(id=arm, parentId=PARENT, name="MobileNetV3 U-Net · " + suffix,
                        status="implemented", loss=loss, coreML=None,
                        source="Paired MobileNetV3 experiment; archived epoch-4 generator initialization",
                        description="MobileNetV3-Large U-Net fine-tuned from the archived generator checkpoint.")
    if arm == TREATMENT:
        discriminator = dict(id="patchgan", label="PatchGAN · training only", type="output",
                             shape=["floor(H/8)−2", "floor(W/8)−2", 1], position=[6, -7.5],
                             parameters=sum(p.numel() for p in PatchGAN().parameters()),
                             description="Scores grayscale and RGB pairs with a 70×70 convolutional receptive field. Used only during training.")
        architecture["nodes"] = [*architecture["nodes"], discriminator]
        architecture["edges"] = [*architecture["edges"], {"from": "gray", "to": "patchgan", "kind": "skip"},
                                 {"from": "rgb", "to": "patchgan", "kind": "flow"}]
    return architecture


def export_samples(directory, output, checkpoint, step, validation_ids, *, epoch=None):
    previews = directory / f"validation-{epoch or EPOCHS:03d}"
    records = json.loads((previews / "previews.json").read_text())
    ids = [record["id"] for record in records]
    if len(ids) != 6 or len(set(ids)) != 6 or not set(ids) <= validation_ids:
        raise ValueError("Expected six distinct held-out epoch previews")
    candidate = hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()
    samples = []
    epoch_suffix = f"-epoch-{epoch:02d}" if epoch is not None else ""
    for index, record in enumerate(records):
        name = f"preview-{index:02}.png"
        if record["panels"] != PANELS or record["file"] != name:
            raise ValueError("Invalid triptych order or filename")
        sample = dict(id="runpod-page-" + hashlib.sha256(ids[index].encode()).hexdigest()[:24] + epoch_suffix,
                      datasetVersion=DATASET, split="validation", checkpoint=checkpoint, preview=True)
        hashes = {}
        with Image.open(previews / name) as strip:
            if strip.size != (3072, 1024):
                raise ValueError("Expected three aligned native-resolution preview panels")
            for position, label in enumerate(PANELS):
                panel = strip.crop((position * 1024, 0, (position + 1) * 1024, 1024)).convert("RGB")
                panel.thumbnail((512, 512), Image.Resampling.LANCZOS)
                buffer = io.BytesIO()
                panel.save(buffer, "JPEG", quality=85, optimize=True)
                body = buffer.getvalue()
                hashes[label] = hashlib.sha256(body).hexdigest()
                asset = Path("assets") / (hashes[label] + ".jpg")
                immutable(output / asset, body)
                sample[label] = asset.as_posix()
        sample["provenance"] = dict(sourcePairId=ids[index], step=step, splitVersion=SPLIT,
                                    candidateDigest=candidate, selectionSeed=42, imageSha256=hashes)
        samples.append(sample)
    return samples


def export_comparison(directory, manifest, parent_json, output):
    archive = directory.parent / (directory.name + ".tar")
    receipt = json.loads(archive.with_suffix(".verified.json").read_text())
    if digest(archive) != receipt["sha256"] or archive.stat().st_size != receipt["bytes"]:
        raise ValueError("Comparison archive does not match the verified volume copy")
    with tarfile.open(archive) as reader:
        for member in reader.getmembers():
            local = (directory.parent / member.name).resolve()
            if member.isdir():
                continue
            if not member.isfile() or not local.is_relative_to(directory.resolve()):
                raise ValueError("Unexpected comparison archive member")
            with reader.extractfile(member) as source:
                if hashlib.file_digest(source, "sha256").hexdigest() != digest(local):
                    raise ValueError("Extracted comparison differs from verified archive: " + member.name)
    record = json.loads((directory / "result.json").read_text())
    recipe = json.loads((directory / "comparison.json").read_text())
    if (record["status"] != "complete" or record["epochs_per_arm"] != EPOCHS
            or recipe["initial_checkpoint_sha256"] != START_SHA256 or recipe["manifest_sha256"] != SPLIT_SHA256
            or digest(manifest) != SPLIT_SHA256):
        raise ValueError("Expected a completed comparison with the pinned checkpoint and split")
    validation_ids = {row["id"] for row in json.loads(manifest.read_text())["rows"]
                      if row["usable"] and row["split"] == "validation"}
    if len(validation_ids) != VALIDATION_PAGES:
        raise ValueError("Unexpected validation manifest")
    parents = json.loads(parent_json.read_text())["architectures"]
    parent = next(architecture for architecture in parents if architecture["id"] == PARENT)
    histories = [epoch_rows(directory / arm) for _, arm in ARMS]
    verify_matched_orders(*histories)
    architectures, runs = [], []
    for (loss, arm), rows in zip(ARMS, histories, strict=True):
        root = directory / arm
        result = json.loads((root / "result.json").read_text())
        config = json.loads((root / "config.json").read_text())
        environment = json.loads((root / "environment.json").read_text())
        final = rows[-1]
        checkpoint_path = root / "latest.pt"
        checkpoint_hash = digest(checkpoint_path)
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        if (result["status"] != "complete" or result["selected_checkpoint"] != "latest.pt"
                or result["completed_epoch"] != EPOCHS or result["steps"] != final["step"]
                or config["loss"] != loss or any(config.get(key) != value for key, value in recipe.items())
                or checkpoint["config"] != config or checkpoint["epoch"] != EPOCHS
                or checkpoint["step"] != final["step"] or ("discriminator" in checkpoint) != (arm == TREATMENT)
                or any(row["validation"]["images"] != VALIDATION_PAGES for row in rows)):
            raise ValueError("Checkpoint or recorded training does not match the paired recipe")
        checkpoint_ref = "sha256:" + checkpoint_hash
        run_id = arm + "-" + checkpoint_hash[:12]
        samples = export_samples(root, output, checkpoint_ref, final["step"], validation_ids)
        metrics = [dict(name=name, value=number(final["validation"][key], key), split="validation",
                        definition=definition, datasetVersion=DATASET, checkpoint=checkpoint_ref)
                   for name, key, definition in (
                       ("Validation MAE", "mae", "Recorded full-validation pixel-weighted RGB error over 1769 images; target range [0,1], predictions unclipped."),
                       ("Validation MSE", "mse", "Pixel-weighted squared RGB error, predictions unclipped."),
                       ("Validation MAE on colorful pixels", "colorful_mae", "RGB MAE where the target channel range is at least 32/255, predictions unclipped."),
                   )]
        runs.append(dict(id=run_id, runId=run_id, architectureId=arm, createdAt=record["finished_at"].replace("+00:00", "Z"),
                         status="completed", datasetVersion=DATASET, splitVersion=SPLIT, seed=42,
                         imageSize="1024 × 1024", hardware=environment["gpu"], checkpoint=checkpoint_ref,
                         durationSeconds=number(result["elapsed_seconds"], "duration"),
                         source="Matched MobileNetV3 fine-tune comparison",
                         hyperparameters={**{key: config[key] for key in ("epochs", "batch_size", "precision", "loss",
                             "encoder_lr", "decoder_lr", "adversarial_weight", "discriminator_lr", "initial_checkpoint_sha256")},
                             "optimizer_steps": final["step"]}, metrics=metrics,
                         history=[dict(step=row["step"], train=number(row["train_loss"], "training L1"),
                                       validation=number(row["validation"]["mae"], "validation MAE")) for row in rows],
                         samples=samples, notes="Final fixed-budget checkpoint. Both curves show RGB L1 / MAE. Previews use the same six validation pages."))
        architectures.append(architecture_for(parent, loss, arm))
    if [(s["id"], s["input"], s["target"]) for s in runs[0]["samples"]] != [
            (s["id"], s["input"], s["target"]) for s in runs[1]["samples"]]:
        raise ValueError("The two arms do not show the same inputs and reference images")
    fingerprint = hashlib.sha256("\n".join(run["id"] for run in runs).encode()).hexdigest()[:16]
    target = output / ("mobilenetv3-patchgan-" + fingerprint + ".bundle.json")
    immutable(target, (json.dumps(dict(schemaVersion=1, architectures=architectures, runs=runs),
                                  indent=2, allow_nan=False) + "\n").encode())
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("directory", "manifest", "parent-json", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    print(export_comparison(args.directory, args.manifest, args.parent_json, args.output))


if __name__ == "__main__":
    main()
