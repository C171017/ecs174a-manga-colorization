"""Convert a verified 64-bin RunPod archive into an immutable Manga Lab bundle."""

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import tarfile

from export_runpod_session import canonical, immutable, number

ARCHITECTURE_ID = "runpod-tinycnn-color-bins-64-v1"
PARENT_ID = "runpod-tinycnn-ca23b40f2578e3f9a918"
DATASET_REVISION = "a4f5be088cc1c47460f0bc07cafe8328e4ac8897"
BINS = 64
TRAIN_PAGES = 9255
VALIDATION_PAGES = 1769


def digest(body):
    return hashlib.sha256(body).hexdigest()


def architecture():
    nodes = [dict(id="input", label="Grayscale", type="input", shape=["H", "W", 1])]
    for index, (before, after) in enumerate(zip([1, 16, 16], [16, 16, BINS]), start=1):
        nodes.append(dict(id=f"conv{index}", label="Color-bin logits" if index == 3 else f"Convolution {index}",
                          type="conv", shape=["H", "W", after], kernel=3, stride=1, padding=1,
                          inChannels=before, bias=True))
        if index < 3:
            nodes.append(dict(id=f"relu{index}", label=f"ReLU {index}", type="relu",
                              shape=["H", "W", after], parameters=0))
    nodes.append(dict(id="output", label="Decoded RGB", type="output", shape=["H", "W", 3],
                      description="Combine the highest-scoring Lab chroma bin with input lightness, then convert to RGB."))
    edges = [{"from": left["id"], "to": right["id"], "kind": "flow"}
             for left, right in zip(nodes, nodes[1:])]
    return dict(id=ARCHITECTURE_ID, parentId=PARENT_ID, name="TinyCNN · Color-bin classification",
                createdAt="2026-11-28T00:00:00.000Z", status="implemented", receptiveField=7,
                description="The C16 baseline feature layers with a 64-logit chroma classifier at each pixel.",
                loss="Pixelwise cross-entropy over 64 Lab chroma bins", nodes=nodes,
                edges=[*edges, {"from": "input", "to": "output", "kind": "skip"}],
                source="Verified RunPod color-bin trainer and checkpoint", coreML=None)


def read_archive(path, receipt):
    if path.stat().st_size > 100_000_000:
        raise ValueError("Color-bin archive exceeds 100 MB")
    body = path.read_bytes()
    if digest(body) != receipt["sha256"]:
        raise ValueError("Archive does not match its persistent verification receipt")
    files = {}
    with tarfile.open(fileobj=io.BytesIO(body), mode="r:gz") as archive:
        for member in archive:
            if (not member.isfile() or member.name in files or member.size > 30_000_000
                    or len(files) >= 12 or sum(map(len, files.values())) + member.size > 100_000_000):
                raise ValueError("Unexpected or oversized color-bin archive member")
            with archive.extractfile(member) as stream:
                files[member.name] = stream.read()
            if member.name == "result.json":
                created_at = datetime.fromtimestamp(member.mtime, timezone.utc)
    sums = files.pop("SHA256SUMS").decode().splitlines()
    expected = dict(line.split("  ", 1)[::-1] for line in sums)
    if len(expected) != len(sums) or expected != {name: digest(data) for name, data in files.items()}:
        raise ValueError("Archive members do not match SHA256SUMS")
    return files, created_at.isoformat(timespec="milliseconds").replace("+00:00", "Z")


def render_samples(files, best, output, validation_ids, dataset, split, checkpoint):
    from PIL import Image

    folder = f"epoch-{best:02}"
    previews = json.loads(files[f"{folder}/previews.json"])
    labels = ["input", "prediction", "target"]
    ids = [item["id"] for item in previews]
    if (len(ids) != 6 or len(set(ids)) != 6 or not set(ids) <= validation_ids
            or [item["file"] for item in previews] != [f"preview-{i:02}.png" for i in range(6)]):
        raise ValueError("Expected six distinct held-out previews from the selected epoch")
    samples = []
    candidate_digest = digest(canonical(ids).encode())
    for item in previews:
        if item["panels"] != labels:
            raise ValueError("Unexpected source triptych panel order")
        source = item["id"]
        sample = dict(id="runpod-page-" + digest(source.encode())[:24], split="validation",
                      datasetVersion=dataset, checkpoint=checkpoint, preview=True,
                      notes=f"Original source {source}; selected epoch {best}. Display images resized from the archived triptych.")
        image_hashes = {}
        with Image.open(io.BytesIO(files[f"{folder}/{item['file']}"])) as strip:
            if strip.width != 3 * 1024 or strip.height != 1024:
                raise ValueError("Expected three aligned 1024 × 1024 panels")
            width = strip.width // 3
            for index, label in enumerate(labels):
                panel = strip.crop((index * width, 0, (index + 1) * width, strip.height)).convert("RGB")
                panel.thumbnail((512, 512), Image.Resampling.LANCZOS)
                stream = io.BytesIO()
                panel.save(stream, format="JPEG", quality=85, optimize=True)
                body = stream.getvalue()
                image_hashes[label] = digest(body)
                asset = Path("assets") / f"{image_hashes[label]}.jpg"
                immutable(output / asset, body)
                sample[label] = asset.as_posix()
        sample["provenance"] = dict(sourcePairId=source, step=best * TRAIN_PAGES, splitVersion=split,
                                    candidateDigest=candidate_digest, selectionSeed=42, imageSha256=image_hashes)
        samples.append(sample)
    return samples


def export_color_bin_session(archive, receipt, manifest, output, run_id):
    import torch

    if not re.fullmatch(r"[A-Za-z0-9_.-]{1,80}", run_id) or run_id in (".", ".."):
        raise ValueError("Invalid run ID")
    receipt = json.loads(receipt.read_text())
    files, created_at = read_archive(archive, receipt)
    config = json.loads(files["config.json"])
    result = json.loads(files["result.json"])
    metrics = [json.loads(line) for line in files["metrics.jsonl"].splitlines()]
    best = result["best_epoch"]
    completed = result["completed_epochs"]
    reason = result["stop_reason"]
    if (reason not in ("early_stopping", "epoch_cap") or not 7 <= completed <= 10
            or (reason == "epoch_cap" and completed != 10)
            or result["selected_checkpoint"] != "best.pt"
            or [row["epoch"] for row in metrics] != list(range(1, completed + 1))
            or (best, completed, reason) != (receipt["best_epoch"], receipt["completed_epochs"], receipt["stop_reason"])):
        raise ValueError("Incomplete or inconsistent run history")
    expected_config = dict(bins=BINS, warmup_epochs=3, patience=4, max_epochs=10, min_delta=0,
                           batch_size=1, selection_metric="validation_cross_entropy",
                           precision="bf16_amp", render="argmax_chroma_input_lightness")
    if any(config[key] != value for key, value in expected_config.items()):
        raise ValueError("Color-bin run has different training settings")
    keys = ("training_cross_entropy", "validation_cross_entropy", "validation_rgb_mae")
    best_row, patience = None, 0
    for row in metrics:
        for key in keys:
            number(row[key], key)
        if best_row is None or row["validation_cross_entropy"] < best_row["validation_cross_entropy"]:
            best_row, patience = row, 0
        elif row["epoch"] > 3:
            patience += 1
        if (row["best_epoch"] != best_row["epoch"] or row["epochs_without_improvement"] != patience
                or (patience >= 4 and row["epoch"] < completed)):
            raise ValueError("Per-epoch selection history conflicts with the stopping rules")
    lowest = min(metrics, key=lambda row: row["validation_cross_entropy"])
    cross_entropy = lowest["validation_cross_entropy"]
    if (best != lowest["epoch"] or cross_entropy != result["best_validation_cross_entropy"]
            or cross_entropy != receipt["validation_cross_entropy"]
            or (reason == "early_stopping") != (patience == 4)):
        raise ValueError("Selected checkpoint or stop reason conflicts with validation history")
    manifest_bytes = manifest.read_bytes()
    manifest_id = digest(manifest_bytes)
    split_definition = json.loads(manifest_bytes)
    validation_ids = {row["id"] for row in split_definition["rows"]
                      if row["usable"] and row["split"] == "validation"
                      and row["title"] == "Shadows House - Digital Colored Comics"}
    if (manifest_id != config["manifest_sha256"] or split_definition["revision"] != DATASET_REVISION
            or split_definition["status"] != "ready" or split_definition.get("fixture")
            or len(validation_ids) != VALIDATION_PAGES):
        raise ValueError("Archive does not use the pinned validation split")
    checkpoint = torch.load(io.BytesIO(files["best.pt"]), map_location="cpu", weights_only=True)
    shapes = {"0.weight": (16, 1, 3, 3), "0.bias": (16,), "2.weight": (16, 16, 3, 3),
              "2.bias": (16,), "4.weight": (BINS, 16, 3, 3), "4.bias": (BINS,)}
    palette = checkpoint["palette_ab"]
    weights = checkpoint["model"]
    if (checkpoint["epoch"] != best or checkpoint["validation_cross_entropy"] != cross_entropy
            or checkpoint["manifest_sha256"] != manifest_id or tuple(palette.shape) != (BINS, 2)
            or not torch.equal(palette, torch.tensor(config["palette_ab"])) or not torch.isfinite(palette).all()
            or {key: tuple(tensor.shape) for key, tensor in weights.items()} != shapes
            or not all(torch.isfinite(tensor).all() for tensor in weights.values())):
        raise ValueError("Checkpoint metadata, palette or weight topology does not match the run")
    dataset = "MichaelP84/manga-colorization-dataset@" + DATASET_REVISION
    split = "sha256:" + manifest_id
    checkpoint_ref = "sha256:" + digest(files["best.pt"])
    samples = render_samples(files, best, output, validation_ids, dataset, split, checkpoint_ref)
    record = dict(id=f"{run_id}-{digest(files['best.pt'])[:12]}", runId=run_id,
                  architectureId=ARCHITECTURE_ID, createdAt=created_at, status="completed",
                  datasetVersion=dataset, splitVersion=split, checkpoint=checkpoint_ref, seed=42,
                  imageSize="1024 × 1024", hardware=str(config["environment"]["gpu"]),
                  source=f"Verified RunPod archive SHA-256 {receipt['sha256']}",
                  hyperparameters={**expected_config, "optimizer": "Adam", "learning_rate": 0.001,
                                   "history_axis": "epoch", "loss": "cross_entropy",
                                   "completed_epochs": completed, "best_epoch": best,
                                   "optimizer_steps": completed * TRAIN_PAGES, "stop_reason": reason},
                  history=[dict(step=row["epoch"], train=row["training_cross_entropy"],
                                validation=row["validation_cross_entropy"]) for row in metrics],
                  metrics=[dict(name=name, definition=definition, value=lowest[key], split="validation",
                                datasetVersion=dataset, checkpoint=checkpoint_ref)
                           for name, definition, key in [
                               ("Validation cross-entropy", "Pixel-weighted cross-entropy over 1,769 held-out Shadows House pages.",
                                "validation_cross_entropy"),
                               ("Validation RGB MAE", "Pixel-weighted RGB absolute error after argmax chroma decoding and clipping to [0,1].",
                                "validation_rgb_mae")]],
                  samples=samples, notes="Complete RunPod result. Epoch-averaged cross-entropy history. Previews and metrics use the selected checkpoint.")
    bundle = output / f"{record['id']}.bundle.json"
    immutable(bundle, (json.dumps(dict(schemaVersion=1, architectures=[architecture()], runs=[record]),
                                  indent=2, allow_nan=False) + "\n").encode())
    return bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive", "receipt", "manifest", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()
    print(export_color_bin_session(args.archive, args.receipt, args.manifest, args.output, args.run_id))


if __name__ == "__main__":
    main()
