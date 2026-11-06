"""Prepare (or explicitly import) the archived RunPod C32 result. Never trains.

Default operation only writes a deterministic local bundle for review. Pass
--import to send it to localhost; --make-current additionally selects its model.
"""
from __future__ import annotations
import argparse
import copy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
EXPECTED_BEST_SHA256 = "0fb11802be4c4c8226247b79b066d380535518100ffcb41c8fcd8bd72e19085c"
DATASET = "MichaelP84/manga-colorization-dataset"


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def immutable(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != body:
            raise ValueError(f"Refusing to overwrite conflicting artifact: {path}")
    else:
        with path.open("xb") as stream:
            stream.write(body)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--evidence-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--dashboard-url", default="http://127.0.0.1:5173")
    parser.add_argument("--import", dest="do_import", action="store_true")
    parser.add_argument("--make-current", action="store_true")
    args = parser.parse_args()
    from manga_tracking.delivery import DashboardClient
    client = DashboardClient(args.dashboard_url)
    if not client.local:
        raise ValueError("Archived preview import is restricted to localhost")
    root, output = args.evidence_dir.resolve(), args.output_dir.resolve()
    run_dir = root / "run"
    load = lambda name: json.loads((run_dir / name).read_text())
    result, config, data, source, environment = [load(name + ".json") for name in
                                               ("result", "config", "data", "source", "environment")]
    checkpoint_file = run_dir / "best.pt"
    checkpoint_hash = digest(checkpoint_file)
    if checkpoint_hash != EXPECTED_BEST_SHA256:
        raise ValueError("best.pt SHA256 differs from the recorded RunPod checkpoint")
    import torch
    checkpoint = torch.load(checkpoint_file, map_location="cpu", weights_only=True)
    epochs = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]
    epochs = [row for row in epochs if row.get("kind") == "epoch"]
    if result["status"] != "complete" or [row["epoch"] for row in epochs] != list(range(1, result["completed_epoch"] + 1)):
        raise ValueError("Run is incomplete or epoch history is not consecutive")
    if any(row["step"] >= following["step"] for row, following in zip(epochs, epochs[1:])):
        raise ValueError("Optimizer steps must increase across epochs")
    for row in epochs:
        validation = row["validation"]
        if (validation["images"] != 1769 or validation["aggregation"] != "pixel weighted RGB"
                or validation["prediction_clipping"] or validation["target_range"] != [0, 1]
                or any(not math.isfinite(value) or value < 0 for value in
                       (row["train_loss"], validation["mae"], validation["mse"]))):
            raise ValueError("Unexpected validation scope or invalid recorded metrics")
    best = next(row for row in epochs if row["epoch"] == result["best_epoch"])
    if (checkpoint["epoch"] != result["best_epoch"] or checkpoint["step"] != best["step"]
            or checkpoint["manifest_sha256"] != data["manifest_sha256"]
            or checkpoint["config"] != config or checkpoint["code"] != source["code"]
            or not math.isclose(checkpoint["best_mae"], result["best_validation_mae"], abs_tol=1e-12)):
        raise ValueError("Checkpoint, result, configuration and provenance disagree")
    if config["channels"] != [1, 32, 32, 3] or config["loss"] != "l1" or config["output_activation"] != "identity":
        raise ValueError("Unexpected architecture/loss")
    if len(epochs) != result["completed_epoch"] or epochs[-1]["step"] != result["steps"]:
        raise ValueError("Incomplete epoch history")
    if not math.isclose(best["validation"]["mae"], result["best_validation_mae"], abs_tol=1e-12):
        raise ValueError("Best epoch validation does not match result")
    if best["validation"]["mae"] != min(row["validation"]["mae"] for row in epochs):
        raise ValueError("Selected checkpoint is not the recorded lowest validation MAE")

    # Verify archived source against hashes carried inside the actual checkpoint.
    source_paths = {}
    for name, expected in source["code"].items():
        matches = [p for p in root.rglob(name) if p.is_file() and "tinycnn_c" in str(p)]
        if not matches:
            matches = [p for p in root.rglob(name) if p.is_file()]
        if not matches or any(digest(p) != expected for p in matches):
            raise ValueError(f"Archived trainer source missing or hash mismatch: {name}")
        source_paths[name] = matches[0]
    panel_order_verified = False
    if "run.py" in source_paths:
        text = source_paths["run.py"].read_text()
        import re
        panel_order_verified = bool(
            re.search(r"panels\s*=\s*\[x\.expand\(3,\s*-1,\s*-1\),\s*prediction,\s*y\]", text)
            and re.search(r"torch\.cat\(panels,\s*dim=2\)", text)
        )
    if not panel_order_verified:
        raise ValueError("Cannot verify the archived input/prediction/target panel order")

    preview_file = run_dir / f"validation-{result['best_epoch']:03d}" / "previews.json"
    previews = json.loads(preview_file.read_text())
    # Accept the trainer's list or a small wrapper without guessing row identity.
    preview_rows = previews if isinstance(previews, list) else previews.get("previews", previews.get("samples"))
    if not isinstance(preview_rows, list) or len(preview_rows) != 6:
        raise ValueError("Expected six recorded best-epoch preview entries")
    panel_manifest_path = root / "panel-manifest.json"
    if not panel_manifest_path.is_file():
        raise ValueError("Require verified extracted panels and panel-manifest.json")
    panel_manifest = json.loads(panel_manifest_path.read_text())
    if len(panel_manifest) != 6:
        raise ValueError("Expected six panel extraction records")
    by_filename = {Path(item["file"]).name: item for item in panel_manifest}
    if len(by_filename) != 6 or len({row.get("id") for row in preview_rows}) != 6:
        raise ValueError("Preview identities must be unique")
    dataset_version = DATASET + "@" + config["dataset_revision"]
    split_version = "sha256:" + data["manifest_sha256"]
    checkpoint_ref = "sha256:" + checkpoint_hash
    samples, extraction = [], []
    from PIL import Image
    for index, row in enumerate(preview_rows):
        filename = Path(row.get("file", row.get("path", f"preview-{index:02d}.png"))).name
        panels = by_filename[filename]
        row_id = row.get("id", row.get("row_id", row.get("row_idx", row.get("index"))))
        if row_id is None:
            raise ValueError(f"Preview source row ID missing: {row}")
        title = row.get("title", "Shadows House")
        if "shadows" not in title.lower():
            raise ValueError("Expected Shadows House validation previews")
        if row.get("panels") != ["input", "prediction", "target"]:
            raise ValueError("Preview metadata panel order differs from trainer source")
        sample = dict(id=f"shadows-house-page-{index + 1:02d}", datasetVersion=dataset_version,
                      split="validation", checkpoint=checkpoint_ref)
        for label in ("input", "prediction", "target"):
            panel = panels["panels"][label]
            asset = (root / panel["file"]).resolve()
            if not asset.is_relative_to(root) or digest(asset) != panel["sha256"]:
                raise ValueError("Panel path or SHA256 mismatch")
            with Image.open(asset) as image:
                if list(image.size) != panel["size"]:
                    raise ValueError("Panel dimensions differ from extraction record")
            relative = Path("assets") / (panel["sha256"] + asset.suffix.lower())
            immutable(output / relative, asset.read_bytes())
            sample[label] = relative.as_posix()
        sample["notes"] = (f"Original validation row {row_id}; {title}; best epoch {result['best_epoch']}, "
            f"step {best['step']}. First six validation examples in trainer order, not random. "
            f"Original strip SHA256 {panels['source_sha256']}. "
            "Prediction display clipped to [0,1]. " + panels["panels"]["prediction"]["transform"])
        samples.append(sample)
        extraction.append({"row_id": row_id, "title": title, **panels})
    created = datetime.fromtimestamp(checkpoint_file.stat().st_mtime, timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    architecture = json.loads((Path(__file__).resolve().parents[1] / "architectures/cnn-3-bias-v1.json").read_text())
    architecture.pop("parentId", None)
    architecture.update(id="runpod-tinycnn-c-v1-00", name="RunPod C32 · real manga", createdAt=created,
        description="Completed RunPod RTX 4090 training: spatial 1→32→32→3 CNN, ReLU, biased convolutions, linear RGB output.",
        loss="L1 / absolute RGB error against aligned color targets",
        source="Archived tinycnn_c trainer; model.py SHA256 " + source["code"]["model.py"],
        coreML="Not converted or verified")
    for node in architecture["nodes"]:
        if node["id"] in ("conv1", "relu1", "conv2", "relu2"):
            node["shape"][2] = 32
        if node["id"] in ("conv2", "conv3"):
            node["inChannels"] = 32
        node["description"] = node.get("description", "").replace("16", "32").replace("MSE", "L1")
    note = ("Archived completed GPU run imported from original artifacts, not live synchronization or MLflow. "
        "Checkpoint is best epoch 7; history covers all 10 epochs, with epoch-averaged training L1 and "
        "full-validation MAE at actual optimizer steps; noisy batch points intentionally omitted. "
        "Validation metrics use unclipped predictions, pixel-weighted RGB aggregation over 1,769 pages. "
        "Six pictures are the original first six validation examples, not random samples. "
        "Images use the supplied extraction transforms; display predictions clipped to [0,1]. "
        "Dataset inputs are desaturated manga pages. createdAt preserves best.pt file mtime; duration is original GPU elapsed time.")
    history = [{"step": row["step"], "train": row["train_loss"], "validation": row["validation"]["mae"]} for row in epochs]
    metrics = [{"name": name, "value": best["validation"][key], "definition": definition,
                "split": "validation", "datasetVersion": dataset_version, "checkpoint": checkpoint_ref}
        for name, key, definition in [("Validation MAE", "mae", "Pixel-weighted absolute RGB error over 1,769 native validation images; [0,1] targets and unclipped predictions; best epoch 7."),
                                      ("Validation MSE", "mse", "Pixel-weighted squared RGB error over 1,769 native validation images; [0,1] targets and unclipped predictions; best epoch 7.")]]
    record = dict(runId="runpod-c-v1-00-training-001", architectureId=architecture["id"], createdAt=created,
        status="completed", datasetVersion=dataset_version, splitVersion=split_version, seed=config["seed"],
        imageSize="Native validation pages", cropSize="None — native-resolution training" if config["spatial_mode"] == "native" else "256×256 training crops",
        hyperparameters={"batch_size":config["batch_size"], "learning_rate":config["learning_rate"],
            "epochs":result["completed_epoch"], "optimizer_steps":result["steps"], "best_epoch":result["best_epoch"],
            "precision":config["precision"], "loss":"L1", "channels":"1→32→32→3"},
        hardware=environment["gpu"], durationSeconds=result["elapsed_seconds"], checkpoint=checkpoint_ref,
        source="Archived RunPod c-v1.00-training-001; source hashes recorded in extraction manifest",
        history=history, metrics=metrics, samples=samples, notes=note)
    identity = hashlib.sha256(canonical({"architecture":architecture, "run":record}).encode()).hexdigest()[:24]
    record["id"] = "runpod-c-v1-00-" + identity
    bundle = {"schemaVersion":1, "architectures":[architecture], "runs":[record]}
    if args.make_current:
        bundle["currentVersionId"] = architecture["id"]
    bundle_path = output / (record["id"] + ("-current" if args.make_current else "") + ".bundle.json")
    immutable(bundle_path, (json.dumps(bundle, indent=2, allow_nan=False) + "\n").encode())
    audit = {"checkpoint_sha256":checkpoint_hash, "checkpoint_epoch":checkpoint["epoch"],
        "checkpoint_step":checkpoint["step"], "source_code_hashes":source["code"],
        "panel_order_source_verified":panel_order_verified,
        "previews_metadata_sha256":digest(preview_file), "panel_manifest_sha256":digest(panel_manifest_path),
        "extraction":extraction, "bundle":bundle_path.name}
    immutable(output / (record["id"] + ".extraction.json"), (json.dumps(audit, indent=2) + "\n").encode())
    report = {"prepared":str(bundle_path), "runId":record["id"], "checkpoint":checkpoint_ref,
              "samples":len(samples), "best_epoch":result["best_epoch"], "imported":False}
    if args.do_import:
        report["import"] = client.import_directory(output)
        report["imported"] = True
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
