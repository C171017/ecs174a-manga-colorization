"""Export an existing completed RunPod session; no training, network or import.

Requires the original best checkpoint, metadata, epoch logs and its validation
triptychs. Images are faithfully separated then resized to a 512px longest edge
and JPEG encoded for small automatic transfers. Numeric metrics stay original.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import re


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def immutable(path, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        if path.read_bytes() != body:
            raise ValueError(f"Conflicting immutable export: {path}")
    else:
        with path.open("xb") as stream:
            stream.write(body)


def number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        raise ValueError(f"Invalid nonnegative {label}")
    return value


def reject_synthetic(value):
    """Reject explicit synthetic/test provenance, not incidental prose substrings."""
    if isinstance(value, dict):
        for key, item in value.items():
            if key.lower() in ("synthetic", "is_synthetic", "test_only", "fixture") and item:
                raise ValueError("Synthetic fixtures cannot export as training sessions")
            if key.lower() in ("kind", "dataset_id", "dataset", "source_kind", "mode") and isinstance(item, str):
                if re.search(r"synthetic|fixture|integration[-_ ]?test", item, re.I):
                    raise ValueError("Synthetic/test provenance is not a real training session")
            reject_synthetic(item)
    elif isinstance(value, list):
        for item in value:
            reject_synthetic(item)


def architecture_for(config, created_at):
    hidden = config.get("hidden_activation", config.get("activation", "relu"))
    if hidden not in ("relu", "leaky_relu"):
        raise ValueError("Unsupported hidden activation")
    slope=config.get("negative_slope",0.01)
    if hidden=="leaky_relu" and (isinstance(slope,bool) or not isinstance(slope,(int,float)) or not math.isfinite(slope) or not 0<=slope<=1):
        raise ValueError("Invalid LeakyReLU slope")
    channels = config.get("channels")
    kernel = config.get("kernel_size")
    activation = config.get("output_activation")
    bias = config.get("bias")
    if (not isinstance(channels, list) or len(channels) != 4 or channels[0] != 1 or channels[-1] != 3
            or any(isinstance(c, bool) or not isinstance(c, int) or not 1 <= c <= 65536 for c in channels)
            or kernel not in (3, 5) or activation not in ("identity", "sigmoid") or not isinstance(bias, bool)):
        raise ValueError("Unsupported tinyCNN topology")
    if config.get("stride", 1) != 1 or config.get("padding", kernel // 2) != kernel // 2:
        raise ValueError("Only spatially preserving stride-one convolutions are supported")
    topology = {"channels": channels, "kernel": kernel, "bias": bias, "output_activation": activation}
    if hidden=="leaky_relu":topology.update(hidden_activation=hidden,negative_slope=slope)
    identity = hashlib.sha256(canonical(topology).encode()).hexdigest()[:20]
    nodes = [dict(id="input", label="Grayscale", type="input", shape=["H", "W", 1])]
    previous = "input"
    edges = []
    for index in range(3):
        node_id = f"conv{index+1}"
        nodes.append(dict(id=node_id, label=f"Convolution {index+1}", type="conv",
            shape=["H", "W", channels[index+1]], kernel=kernel, stride=1,
            padding=kernel//2, inChannels=channels[index], bias=bias))
        edges.append(dict(from_=previous, to=node_id, kind="flow"))
        previous = node_id
        if index < 2:
            node_id = f"relu{index+1}"
            nodes.append(dict(id=node_id, label="ReLU", type="relu", shape=["H", "W", channels[index+1]], parameters=0))
            if hidden=="leaky_relu":nodes[-1].update(label="LeakyReLU",type="other",description=f"Negative slope {slope}")
            edges.append(dict(from_=previous, to=node_id, kind="flow"))
            previous = node_id
    if activation == "sigmoid":
        nodes.append(dict(id="sigmoid", label="Sigmoid", type="other", shape=["H", "W", 3], parameters=0,
                          description="Maps final logits to [0,1] RGB."))
        edges.append(dict(from_=previous, to="sigmoid", kind="flow"))
        previous = "sigmoid"
    nodes.append(dict(id="output", label="RGB prediction", type="output", shape=["H", "W", 3]))
    edges.append(dict(from_=previous, to="output", kind="flow"))
    for edge in edges:
        edge["from"] = edge.pop("from_")
    widths = str(channels[1]) if channels[1] == channels[2] else f"{channels[1]}/{channels[2]}"
    loss = config.get("loss", "unknown")
    return dict(id="runpod-tinycnn-" + identity, name=f"RunPod · {kernel}×{kernel} · C{widths} · {activation}" + (" · LeakyReLU" if hidden=="leaky_relu" else ""),
        createdAt=created_at, status="implemented", description=f"Recorded RunPod tinyCNN: {'→'.join(map(str,channels))}; two {"ReLU" if hidden=="relu" else "LeakyReLU"} layers and {activation} RGB output.",
        loss={"l1":"L1 / absolute RGB error", "mse":"Mean squared RGB error", "l2":"Mean squared RGB error"}.get(loss, str(loss)),
        receptiveField=1 + 3*(kernel-1), nodes=nodes, edges=edges,
        source="Archived RunPod trainer and checkpoint metadata; topology verified against weight shapes",
        coreML="Not converted or verified")


def verify_weights(checkpoint, config):
    import torch
    weights = checkpoint.get("model", checkpoint.get("model_state_dict"))
    if not isinstance(weights, dict):
        raise ValueError("Missing model state dictionary")
    conv = [tensor for tensor in weights.values() if isinstance(tensor, torch.Tensor) and tensor.ndim == 4]
    channels, kernel = config["channels"], config["kernel_size"]
    expected = [(channels[i+1], channels[i], kernel, kernel) for i in range(3)]
    if [tuple(t.shape) for t in conv] != expected or any(not torch.isfinite(t).all() for t in weights.values() if isinstance(t, torch.Tensor)):
        raise ValueError("Checkpoint weight topology/values do not match configuration")
    biases = [t for key, t in weights.items() if key.endswith("bias")]
    if [tuple(t.shape) for t in biases] != ([(c,) for c in channels[1:]] if config["bias"] else []):
        raise ValueError("Checkpoint biases do not match configuration")


def export_session(run_dir, output_dir, *, make_current=False):
    from PIL import Image
    import torch
    root, output = Path(run_dir).resolve(), Path(output_dir).resolve()
    names = ("result", "config", "data", "source", "environment")
    metadata = {name: json.loads((root / (name + ".json")).read_text()) for name in names}
    result, config, data, source, environment = [metadata[name] for name in names]
    reject_synthetic(metadata)
    if result.get("status") != "complete":
        raise ValueError("Only complete sessions may export")
    revision = config.get("dataset_revision")
    if not isinstance(revision, str) or not re.fullmatch(r"[a-fA-F0-9]{40}", revision):
        raise ValueError("A pinned dataset revision is required")
    manifest_hash = data.get("manifest_sha256")
    if not isinstance(manifest_hash, str) or not re.fullmatch(r"[a-f0-9]{64}", manifest_hash):
        raise ValueError("A split manifest SHA256 is required")
    best_file = root / "best.pt"
    checkpoint_hash = sha256(best_file)
    checkpoint = torch.load(best_file, map_location="cpu", weights_only=True)
    if (checkpoint.get("config") != config or checkpoint.get("manifest_sha256") != manifest_hash
            or checkpoint.get("code") != source.get("code") or not source.get("code")):
        raise ValueError("Checkpoint metadata conflicts with archived config/split/source")
    architecture = architecture_for(config, "1970-01-01T00:00:00.000Z")
    verify_weights(checkpoint, config)
    rows = [json.loads(line) for line in (root / "metrics.jsonl").read_text().splitlines() if line.strip()]
    epochs = [row for row in rows if row.get("kind") == "epoch"]
    if (not epochs or len(epochs) != result.get("completed_epoch")
            or [r["epoch"] for r in epochs] != list(range(1, len(epochs)+1))
            or any(a["step"] >= b["step"] for a,b in zip(epochs, epochs[1:]))
            or epochs[-1]["step"] != result.get("steps")):
        raise ValueError("Incomplete or inconsistent completed epoch history")
    matches = [row for row in epochs if row["epoch"] == result.get("best_epoch")]
    if len(matches) != 1:
        raise ValueError("Best epoch absent from history")
    best = matches[0]
    if (checkpoint.get("epoch") != best["epoch"] or checkpoint.get("step") != best["step"]
            or not math.isclose(checkpoint["best_mae"], best["validation"]["mae"], abs_tol=1e-12)
            or not math.isclose(result["best_validation_mae"], best["validation"]["mae"], abs_tol=1e-12)):
        raise ValueError("Best checkpoint epoch/step/MAE conflicts with recorded metrics")
    for row in epochs:
        number(row["step"], "optimizer step")
        number(row["train_loss"], "training loss")
        for key in ("mae", "mse"):
            number(row["validation"][key], key)
    number(result["elapsed_seconds"], "duration")
    preview_dir = root / f"validation-{best['epoch']:03d}"
    previews = json.loads((preview_dir / "previews.json").read_text())
    if not isinstance(previews, list) or not 1 <= len(previews) <= 100:
        raise ValueError("Require 1–100 original best-epoch preview records")
    if len({row.get("id") for row in previews}) != len(previews):
        raise ValueError("Duplicate preview IDs")
    dataset_id = config.get("dataset_id", data.get("dataset_id", "MichaelP84/manga-colorization-dataset"))
    dataset_version = dataset_id + "@" + revision
    split_version, checkpoint_ref = "sha256:" + manifest_hash, "sha256:" + checkpoint_hash
    samples, extracted = [], []
    collection=json.loads((root/"collection-status.json").read_text()) if (root/"collection-status.json").exists() else {}
    transport = {r["display_file"]:r for r in json.loads((root/"transport.json").read_text())} if (root/"transport.json").exists() else {}
    for row in previews:
        if not isinstance(row.get("id"), str) or not row["id"] or row.get("panels") != ["input", "prediction", "target"]:
            raise ValueError("Preview requires source ID and explicit input/prediction/target ordering")
        relative = Path(row["file"])
        strip_path = (preview_dir / relative).resolve()
        if relative.is_absolute() or not strip_path.is_relative_to(preview_dir):
            raise ValueError("Preview path escapes validation directory")
        strip_hash = sha256(strip_path)
        if transport and (relative.name not in transport or transport[relative.name]["display_sha256"] != strip_hash):
            raise ValueError("Transport image hash mismatch")
        sample = dict(id="runpod-page-" + hashlib.sha256(row["id"].encode()).hexdigest()[:24],
            datasetVersion=dataset_version, split="validation", checkpoint=checkpoint_ref,
            notes=f"Original source {row['id']}; best epoch {best['epoch']}, step {best['step']}. Original trainer-selected validation example, not randomly sampled. Display: exact horizontal third, max 512px, JPEG quality 85; original prediction clipping retained.")
        extraction = {"source_id":row["id"], "source_file":relative.as_posix(), "source_sha256":strip_hash, "panels":{}}
        with Image.open(strip_path) as strip:
            if strip.width % 3 or strip.width < 3:
                raise ValueError("Triptych width must divide into three exact equal panels")
            extraction["source_size"] = list(strip.size)
            width = strip.width // 3
            for i, label in enumerate(row["panels"]):
                panel = strip.crop((i*width, 0, (i+1)*width, strip.height)).convert("RGB")
                panel.thumbnail((512, 512), Image.Resampling.LANCZOS)
                buffer = io.BytesIO()
                panel.save(buffer, format="JPEG", quality=85, optimize=True)
                body = buffer.getvalue()
                panel_hash = hashlib.sha256(body).hexdigest()
                asset = Path("assets") / (panel_hash + ".jpg")
                immutable(output / asset, body)
                sample[label] = asset.as_posix()
                extraction["panels"][label] = {"file":asset.as_posix(), "sha256":panel_hash,
                    "size":list(panel.size), "transform":"exact horizontal third; longest edge at most 512px; JPEG quality 85 optimize; no color adjustments"}
        samples.append(sample)
        if transport: extraction["transport"] = transport[relative.name]
        extracted.append(extraction)
    # Topology records have a canonical timestamp, preventing immutable architecture
    # conflicts when subsequent sessions use the same topology. Runs retain mtime.
    created = datetime.fromtimestamp(best_file.stat().st_mtime, timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")
    count = best["validation"].get("images")
    definition = f"Recorded full-validation pixel-weighted RGB error over {count if count is not None else 'the recorded validation set'} images; target range [0,1], predictions unclipped."
    if best["validation"].get("prediction_clipping") is not False:
        definition = "Recorded validation RGB error; aggregation and clipping: " + canonical(best["validation"])
    loss = config.get("loss", "unknown")
    record = dict(runId="runpod-" + checkpoint_hash[:24], architectureId=architecture["id"], createdAt=created,
        status="completed", datasetVersion=dataset_version, splitVersion=split_version, seed=config.get("seed"),
        imageSize=str(config.get("spatial_mode", "recorded native geometry")),
        cropSize=None if config.get("spatial_mode")=="native" else "×".join(map(str, config.get("crop_hw", []))) or None,
        hyperparameters={"batch_size":config.get("batch_size"), "learning_rate":config.get("learning_rate"),
            "loss":loss, "precision":config.get("precision"), "completed_epochs":result["completed_epoch"],
            "best_epoch":best["epoch"], "optimizer_steps":result["steps"]},
        hardware=str(environment.get("gpu", environment.get("platform", "Recorded RunPod environment"))),
        durationSeconds=result["elapsed_seconds"], checkpoint=checkpoint_ref,
        source="Original RunPod trainer archive; source code hashes " + canonical(source["code"]),
        history=[{"step":r["step"], "train":r["train_loss"], "validation":r["validation"]["mse" if loss in ("mse", "l2") else "mae"]} for r in epochs],
        metrics=[dict(name="Validation " + key.upper(), value=best["validation"][key], definition=definition,
            split="validation", datasetVersion=dataset_version, checkpoint=checkpoint_ref) for key in ("mae", "mse")],
        samples=samples, notes=f"Completed archived RunPod training session; no local training or new inference. Best-checkpoint previews and metrics; history contains epoch-averaged train {loss} and validation MAE at actual optimizer steps, omitting batch-level points. Duration is original training elapsed time; createdAt is checkpoint mtime. Validation example selection is original trainer order, not random. Display images resized/compressed; metrics retain recorded precision. Not a live MLflow run.")
    record["hyperparameters"].update(preview_available=len(samples),preview_requested=collection.get("requested",len(samples)),stop_reason=result.get("stop_reason"), best_step=best["step"], hidden_activation=config.get("hidden_activation", "relu"))
    if config.get("hidden_activation")=="leaky_relu":record["hyperparameters"]["negative_slope"]=config["negative_slope"]
    if collection.get("missing"):
        record["notes"] += f" Only {len(samples)} of {collection['requested']} recorded preview images are locally available; missing files remain pending. Full numeric epoch history is included."
    identity = hashlib.sha256(canonical(record).encode()).hexdigest()[:24]
    record["id"] = "runpod-session-" + identity
    bundle = {"schemaVersion":1, "architectures":[architecture], "runs":[record]}
    if make_current:
        bundle["currentVersionId"] = architecture["id"]
    target = output / (record["id"] + ("-current" if make_current else "") + ".bundle.json")
    audit = {"checkpoint_sha256":checkpoint_hash, "checkpoint_epoch":best["epoch"], "checkpoint_step":best["step"],
        "metadata_sha256":{name:sha256(root/(name+".json")) for name in names},
        "metrics_sha256":sha256(root/"metrics.jsonl"), "previews_sha256":sha256(preview_dir/"previews.json"),
        "source_code_sha256":source["code"], "images":extracted}
    immutable(output / (record["id"] + ".extraction.json"), (json.dumps(audit, indent=2)+"\n").encode())
    immutable(target, (json.dumps(bundle, indent=2, allow_nan=False)+"\n").encode())
    return {"bundle":str(target), "run_id":record["id"], "architecture_id":architecture["id"],
        "checkpoint_sha256":checkpoint_hash, "best_epoch":best["epoch"], "samples":len(samples)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--make-current", action="store_true")
    args = parser.parse_args()
    print(json.dumps(export_session(args.run_dir, args.output_dir, make_current=args.make_current), indent=2))


if __name__ == "__main__":
    main()
