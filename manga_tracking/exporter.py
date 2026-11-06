"""Export MLflow evidence to the existing Manga Lab v1 bundle contract."""
from __future__ import annotations

import hashlib
import json
import math
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from .logger import client_for, image_extension


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def artifact_json(client, run_id, name, scratch, default=None):
    # Distinguish an absent optional artifact from a failed download/store outage.
    parent, filename = name.rsplit("/", 1)
    if not any(item.path == name for item in client.list_artifacts(run_id, parent)):
        if default is not None:
            return default
        raise ValueError(f"Required MLflow artifact is missing: {name}")
    return json.loads(Path(client.download_artifacts(run_id, name, str(scratch))).read_text())


def export_run(run_id, destination, *, uri=None, include_test_runs=False):
    client = client_for(uri)
    run = client.get_run(run_id)
    kind = run.data.tags.get("manga.kind")
    if kind != "training" and not (kind == "integration-test" and include_test_runs):
        raise ValueError("Only training runs can publish; diagnostics/test data stay separate")
    destination = Path(destination).resolve() / run_id
    destination.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="manga-export-") as temporary:
        scratch = Path(temporary)
        architecture = artifact_json(client, run_id, "manga/architecture.json", scratch)
        context = artifact_json(client, run_id, "manga/context.json", scratch)
        metrics = artifact_json(client, run_id, "manga/evaluations.json", scratch, [])
        samples = artifact_json(client, run_id, "manga/samples.json", scratch, [])
        history = {}
        times = [run.info.start_time, int(run.data.tags.get("manga.updated_ms", 0))]
        if run.info.end_time:
            times.append(run.info.end_time)
        for key, label in (("train_loss", "train"), ("validation_loss", "validation")):
            latest = {}
            for point in client.get_metric_history(run_id, key):
                if not math.isfinite(point.value) or point.value < 0:
                    raise ValueError("Loss history contains an invalid value")
                if point.step not in latest or point.timestamp >= latest[point.step].timestamp:
                    latest[point.step] = point
                times.append(point.timestamp)
            for step, point in latest.items():
                history.setdefault(step, {"step": step})[label] = point.value
        if len(history) > 20000:
            raise ValueError("Loss history exceeds the dashboard's 20,000-point limit; export a documented aggregation")
        for sample in samples:
            for label in ("input", "prediction", "target"):
                path = Path(client.download_artifacts(run_id, sample[label], str(scratch)))
                suffix = image_extension(path)
                body = path.read_bytes()
                relative = Path("assets") / (hashlib.sha256(body).hexdigest() + suffix)
                asset = destination / relative
                asset.parent.mkdir(exist_ok=True)
                asset.write_bytes(body)
                sample[label] = relative.as_posix()
        status = {"FINISHED": "completed", "FAILED": "failed", "KILLED": "failed"}.get(
            run.info.status, "running"
        )
        checkpoint = run.data.tags.get("manga.checkpoint")
        if status == "completed" and not all((
            context.get("datasetVersion"), context.get("splitVersion"), checkpoint
        )):
            raise ValueError("Completed export requires actual dataset/split versions and a saved checkpoint")
        payload = {
            "runId": "mlflow-" + run_id, "architectureId": architecture["id"],
            "createdAt": datetime.fromtimestamp(max(times) / 1000, timezone.utc).isoformat(
                timespec="milliseconds"
            ).replace("+00:00", "Z"),
            "status": status, "checkpoint": checkpoint,
            "durationSeconds": ((run.info.end_time or max(times)) - run.info.start_time) / 1000,
            **context, "history": [history[step] for step in sorted(history)],
            "metrics": metrics, "samples": samples,
        }
        digest = hashlib.sha256(canonical({"architecture": architecture, "run": payload}).encode()).hexdigest()[:20]
        snapshot_id = "mlflow-" + run_id + "-" + digest
        path = destination / (snapshot_id + ".bundle.json")
        if path.exists():
            return path
        latest_path = destination / "latest.json"
        if latest_path.exists():
            previous = json.loads(latest_path.read_text())
            previous_file = destination / previous["file"]
            if not previous_file.is_file():
                raise ValueError("Previous snapshot file is missing; retain the export history")
            payload["previousSnapshotId"] = previous["snapshotId"]
        payload["id"] = snapshot_id
        bundle = {"schemaVersion": 1, "architectures": [architecture], "runs": [payload]}
        encoded = json.dumps(bundle, indent=2, allow_nan=False) + "\n"
        if len(encoded.encode()) > 8_000_000:
            raise ValueError("Bundle exceeds the dashboard's 8 MB import limit")
        path.write_text(encoded)
        latest_path.write_text(json.dumps({"snapshotId": snapshot_id, "file": path.name}) + "\n")
        return path
