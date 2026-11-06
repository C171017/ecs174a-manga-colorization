"""Explicit training provenance; never automatically captures environment secrets."""
from __future__ import annotations

import json
import hashlib
import math
import os
import platform
import re
import subprocess
import time
from pathlib import Path


def tracking_uri(value=None):
    value = value or os.environ.get("MLFLOW_TRACKING_URI")
    if value:
        return value
    root = Path(".training-state").resolve()
    root.mkdir(parents=True, exist_ok=True)
    return "sqlite:///" + str(root / "mlflow.db")


def client_for(uri=None):
    from mlflow import MlflowClient
    return MlflowClient(tracking_uri=tracking_uri(uri))


def experiment_id(client, name):
    existing = client.get_experiment_by_name(name)
    if existing:
        return existing.experiment_id
    # Local SQLite needs an explicit, machine-local artifact location. A remote
    # server owns its own artifact destination; never send it a local file URI.
    options = {}
    if client.tracking_uri.startswith("sqlite:"):
        location = Path(".training-state/artifacts").resolve()
        location.mkdir(parents=True, exist_ok=True)
        options["artifact_location"] = location.as_uri()
    try:
        return client.create_experiment(name, **options)
    except Exception:
        existing = client.get_experiment_by_name(name)
        if existing:
            return existing.experiment_id
        raise


def source_revision():
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
        dirty = bool(subprocess.check_output(
            ["git", "status", "--porcelain"], stderr=subprocess.DEVNULL, text=True
        ).strip())
        return sha + (" (dirty working tree)" if dirty else "")
    except (OSError, subprocess.CalledProcessError):
        return "Unknown Git revision"


def image_extension(path):
    path = Path(path)
    if not path.is_file() or path.stat().st_size > 10_000_000:
        raise ValueError("Sample images must be files no larger than 10 MB")
    with path.open("rb") as stream:
        header = stream.read(12)
    if header.startswith(b"\x89PNG\r\n\x1a\n"):
        return ".png"
    if header.startswith(b"\xff\xd8\xff"):
        return ".jpg"
    if header.startswith(b"RIFF") and header[8:12] == b"WEBP":
        return ".webp"
    raise ValueError("Samples must be PNG, JPEG or WebP")


class MangaRun:
    """One training execution, associated with one immutable architecture.

    Publishing is a separate process so a GitHub/Site outage cannot stop training.
    A finished run needs dataset/split versions and a saved checkpoint to export.
    """

    def __init__(self, *, architecture, dataset_version, split_version, seed,
                 hyperparameters=None, name=None, experiment="manga-colorization",
                 uri=None, notes="", kind="training", hardware=None):
        if kind not in ("training", "integration-test"):
            raise ValueError("Use log_diagnostic for environment benchmarks")
        if not dataset_version or not split_version:
            raise ValueError("Explicit dataset and split versions are required")
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", architecture.get("id", "")):
            raise ValueError("Architecture needs a stable Manga Lab ID")
        if architecture.get("status") != "implemented":
            raise ValueError("Training must reference an implemented architecture version")
        parameters = dict(hyperparameters or {})
        for key, value in parameters.items():
            if not isinstance(key, str) or not isinstance(value, (str, int, float, bool, type(None))):
                raise ValueError("Hyperparameters must be a flat JSON mapping")
            if isinstance(value, float) and not math.isfinite(value):
                raise ValueError("Hyperparameters must be finite")
        self.client = client_for(uri)
        self.id = self.client.create_run(
            experiment_id(self.client, experiment),
            tags={"manga.kind": kind, "manga.architecture_id": architecture["id"],
                  "mlflow.runName": name or architecture["id"]},
        ).info.run_id
        self.dataset_version = dataset_version
        self.split_version = split_version
        self.evaluations = []
        self.samples = []
        self.closed = False
        self.checkpoint = None
        context = {
            "datasetVersion": dataset_version, "splitVersion": split_version,
            "seed": seed, "hyperparameters": parameters,
            "hardware": hardware or platform.platform(), "source": source_revision(),
            "notes": (("INTEGRATION TEST — synthetic data; not a colorization result. "
                       if kind == "integration-test" else "") + notes),
        }
        self.client.log_dict(self.id, architecture, "manga/architecture.json")
        self.client.log_dict(self.id, context, "manga/context.json")
        for key, value in parameters.items():
            self.client.log_param(self.id, key, json.dumps(value, allow_nan=False))
        self._touch()

    def _touch(self):
        self.client.set_tag(self.id, "manga.updated_ms", str(time.time_ns() // 1_000_000))

    def log_losses(self, step, *, train=None, validation=None):
        if not isinstance(step, int) or isinstance(step, bool) or step < 0:
            raise ValueError("Loss step must be a nonnegative integer")
        values = {"train_loss": train, "validation_loss": validation}
        for name, value in values.items():
            if value is not None:
                if not math.isfinite(value) or value < 0:
                    raise ValueError("Manga Lab losses must be finite and nonnegative")
        for name, value in values.items():
            if value is not None:
                self.client.log_metric(self.id, name, float(value), step=step)
        self._touch()

    def log_checkpoint(self, path):
        path = Path(path)
        if not path.is_file():
            raise ValueError("Checkpoint file does not exist")
        with path.open("rb") as stream:
            digest = hashlib.file_digest(stream, "sha256").hexdigest()
        artifact_dir = "checkpoints/" + digest
        self.client.log_artifact(self.id, str(path), artifact_dir)
        self.checkpoint = f"runs:/{self.id}/{artifact_dir}/{path.name}"
        self.client.set_tag(self.id, "manga.checkpoint", self.checkpoint)
        self._touch()
        return self.checkpoint

    def log_evaluation(self, name, value, *, definition, split, dataset_version,
                       checkpoint=None, step=0):
        checkpoint = checkpoint or self.checkpoint
        if split not in ("train", "validation", "test") or not all(
            (name, definition, dataset_version, checkpoint)
        ) or not math.isfinite(value):
            raise ValueError("Evaluation needs a finite value, definition, split, dataset and checkpoint")
        if len(self.evaluations) >= 40:
            raise ValueError("A dashboard snapshot supports at most 40 evaluation records")
        record = {"name": name, "value": float(value), "definition": definition,
                  "split": split, "datasetVersion": dataset_version, "checkpoint": checkpoint}
        self.evaluations.append(record)
        self.client.log_metric(self.id, f"eval/{split}/{name}", float(value), step=step)
        self.client.log_dict(self.id, self.evaluations, "manga/evaluations.json")
        self._touch()

    def log_sample(self, sample_id, *, input, prediction, target, dataset_version,
                   split, checkpoint=None, notes=""):
        checkpoint = checkpoint or self.checkpoint
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", sample_id):
            raise ValueError("Invalid sample ID")
        if any(sample["id"] == sample_id for sample in self.samples):
            raise ValueError("Use a new sample ID for each checkpoint/sample association")
        if len(self.samples) >= 100 or split not in ("train", "validation", "test") or not all(
            (dataset_version, checkpoint)
        ):
            raise ValueError("Sample needs dataset, split and checkpoint; maximum 100 samples")
        # Validate the whole trio before uploading any file.
        paths = {"input": input, "prediction": prediction, "target": target}
        for path in paths.values():
            image_extension(path)
        record = {"id": sample_id, "datasetVersion": dataset_version,
                  "split": split, "checkpoint": checkpoint, "notes": notes}
        for label, path in paths.items():
            artifact_dir = f"manga/samples/{sample_id}/{label}"
            self.client.log_artifact(self.id, str(path), artifact_dir)
            record[label] = f"{artifact_dir}/{Path(path).name}"
        self.samples.append(record)
        self.client.log_dict(self.id, self.samples, "manga/samples.json")
        self._touch()

    def replace_preview_samples(self, records):
        """Publish a complete latest preview batch after validation and upload.

        Content-addressed assets preserve previously exported snapshots.
        """
        import copy
        records = copy.deepcopy(list(records))
        retained = [s for s in self.samples if not s.get("preview")]
        if not records or len(retained) + len(records) > 100:
            raise ValueError("Preview batch must fit the 100-sample snapshot limit")
        ids = {s["id"] for s in retained}
        for record in records:
            sample_id = record.get("id", "")
            if not re.fullmatch(r"[A-Za-z0-9_.-]{1,100}", sample_id) or sample_id in ids:
                raise ValueError("Preview IDs must be valid and unique")
            ids.add(sample_id)
            if (record.get("datasetVersion") != self.dataset_version or
                    record.get("split") not in ("validation", "test") or
                    record.get("checkpoint") != self.checkpoint or not self.checkpoint or
                    not record.get("provenance", {}).get("sourcePairId") or
                    record.get("provenance", {}).get("splitVersion") != self.split_version):
                raise ValueError("Preview requires held-out dataset and logged checkpoint provenance")
            for label in ("input", "prediction", "target"):
                image_extension(record[label])
                digest = hashlib.sha256(Path(record[label]).read_bytes()).hexdigest()
                if record["provenance"].get("imageSha256", {}).get(label) != digest:
                    raise ValueError("Preview image hash does not match its provenance")
        for record in records:
            for label in ("input", "prediction", "target"):
                path = Path(record[label])
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                artifact_dir = f"manga/preview-assets/{digest}"
                self.client.log_artifact(self.id, str(path), artifact_dir)
                record[label] = f"{artifact_dir}/{path.name}"
            record["preview"] = True
        updated = retained + records
        self.client.log_dict(self.id, updated, "manga/samples.json")
        self.samples = updated
        self._touch()
        return copy.deepcopy(records)

    def finish(self, *, failed=False):
        if not self.closed:
            self.client.set_terminated(self.id, status="FAILED" if failed else "FINISHED")
            self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.finish(failed=exc_type is not None)


def log_diagnostic(result, *, uri=None):
    """Record a hardware benchmark separately; these runs cannot export as training."""
    client = client_for(uri)
    run_id = client.create_run(
        experiment_id(client, "manga-environment-diagnostics"),
        tags={"manga.kind": "diagnostic", "mlflow.runName": "Synthetic environment benchmark"},
    ).info.run_id
    try:
        client.log_dict(run_id, result, "diagnostic.json")
        client.set_tag(run_id, "manga.source", source_revision())
        for name in ("milliseconds_per_step", "images_per_second", "seconds", "parameters"):
            value = result.get(name)
            if value is not None:
                client.log_metric(run_id, name, float(value))
        client.set_terminated(run_id)
    except Exception:
        client.set_terminated(run_id, status="FAILED")
        raise
    return run_id
