"""Frozen held-out examples and actual model inference for dashboard previews.

The caller supplies deterministic, unaugmented aligned pairs and is responsible
for loading the named checkpoint into the model before calling this hook.
"""
from dataclasses import dataclass, asdict
import hashlib
import json
from pathlib import Path
import random


@dataclass(frozen=True)
class PreviewSelection:
    dataset_version: str
    split_version: str
    split: str
    seed: int
    count: int
    candidate_digest: str
    ids: tuple[str, ...]


def freeze_preview_set(candidate_ids, *, path, dataset_version, split_version,
                       seed=42, count=6, split="validation", allow_final_test=False):
    """Persist a selection; resuming requires exactly the same candidate pool."""
    if split != "validation" and not (split == "test" and allow_final_test):
        raise ValueError("Use explicit validation candidates; final test requires opt-in")
    if not dataset_version or not split_version:
        raise ValueError("Dataset and split identities are required")
    ids = list(candidate_ids)
    if not ids or any(not isinstance(i, str) or not i or len(i) > 200 for i in ids) or len(set(ids)) != len(ids):
        raise ValueError("Candidate IDs must be unique nonempty strings")
    if isinstance(count, bool) or not isinstance(count, int) or not 1 <= count <= min(100, len(ids)):
        raise ValueError("Count must fit the explicit candidate pool and dashboard limit")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("Seed must be an integer")
    ids.sort()
    digest = hashlib.sha256(json.dumps(ids, ensure_ascii=False).encode()).hexdigest()
    selected = PreviewSelection(dataset_version, split_version, split, seed, count, digest,
                                tuple(random.Random(seed).sample(ids, count)))
    payload = asdict(selected)
    payload["ids"] = list(selected.ids)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with path.open("x") as stream:
            json.dump(payload, stream, indent=2)
    except FileExistsError:
        if json.loads(path.read_text()) != payload:
            raise ValueError("Frozen preview manifest conflicts with requested dataset/split/selection")
    return selected


def log_model_previews(run, model, selection, load_pair, *, step, checkpoint, output_dir):
    """Infer and atomically replace the current preview set (no training occurs)."""
    import torch
    from PIL import Image
    if not isinstance(selection, PreviewSelection):
        raise ValueError("Use a frozen PreviewSelection")
    if isinstance(step, bool) or not isinstance(step, int) or step < 0:
        raise ValueError("Step must be a nonnegative integer")
    if checkpoint != run.checkpoint or not checkpoint:
        raise ValueError("Preview checkpoint must be the run's actual logged checkpoint")
    if (selection.dataset_version != run.dataset_version or
            selection.split_version != run.split_version):
        raise ValueError("Preview dataset/split must match the run")
    try:
        device = next(model.parameters()).device
    except StopIteration:
        device = torch.device("cpu")
    # Restore every module's mode, including intentionally mixed training modes.
    modes = [(module, module.training) for module in model.modules()]
    records = []
    try:
        model.eval()
        with torch.inference_mode():
            for source_id in selection.ids:
                input_tensor, target = load_pair(source_id)
                for tensor, channels in ((input_tensor, 1), (target, 3)):
                    if (not isinstance(tensor, torch.Tensor) or not tensor.is_floating_point()
                            or tensor.ndim != 3 or tensor.shape[0] != channels
                            or min(tensor.shape[1:]) < 1 or not torch.isfinite(tensor).all()
                            or (tensor < 0).any() or (tensor > 1).any()):
                        raise ValueError("Pairs must be finite CHW float images in [0,1]")
                if input_tensor.shape[1:] != target.shape[1:]:
                    raise ValueError("Input and target must be spatially aligned")
                prediction = model(input_tensor.unsqueeze(0).to(device))
                if (not isinstance(prediction, torch.Tensor) or prediction.shape != (1, *target.shape)
                        or not prediction.is_floating_point() or not torch.isfinite(prediction).all()):
                    raise ValueError("Prediction must be finite NCHW RGB matching the target")
                association = json.dumps([checkpoint, step, source_id], ensure_ascii=False)
                sample_id = "preview-" + hashlib.sha256(association.encode()).hexdigest()[:40]
                directory = Path(output_dir) / sample_id
                directory.mkdir(parents=True, exist_ok=True)
                paths, hashes = {}, {}
                for label, tensor in (("input", input_tensor), ("target", target),
                                      ("prediction", prediction[0])):
                    array = (tensor.detach().cpu().clamp(0, 1) * 255).round().to(torch.uint8)
                    array = array.permute(1, 2, 0).numpy()
                    if array.shape[2] == 1:
                        array = array[:, :, 0]
                    path = directory / (label + ".png")
                    Image.fromarray(array).save(path)
                    paths[label] = str(path)
                    hashes[label] = hashlib.sha256(path.read_bytes()).hexdigest()
                for prior in run.samples:
                    provenance = prior.get("provenance", {})
                    if (prior.get("preview") and provenance.get("sourcePairId") == source_id):
                        previous_hashes = provenance.get("imageSha256", {})
                        if any(previous_hashes.get(label) != hashes[label]
                               for label in ("input", "target")):
                            raise ValueError("Frozen preview input/target pixels drifted for source pair")
                records.append(dict(id=sample_id, datasetVersion=selection.dataset_version,
                                    split=selection.split, checkpoint=checkpoint,
                                    notes="Fixed held-out model preview", **paths,
                                    provenance=dict(sourcePairId=source_id, step=step,
                                                    splitVersion=selection.split_version,
                                                    candidateDigest=selection.candidate_digest,
                                                    selectionSeed=selection.seed, imageSha256=hashes)))
        return run.replace_preview_samples(records)
    finally:
        for module, training in modes:
            module.training = training
