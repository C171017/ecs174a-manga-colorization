# Fixed image previews

Added November 6, 2026. The preview hook selects six held-out examples once (default seed 42), saves the selection manifest, runs the actual supplied model at a logged checkpoint, and records aligned grayscale input, RGB prediction and original RGB reference images. The dashboard Results view lets you select an example, inspect all three images, open full-size files, or use a prediction/reference comparison slider.

## Current scope

The real C32 RunPod checkpoint and its six saved manga validation examples are also available through the [archived RunPod importer](RUNPOD_PREVIEWS.md). They come from the already completed GPU run, rather than the synthetic verification described below. That archival path does not establish a live MLflow/publisher connection.

Selection, real-model inference, complete-batch MLflow logging, immutable snapshot export, image import/readback and the dashboard gallery are implemented and verified together on localhost. The verification uses clearly labelled synthetic fixtures and untrained weights. It is not evidence of manga training or colorization quality.

For live runs, connect the separate real manga trainer and its applied split to these hooks. The hook setup itself creates no production preview pool, trained checkpoint, paid GPU job or background publisher. It consumes the trainer's explicit validation IDs and deterministic aligned loader; it never invents a train/validation split or takes random rows from the whole dataset. A final test preview set requires explicit `split="test", allow_final_test=True` and should be used only after model/preprocessing choices are frozen.

## Install

Install tracking dependencies and the optional preview dependencies in the chosen training environment:

```sh
python -m pip install -r requirements-tracking.lock.txt
python -m pip install -r requirements-preview.txt
```

Use the hardware-appropriate PyTorch build from the official selector on RunPod. No paid resource is started by these commands.

## Hook into training

This is an integration example, not an executable trainer. `validation_ids` and `load_validation_pair` come from the actual versioned split and loader.

```python
from manga_tracking.previews import freeze_preview_set, log_model_previews

preview_set = freeze_preview_set(
    validation_ids,
    path="manifests/validation-preview-set.json",
    dataset_version=dataset_manifest_id,
    split_version=split_manifest_id,
    seed=42,
    count=6,
)

# After saving the current model's exact weights at a selected epoch/checkpoint:
checkpoint_ref = record.log_checkpoint(checkpoint_path)
log_model_previews(
    record, model, preview_set, load_validation_pair,
    step=epoch,
    checkpoint=checkpoint_ref,
    output_dir=".training-state/previews",
)
```

- The selection is deterministic regardless of candidate-list ordering. Reusing its file with a different pool, seed, count, split or dataset identity fails instead of silently replacing the chosen images. Reuse that small manifest across comparable runs.
- The loader returns `(input, target)` PyTorch tensors: CHW floating point, input `1×H×W`, target `3×H×W`, finite values in `[0,1]`, identical geometry, no random crop or augmentation. Use a fixed deterministic paired resize/crop if needed. Other color representations/scales need their own adapter.
- The model must contain the exact weights identified by `checkpoint_ref`. The hook requires that reference to be the run's logged checkpoint, but cannot infer arbitrary checkpoint serialization or prove the model was loaded from it. Saving the current model immediately before calling the hook is the normal path.
- The hook uses `eval()` and `torch.inference_mode()`, then restores every module's previous training/evaluation mode on success or failure. Predictions must be finite and match the target shape. Only saved display PNGs are clipped to `[0,1]`; this does not redefine loss or metrics.
- Preview IDs include checkpoint, step and source-pair identity. Metadata includes source ID, selection seed, candidate-pool digest, split version and image hashes. Input or target pixel drift across successive sets within a run is rejected; this catches accidental random augmentation. The caller still owns source-data integrity and deterministic loading across processes/runs.
- The complete latest preview set is published only after all inference/validation/uploads succeed. It replaces the previous preview set while retaining ordinary non-preview samples. Six examples over many epochs do not accumulate past the 100-sample snapshot limit. Previously exported snapshots/images remain immutable. A 60-second publisher may coalesce faster checkpoints; export at each desired checkpoint if every one must be retained in history.

## View and synchronize

Run the existing publisher alongside a real training run:

```sh
python -m manga_tracking sync --run-id RUN_ID --watch --interval 60
```

It exports images and provenance to the private `experiment-results` branch; GitHub Actions imports them into the hosted Manga Lab site and verifies readback. The browser checks for updated saved records every 15 seconds while visible; this is not a guarantee of 15-second delivery. Select the matching architecture, open Results, and choose a run snapshot. The same source pair remains selected as fresh checkpoint samples arrive.

The local dashboard at `http://127.0.0.1:5173` has a separate database. It does not automatically mirror hosted results. To import a downloaded/cloned export directory locally:

```sh
MANGA_LAB_URL=http://127.0.0.1:5173 python -m manga_tracking import --directory /path/to/experiments/exports
```

Keep the dataset, source MLflow store and checkpoints separately backed up. Only the small selected images and experiment metadata pass through this preview synchronization path.

## Verification

```sh
python -m unittest discover -s tests -v
python scripts/verify_preview_pipeline.py
```

The second command requires an initialized local dashboard on port 5173 and refuses hosted imports. It makes two synthetic/untrained checkpoint snapshots with the same six selected examples, performs actual Torch inference, uploads through the real API, checks all 36 image hashes, and verifies idempotent reimport. Fixture data stays under ignored `.training-state/qa/`; the hosted site receives no synthetic QA records.
