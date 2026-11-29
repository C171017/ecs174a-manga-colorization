# MobileNet U-Net comparison

Two separately supervised RTX 4090 runs:

| Architecture ID | Encoder | Decoder parameters |
| --- | --- | ---: |
| unet-mobilenetv3-large-v1 | mobilenetv3_large_100.ra_in1k | 538,819 |
| unet-mobilenetv4-conv-medium-v1 | mobilenetv4_conv_medium.e500_r256_in1k | 543,811 |

Encoder taps, 1x1 projections, bilinear interpolation (align_corners=False),
two 3x3/GN8/ReLU operations per decoder stage, raw grayscale full-size skip, and
linear RGB output follow the dashboard proposals. Inputs are padded on the
bottom/right to multiples of 32 and predictions are cropped back to native size.

## First comparison

- Shared dataset revision and quarantined title split; no final-test use.
- Native-size grayscale input and paired RGB target, batch size 1.
- Pretrained encoders, AdamW, encoder LR 0.0001, decoder LR 0.001,
  weight decay 0.0001, gradient norm cap 1, seed 42.
- BF16 forward pass, float32 L1 error, full-validation float64 accumulation.
- At most 10 epochs; early stopping on validation MAE, patience 5, min delta 0.0001.
- Full-validation MAE/MSE plus RGB MAE on reference pixels with
  max(R,G,B)-min(R,G,B) >= 32/255. This last metric is not a perceptual score.
- Six fixed validation previews; best, latest-complete, and capped partial checkpoints.

This is a new training recipe, including pretraining, optimizer and precision.
Improvement over the old tiny CNN cannot be attributed to architecture alone.
Within the two new runs the recipe and decoder structure are matched.

## Safety and provenance

guard.py creates an isolated environment under the run directory, checks the
provider-injected pod identity and pod-scoped stop credential, and enforces an
absolute deadline across dependency setup and training. Training gets a shorter
deadline so it can save before the pod is stopped. watchdog.py independently
requests stop if the supervisor disappears or the absolute deadline arrives.
Both stop only the pod named by the provider-injected environment.

Configuration, environment/package versions, source hashes, exact split hash,
smoke-check results, and measured training history are saved per run. Credentials
remain outside logs and artifacts. Results live on the existing persistent volume;
stopping compute does not remove that volume or its existing storage charges.

The data loader and split safeguards were copied from the user's archived
baseline-v1.00/tinycnn source on the existing RunPod volume. Preparation state,
connection secrets and runtime logs are under ignored .training-state/unet-prep.

## MobileNetV3 L1 and PatchGAN fine-tune

`compare_patchgan.py` initializes both generators from the verified epoch-4
MobileNetV3 `best.pt`. Both arms reset AdamW and use the same native-resolution
pages, loader order, batch size, BF16 precision and five-epoch budget. The last
checkpoint from each arm is the comparison point. The treatment adds a
32-channel-base conditional PatchGAN with a 70×70 convolutional field and
uses `RGB L1 + 0.01 × adversarial loss`. The discriminator sees clipped RGB.
Both generators use unclipped RGB for L1 and validation metrics. Step logs
include separate adversarial and discriminator losses for the treatment.

Before launching, select the GPU using the ranked Community Cloud checklist.
Stage the code, pinned dataset and manifest, and the archived checkpoint on the
persistent Pod volume disk. In a new results directory on that volume, save
`config.json` with `volume_root`, `dataset_root`, `manifest` and
`initial_checkpoint` set to the actual mounted paths. Set `gpu_model` to the
selected model (for example `RTX 3070`). The launcher trains the L1 arm, then
the PatchGAN arm. Set an absolute Unix deadline from the approved GPU runtime
and reserve time for result retrieval.
The guard and independent watchdog use the RunPod pod-scoped environment.

```sh
python -m unet_training.guard --patchgan-comparison --config "$comparison_dir/config.json" --deadline "$comparison_deadline" &
comparison_guard_pid=$!
python -m unet_training.watchdog --root "$comparison_dir" --deadline "$comparison_deadline" --pid "$comparison_guard_pid"
```

After both arms complete, `run.tar` and `run.verified.json` are written beside
`run/` on the volume. Retrieve and verify the archive and confirm the pod has
stopped before publishing. Keep the extracted `run/` beside the archive and
receipt. Then run this from the repository root using the training Python
environment. `dashboard.json` is a saved response from `/api/experiments`, used
to reuse the parent architecture diagram.

```sh
python -m scripts.export_patchgan_comparison --directory "$comparison_dir/run" --manifest "$split_manifest" --parent-json dashboard.json --output "$comparison_dir/bundle"
```

Import the generated bundle with `dashboard/scripts/import_experiment.py` using
the local dashboard URL. Both results appear under MobileNetV3-Large with the
same six held-out pages. Compare color coverage, consistency within regions,
and boundary bleed alongside full-validation and colorful-pixel RGB error.
