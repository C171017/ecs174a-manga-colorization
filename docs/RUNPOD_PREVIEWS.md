# Archived RunPod previews

The local Manga Lab can display the existing **C32 RunPod training run**, `c-v1.00-training-001`. This is an import of saved GPU results, not a new local training run or proof of a live publisher connection.

## Recorded run

- Model: three 3×3 convolutions, 1→32→32→3, ReLU hidden activations, biases, linear output; 10,435 parameters.
- Hardware: NVIDIA GeForce RTX 4090; FP32; L1 training loss.
- Completed: 10 epochs / 46,280 optimizer updates; epoch cap; 3,164.087 seconds of training and validation.
- Selected checkpoint: **epoch 7 / step 32,396**, chosen by validation MAE.
- Validation at that checkpoint: MAE `0.025332041588217665`, MSE `0.0025627345691844805`; pixel-weighted RGB, unclipped predictions, 1,769 Shadows House images.
- Checkpoint SHA256: `0fb11802be4c4c8226247b79b066d380535518100ffcb41c8fcd8bd72e19085c`.
- Recorded split-manifest SHA256: `9f9148a5c64b0e2131a04595e592bd8f0def8868cbbc9ec273912553e7eea7be`.

The six pictures are the **first six validation examples saved by the original trainer**, kept fixed across its epochs. They were not randomly selected by this importer. The dataset inputs are desaturated manga pages; these results do not establish performance on separately sourced original monochrome editions. Bleach final-test results are not imported.

## Import

`scripts/import_runpod_previews.py` accepts the saved run metadata, checkpoint, trainer source, preview row identities, and a checksummed panel manifest. It verifies the checkpoint against its recorded SHA256 and metadata, checks the source hashes and input/prediction/target ordering, and preserves the original metric definitions and elapsed time.

```sh
python scripts/import_runpod_previews.py \
  --evidence-dir .training-state/runpod-import/c-v1.00/evidence \
  --output-dir .training-state/runpod-import/c-v1.00/export \
  --make-current
```

This prepares a bundle. Add `--import` to save it into the local dashboard. The command refuses a hosted destination. Repeating it with the same evidence produces the same immutable bundle. Images, weights, metadata archives and exported bundles remain under ignored `.training-state/` and are not committed to Git.

The displayed pictures are extracted from the original three-panel GPU PNGs: input on the left, prediction in the middle, color reference on the right. Display copies are resized together to 768 pixels and encoded as JPEG; their source PNG hashes and exact conversion are recorded in the extraction manifest. No predicted colors are generated or altered by the importer. The trainer clipped previews to [0,1], while its reported validation metrics used unclipped predictions.

The gallery entry is **RunPod C32 · real manga → Results**. Its history shows recorded epoch-average training L1 and validation MAE at the actual optimizer step; batch-level fluctuations are omitted. The original run archive remains the source of truth. Importing this archive does not retrofit MLflow logging into the remote trainer; the live hooks in [PREVIEWS.md](PREVIEWS.md) remain a separate integration step.

The local [3D Layers walkthrough](LAYERS_WALKTHROUGH.md) recovers the same six
source rows at native resolution and captures real intermediate tensors from
epochs 7 and 10. Its private activation companion is separate from hosted Results.
