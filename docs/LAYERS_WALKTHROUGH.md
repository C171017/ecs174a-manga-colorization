# Local real-activation walkthrough

Based on remote `main` at `1e71601`, the real-activation walkthrough now lives
**directly in the main full-screen network**, for `runpod-tinycnn-c-v1-00`.
Open `http://127.0.0.1:5174/`. There is no separate activation page or mode.

The image starts before Conv 1, showing `shadows-house-page-03` at epoch 7.
Press **Right** to advance one processing layer and **Left** to go back. The six
stops are input → Conv 1 → ReLU 1 → Conv 2 → ReLU 2 → RGB output after Conv 3.
At either boundary the image stops; it does not wrap. Native form controls keep
their arrow-key behavior, and dialogs do not advance the walkthrough.

The five processing blocks remain in place. One image/feature stack moves through
the gaps, including the two ends. The old schematic input/output blocks and the
separate walkthrough header, stage rail, camera and overlay were removed. All
planes use the main architecture camera and projection. Drag/scroll/pinch controls
remain available; **Focus image** follows the active position, and **Fit network**
restores the overview. The compact strip offers the same six thumbnails,
checkpoint and channel selectors, and an optional pixel inspector. Results →
**Follow this example in main view** preserves the selected sample/checkpoint and
returns to the starting image.

Other architectures retain their existing schematic. The local archive and
verified activation service are unchanged. Nothing has been published.

## Run locally

From the repository root, use the existing preview environment (Torch, NumPy and
Pillow). Source recovery additionally requires `pyarrow`, `fsspec`, and `aiohttp`:

```sh
.venv-tracking/bin/python -m pip install -r requirements-layers.txt
# Only needed once: recover exactly the six approved rows from the pinned shard.
.venv-tracking/bin/python scripts/recover_layer_inputs.py
# Verify all samples and both checkpoints, and compute fixed display scales.
.venv-tracking/bin/python scripts/serve_layer_walkthrough.py --verify
# Keep this process running in one terminal.
.venv-tracking/bin/python scripts/serve_layer_walkthrough.py
```

In a second terminal:

```sh
cd dashboard
npm run dev -- --hostname 127.0.0.1 --port 5174
```

The original C32 Results bundle has been imported into this checkout's local
preview database. If setting up a fresh checkout, use the importer in
[RUNPOD_PREVIEWS.md](RUNPOD_PREVIEWS.md) with `--dashboard-url http://127.0.0.1:5174
--make-current --import`. This requires the private local evidence archive.

The activation service binds only to `127.0.0.1:8766`. Vite proxies `/__layers`
only in development. There is no production API, weights upload, frontend
inference, training, paid GPU work, or hosted change. The service returns only
allowlisted sample images, tensor visualizations, metadata and exact pixel
values. Vite blocks `.training-state`, checkpoint and Parquet paths. Local
inference is CPU FP32, `eval()` and `torch.inference_mode()`; one full activation
capture is cached at a time. Captures are recomputed when switching examples or
checkpoints, not saved as multi-gigabyte tensor archives.

## Evidence and numerical checks

All private inputs, checkpoints, predictions and reports remain ignored under
`.training-state/runpod-import/c-v1.00/`.

- Source revision: `a4f5be088cc1c47460f0bc07cafe8328e4ac8897`.
- Original source shard: `data/train-00036-of-00043.parquet`, row group **1**,
  row offsets **70–75**, in original trainer order.
- Results IDs: `shadows-house-page-01` through `shadows-house-page-06`.
- Page 03 is row `:1:72`, the page with the large microphone panel. The predicted
  hair is muted brown-gray; the original reference is teal.
- The recovery script reads the pinned Parquet row group over HTTP ranges and
  retains only these six rows as lossless PNGs. It records the original encoded
  image hashes and decoded pixel hashes in `native-inputs/provenance.json`.
- Input is decoded `bw_image.convert('L')`, float32, divided by 255, with no
  resize or crop before inference. All six pairs are **1024×1024**.
- Best checkpoint: epoch **7**, step **32,396**, SHA-256
  `0fb11802be4c4c8226247b79b066d380535518100ffcb41c8fcd8bd72e19085c`.
- Latest checkpoint: epoch **10**, step **46,280**, SHA-256
  `075ed5e730a390f4a87292c37328c618c3800ab28b4fa39d1f73c521669a5f9b`.
- Both load strictly into the archived `TinyCNN` implementation: three biased
  3×3 stride-one, padding-one convolutions, two ReLUs and a linear output,
  **10,435 parameters**.

`scripts/serve_layer_walkthrough.py --verify` checks all **12** native forward
passes. It requires channel counts **1, 32, 32, 32, 32, 3, 3**, unchanged spatial
sizes, finite tensors, exact `relu == clamp_min(conv, 0)` equality, exact Conv 3
→ RGB equality and exact parity with a direct model call. It also checks sample
IDs against both the archived Results bundle and the trainer's preview rows.

The retained complete native GPU PNG is page 01 only. Its input and reference
pixels match the recovered source **exactly**. Its epoch-7 prediction differs
by at most **1/255**, with only **0.001526%** of RGB components differing, consistent
with CPU/GPU floating-point rounding near an 8-bit rounding boundary. The other
five original strips are not complete in the local archive. Recomputed epoch-7
predictions compared to the existing 768px JPEG display copies have mean absolute
differences of **1.30–1.78** on the 0–255 scale across all six examples; this is
an approximate, lossy comparison, not proof of bitwise GPU parity for those five.
Detailed values are in the ignored `layers-verification.json`.

## Reading the view

The main scene presents one selected example at its current gap in the network.
Five processing layers create six stops (the final identity/composite is not an
extra learned layer). A feature stack shows
three real channel planes, with the selected channel in front; all 32 channels
are selectable. Conv 3 has separate aligned R/G/B planes. RGB output composites
the captured final tensor, clipping only for display, and offers the exact source
reference alongside. The old GPU JPEG remains in Results, separate from the native-input forward pass.

Feature colors use a zero-centered, fixed linear diverging scale: purple is
negative, ivory is zero, green is positive. Conv 1 / ReLU 1 share ±3.0673234463;
Conv 2 / ReLU 2 share ±6.8242197037. These are measured absolute maxima pooled
over all six examples, all channels and both checkpoints. Neither checkpoint nor
sample nor channel selection renormalizes them. RGB displays use [0,1]; numerical
readouts retain unclipped values. Feature textures use a reduced nearest-sampled
view; pixel readouts use the full-resolution tensors.

The pixel location is retained across stages and checkpoints, as is the hidden
feature channel. Conv 1, Conv 2 and Conv 3 have theoretical input receptive fields
3×3, 5×5 and 7×7 respectively. ReLU and RGB compositing do not enlarge them. The
inspector shows the actual 7×7 grayscale neighborhood with the active region
outlined, including zero padding at image edges. These are potential dependency
regions; learned weights and ReLU can make individual contributions zero.

No historical gradients were retained or displayed. Epoch comparisons show
representations at two saved checkpoints, not intermediate optimizer updates.

## Review checks

- TypeScript check and production build.
- Numerical verification above, including both checkpoints and all six identities.
- Live browser: every forward/backward keyboard stop, endpoint clamping, form-field
  arrow exclusion, channel 32, exact pixel readout, Results handoff and epoch toggle
  with fixed sample/pixel/channel/scales. The image remains in the main scene.
- Desktop and 390px responsive layouts; orbit, pan, zoom, front/reset controls.

## MobileNet U-Net replay

Both U-Net versions reuse the main-view controls and step through normalization,
the five encoder feature taps, the bottleneck, the five decoder stages, and RGB
output. The scene keeps the skip connections visible.

To enable a trained replay, place the model's `best.pt` and optionally its
`latest.pt` under `.training-state/unet-checkpoints/<architecture-id>/`, with
`<architecture-id>` set to `unet-mobilenetv3-large-v1` or
`unet-mobilenetv4-conv-medium-v1`. Use a local Torch environment with compatible
torchvision and the training recipe's timm version. Restart the local activation
companion to pick up server code updates. It validates the checkpoint architecture
and loads the complete state dictionary without downloading encoder weights.

Both U-Nets use the same six native inputs as the C32 walkthrough. Encoder and
decoder stages show their own tensor resolutions. The numeric readout uses the
corresponding spatial cell, and feature colors use a fixed scale of −1 to +1,
saturating beyond the endpoints. Keep using the GPU archive for historical
validation results.

## Public delivery

`scripts/export_layer_display.py` exports the approved six examples and both
checkpoints into `dashboard/public/layers`. These are derived display PNGs and
fixed-pixel readouts, not weights, raw source archives, or full activation tensors.
The Worker `/api/layers/[kind]` route validates sample, checkpoint, stage and
channel and redirects to these static assets. Hosted numerical inspection is
explicitly fixed at native pixel (512,512); local inspection remains arbitrary.
Regenerate display artifacts when changing checkpoints, samples or color scales.
