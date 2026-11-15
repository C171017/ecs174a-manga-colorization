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
