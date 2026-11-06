# Manga colorization: project workflow

Recorded November 5, 2026. A proposed workflow for the small CNN learning baseline; not a claim that these stages are completed or that a dataset has been selected.

Project context: [Project information - consolidated.md](Project%20information%20-%20consolidated.md).

## Overview

```mermaid
flowchart TD
    A[1. Define the task and success criteria] --> B[2. Collect candidate input/color pairs]
    B --> C[3. Check quality, alignment and sources]
    C --> D[4. Split by chapter or title]
    D --> E[5. Prepare images and labels]
    E --> F[6. Check the pipeline on a tiny subset]
    F --> G[7. Train the small CNN]
    G --> H[8. Validate and inspect errors]
    H -->|Revise data or model| G
    H -->|Dataset problem| C
    H -->|Freeze choices| I[9. Evaluate once on held-out test data]
    I --> J[10. Package demo, code and report]
    E -. Optional extension .-> M[Annotate masks for ink, text or semantic regions]
    M -. Only if needed by the experiment .-> G
```

Validation is the development feedback loop. Test data stays out of model and preprocessing decisions. If test results drive further changes, that test set has effectively become development data; use a new untouched test set for a fresh final evaluation.

## Stages and concrete outputs

| Stage | What we do | What we should have afterward |
| --- | --- | --- |
| 1. Define the task | Decide whether inputs are desaturated color images or original black-and-white manga. Choose initial style range and image resolution. Define success as plausible coloring, line/text preservation, and performance on unseen material; exact canonical colors may be ambiguous without hints. | A short task definition and evaluation plan. |
| 2. Collect candidate pairs | Obtain a small pilot, provisionally around 100–200 page pairs if suitable material is available. Record whether each target is official, human fan coloring, or machine output. This size is a starting experiment, not a model-size rule. | Raw pairs and a source manifest. |
| 3. Check quality | Verify the same artwork and pixel alignment; reject or repair mismatched crops, corrupted files, severe artifacts and inappropriate targets. Check resolution, text and screentones. Detect duplicates and record source/use conditions. Keep human and machine targets distinguishable. | A reviewed list of usable pairs, with exclusions and reasons. |
| 4. Split the data | Assign groups before cropping or augmentation. Hold out chapters for new-chapter evaluation, or titles for new-title evaluation. Keep duplicates, alternate colorings of the same artwork and related crops together. Avoid overlapping/near-identical neighboring material across splits. Ratios depend on the number of independent groups. | A saved train/validation/test manifest. |
| 5. Prepare images and labels | Apply matching crops/resizes to input and target, normalize pixel values, and confirm one-channel inputs and three-channel RGB targets. If using desaturated inputs, derive them from targets and label that task clearly. Apply random augmentation to training data only, with paired geometry. Any learned preprocessing statistics come from training data only. | A reproducible loader yielding input/target tensors and visual pair checks. |
| 6. Check the pipeline | Run a few pairs through the model and loss. Try fitting a tiny training subset to catch broken pairing, shapes, normalization, gradients or optimization. Failure can also reflect the model's limited context or ambiguous targets; it is not proof of a code bug. | A working forward/backward pass, saved example outputs and an initial checkpoint. |
| 7. Train the baseline | Use the planned grayscale → Conv(1,16) → ReLU → Conv(16,16) → ReLU → Conv(16,3) CNN, with 3×3 padded convolutions. Start with one documented pixel reconstruction loss such as L1. Record settings, random seed, training/validation losses and checkpoints. | A reproducible baseline run and a checkpoint selected using validation data. |
| 8. Validate and improve | Compare predictions with inputs and targets. Inspect dull colors, spill, damaged text/ink, inconsistent colors and failures by content/style. Compare data quantities on fixed validation groups. Change one major factor at a time; introduce masks or a larger-context model only with a clear experimental question. | An error analysis and a small comparison of justified changes. |
| 9. Final evaluation | Freeze choices and evaluate on untouched test groups. Report a pixel metric such as MAE, alongside qualitative results and line/text-preservation examples. Pixel disagreement can penalize plausible alternative colors; it is not a complete measure of quality. Report machine-colored targets separately if used. | Final metrics, representative successes/failures and explicit limitations. |
| 10. Package results | Build the grayscale-image-to-color-output demo. Save preprocessing, model weights, environment/settings and instructions. Explain data sources, split policy, experiments and each member's contributions in the report. | Reproducible code, a usable demo and report/presentation material. |

## Do we need manual annotation?

For the initial paired colorization baseline, **the color image itself is the dense target label**: it supplies the desired RGB value at each pixel. We do not need to manually label hair, skin, clothes or background to start. Recording source and split metadata is curation, not semantic segmentation annotation.

Extra annotations are optional experiments:

- Ink/text/preserve-region masks can support compositing or a weighted loss. Thresholded dark pixels are not automatically reliable ink labels: dark objects, shadows and screentones may be included.
- Semantic masks identify regions such as hair, skin or clothes. They require manual annotation or a separately checked segmentation method, and the training pipeline must explicitly use them.
- Color hints or reference palettes change the task into guided colorization and may require additional inputs or architecture changes.

If masks are supplied at inference, establish how they will be obtained for a new image. A training-only mask used to weight loss need not be an inference input. Derive any inference inputs from information actually available at inference, not from the held-out color target.

## Initial scope and important limits

- Prefer a small, checked human-colored pilot with clean lines and flat/simple cel shading. Include varied content within that scope. Keep machine-colored data separate initially, so a later experiment can measure its effect.
- Desaturated color inputs and original monochrome manga are different distributions. A successful desaturation experiment does not establish performance on original manga with screentones. Keep that distinction visible in the report.
- The planned three stride-one 3×3 convolutions have a 7×7 receptive field per output pixel. This baseline tests local color mapping; it has very limited ability to recognize whole characters or coordinate colors across panels. More data alone cannot enlarge that context.
- Training, validation, analysis and revision form a loop. Data preparation may be revisited when inspection reveals problems. Manual masks, U-Net and adversarial training are not prerequisites for the first run.
- Current proposed next action: inspect a few candidate pairs and settle the input task before downloading or annotating a large collection.

## References

- Local project decisions and unresolved dataset choices: [consolidated project notes](Project%20information%20-%20consolidated.md).
- Manga input/domain mismatch: [Closing the Domain Gap in Manga Colorization via Aligned Paired Dataset, WACV 2025](https://openaccess.thecvf.com/content/WACV2025/papers/Golyadkin_Closing_the_Domain_Gap_in_Manga_Colorization_via_Aligned_Paired_WACV_2025_paper.pdf).
- Ambiguity of colorization targets: [Colorful Image Colorization](https://richzhang.github.io/colorization/).
- Using training/validation learning curves to assess additional data: [scikit-learn learning-curve guide](https://scikit-learn.org/stable/modules/learning_curve.html).
