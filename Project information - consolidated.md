# Manga colorization: project status

Imported November 5, 2026, from existing project notes. This checkout is only for the ECS 174A manga-colorization project.

Goal: colorize comic imagery while preserving ink and lettering. The [original proposal](output/submissions/ECS_174_Project_Proposal.pdf), page 1, describes a U-Net with pixel, edge and adversarial objectives. The later immediate learning baseline is three padded 3×3 convolutions: **1 → 16 → 16 → 3**, with ReLU after the first two. This import does not change that approach. The model is present inside preparation/diagnostic scripts; a complete manga training program is not implemented in the inspected sources.

The selected MichaelP84 dataset was downloaded and hash-verified on RunPod: 11,920 pairs in 43 parquet shards at revision `a4f5be088cc1c47460f0bc07cafe8328e4ac8897`. The 18-pair preview audit found very strong evidence of desaturated-color inputs. That supports a grayscale reconstruction benchmark, not a demonstrated solution for original screentoned manga.

The user approved reserving all 878 Bleach pairs for the desaturation test, plus a separate original-B&W validation/test track. Other title assignments remain proposals; no applied split manifest was found. Original-B&W collection is in progress separately and is not represented as complete here.

- [Workflow](Manga%20colorization%20-%20workflow.md)
- [Dataset comparison](Manga%20colorization%20-%20dataset%20comparison.md)
- [Measured preview audit](Manga%20colorization%20-%20initial%20dataset%20audit.md)
- [Split plan and approved decisions](Manga%20colorization%20-%20split%20proposal.md)
- [Download provenance](RunPod%20dataset%20download.md)

MLflow and the existing Manga Lab dashboard are chosen for later integration. The dashboard source/handoff is on another Mac; this initial repository synchronization does not add or replace it.

## Professor discussion — November 12, 2026

Recorded from the student's account of the discussion. These are discussion notes and questions to revisit, not a verified technical diagnosis or an implemented change.

The professor suggested exploring a generative AI approach, such as diffusion, a GAN, or another generative method, and possibly moving away from the current CNN approach. The reasons and the relationship between model architecture and training objective still need to be clarified. No replacement method has been selected.

**Open question:** Is MSE necessarily related to CNNs, or can the architecture and loss function be chosen independently?

The central concern raised was that colorization can have multiple plausible answers, while the current approach, as described in the discussion, uses MSE against one ground-truth color image per training example. Two scenarios were distinguished:

1. **Multiple ground truths for the same input (hypothetical; not our current setup).** If the same grayscale input has different target colorizations, minimizing MSE could push a single prediction toward an average of those targets. That compromise might not be a sensible colorization.
2. **One ground truth per input (our setup, as described).** Even with only one target for each training input, grayscale can leave the original colors ambiguous. Different images can have roughly similar shapes or grayscale appearance but different color assignments. The concern is that the model receives competing color cues across such examples and may learn a compromise instead of a plausible colorization. The student described this as the model getting "confused"; the precise explanation remains to be worked through.

### Follow-up order

Go through these one at a time:

1. Separate CNN architecture from MSE loss: does one require the other?
2. Explain the multiple-target example and what MSE averaging means.
3. Explain how ambiguity can still matter with one target per training input, distinguishing similar grayscale inputs from exactly identical inputs.
4. Discuss how GANs, diffusion, or other generative methods could address this concern, and what limitations remain.
5. Decide whether and how to change the project after understanding the above.

For now, record the discussion only; do not change the model, loss, training pipeline, or dashboard.
