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
