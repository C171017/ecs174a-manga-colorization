# Dataset organization and proposed splits

November 5, 2026. Planning only: no split applied or training started.

## Approved evaluation plan

The user approved keeping **two separate evaluation tracks**: the existing desaturated-input benchmark and an additional original-B&W manga evaluation. Approval covers retaining the 878 Bleach pairs as the desaturation test set; the other title assignments below remain proposals. No split manifest or original-input collection has yet been created.

| Track | Validation: development feedback | Test: final assessment | What it establishes |
| --- | --- | --- | --- |
| Desaturated manga → color | A separate partition from the downloaded paired dataset; Shadows House under proposed Option A | Retain the 878 Bleach pairs, excluded from training and validation | Reconstruction of removed color on an unseen title, not proof of performance on original B&W manga |
| Original B&W manga → color | A small original-input set for diagnosing screentone/shading failures and choosing improvements | A separate, untouched original-input set, kept out of model/preprocessing decisions | Performance on the actual intended user inputs |

Original monochrome manga can use screentones, solid ink and white regions differently from a desaturated color edition. This is an input-distribution mismatch, not merely a saturation adjustment. Training only on desaturated examples may require data or model changes before real-input results are satisfactory; the separate tracks expose that gap rather than concealing it in one aggregate score.

For original-input examples:

- Prefer original B&W pages with corresponding human-colored editions. Verify matching artwork, geometry and registration before pixel-based comparison; do not assume editions align. Record title, chapter/page identifiers, input edition, target edition, source and coloring provenance.
- If a page has no suitable color counterpart, use it for qualitative evaluation of plausible colors, line/text preservation and spill. Do not report target-based pixel metrics for unpaired examples. Canonical colors are not always inferable from the B&W input alone.
- Keep adjacent/overlapping pages, alternate crops, recolorings and duplicates together. Use separate chapters or titles for real validation and test, and exclude overlapping artwork from training. State whether evaluation targets unseen chapters or unseen titles.
- Use real validation examples for development. Freeze the final real test set before model comparisons, and do not repeatedly tune against it. If test results guide revisions, that set becomes development data and a fresh held-out set is needed for final assessment.
- Keep the two test results separate in the report. Log acquisition, exclusions, split membership and any alignment processing in a manifest. Preprocessing at inference must use only information available from the input, not the hidden color target.

**Next action:** identify and inspect a small candidate collection of original B&W pages, preferably with matching color editions, then allocate independent groups to real validation and test. Exact sources, sample sizes and group assignments remain to be chosen. In parallel, prepare the downloaded-dataset split manifest and loader; do not begin with large-scale mask annotation. This plan does not authorize additional paid pod runtime.

Source counts/schema: [verified RunPod inventory](RunPod%20dataset%20download.md). Construction evidence: [18-pair audit](Manga%20colorization%20-%20initial%20dataset%20audit.md).

The download is a structured table stored across 43 parquet shards, containing 11,920 paired image rows. Each row contains `bw_image`, `color_image`, `title` and `tags`. Parquet is a table-storage format; shard boundaries are storage boundaries, not confirmed chapters or series boundaries. The six series are identifiable through the title field, not assumed to be six separate folders.

The publisher supplies a single partition called `train`. This is a hosting label and does not establish our own validation or test sets. Chapter/page IDs are not supplied as explicit columns; tags are descriptive text, not verified segmentation labels. Input/target image pairing already supplies dense color supervision. The audit strongly suggests desaturated targets as B&W inputs in the sample.

## Proposals

Option A is compatible with the approved Bleach test reservation. Option B is retained only as an earlier comparison; its Bleach training assignment is superseded by that reservation and must not be implemented under the approved plan.

| Title | Pairs | A: suggested starting point | B: larger held-out sets |
| --- | ---: | --- | --- |
| One Piece | 400 | Train | Train |
| Bleach | 878 | Test | Train |
| Naruto | 2,474 | Train | Validation |
| Death Note | 258 | Train | Train |
| Hunter X Hunter | 6,141 | Train | Train |
| Shadows House | 1,769 | Validation | Test |
| **Train total** | | **9,273 (77.8%)** | **7,677 (64.4%)** |
| **Validation total** | | **1,769 (14.8%)** | **2,474 (20.8%)** |
| **Test total** | | **878 (7.4%)** | **1,769 (14.8%)** |

A retains more training data while keeping four training titles. B allocates larger held-out sets. Neither assignment is an empirically established best split. With one title in each held-out set, results are strongly influenced by that particular series/style. These splits measure transfer to unseen titles; they do not directly measure performance on new chapters of known titles.

Hunter X Hunter is 51.5% of the whole dataset and 66.2% of A's training set. Consider a balanced training sampler or per-title sampling cap, and report per-title results. Do not discard surplus examples merely because the model is small.

Before finalizing: scan actual stored data for corruption and exact/near duplicates, preserve source identifiers, group alternate crops/recolorings of the same artwork, and confirm sample byte dimensions on the server. Title grouping reduces related-page leakage but does not guarantee absence of cross-title duplicates or mixed artwork. Save the mapping and source revision in a manifest, then derive patches/augmentations within each partition.

An alternative is chapter-based train/validation/test partitions within every title, useful for known-series coloring. It requires reliable chapter/page grouping first. A random image or patch split is not a substitute for that metadata.
