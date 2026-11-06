# Initial dataset audit: 18 pairs across six titles

Inspected November 5, 2026. Decision: **suitable to proceed with a small grayscale-to-color learning baseline**, with limits below. No training or split was performed. RunPod remained stopped; this audit incurred no new RunPod compute charges.

## Evidence and method

Downloaded only 18 paired public JPEG previews through Hugging Face's datasets-server rows API, three consecutive rows from each of six title ranges. Every image URL referred to revision `a4f5be088cc1c47460f0bc07cafe8328e4ac8897`, matching the verified RunPod download. These are decoded/re-encoded previews, not direct reads of the remote parquet image bytes. No full dataset was downloaded locally.

All 18 input/target pairs were opened and visually inspected in six contact sheets, with input, color target, grayscale target and amplified absolute-difference views. Numeric results are in [metrics.json](output/dataset-audit/metrics.json); stable retrieval identities in [audit-sample.json](manifests/audit-sample.json) (expiring signed preview URLs omitted); reproducible script: [audit_manga_previews.py](scripts/audit_manga_previews.py). Signed preview URLs can expire; use repo/revision/row IDs for durable identity.

This is a deliberately balanced convenience sample, not a random statistical quality estimate. Adjacent rows within each title are related and do not establish within-title diversity. No complete duplicate scan, provenance audit or original-edition comparison was conducted.

| Title | Zero-based rows | Visual assessment |
| --- | --- | --- |
| One Piece | 40–42 | Matching artwork, panel geometry and text. Bright colors; some sound effects deliberately colored. |
| Bleach | 650–652 | Matching artwork and text; clear character/background targets. |
| Naruto | 2000–2002 | Matching artwork; row 2001 includes diagrams/text, so it has limited semantic-coloring content. |
| Death Note | 3850–3852 | Matching artwork; restrained palettes, dialogue-heavy office scenes. |
| Hunter X Hunter | 7000–7002 | Matching artwork; strong palette changes across scene regions, including colored sound effects. |
| Shadows House | 11000–11002 | Matching artwork; very dark/textured scenes. Row 11002 is almost monochrome and text-heavy; flag for exclusion from a color-rich pilot, or keep separately as a preservation case. |

## Main finding: inputs appear to be desaturated color targets

All 18 previews are 1024×1024. Each B&W preview has equal R/G/B values throughout. Compared with a Pillow grayscale conversion of the paired color target:

- Mean absolute difference per image is **0.00024–0.28023 on a 0–255 scale**.
- **98.93–100% of pixels** differ by no more than 5 intensity levels.
- Edge-magnitude correlation is **0.99974–1.00000**.

These measurements plus visual agreement are very strong evidence that the sampled inputs are grayscale conversions of the colored images, rather than separately scanned original monochrome editions. Small differences are compatible with conversion/preview JPEG processing. This is an inference about sampled construction, not recovered author documentation or proof for all 11,920 pairs.

Therefore the baseline task should be stated as **reconstruct color from desaturated colored manga**. Success on these pairs does not establish success on original screentoned manga. A later original-B&W evaluation needs separately sourced inputs.

## Quality and preprocessing implications

- No visible pair mismatch, obvious displaced artwork or unreadable/corrupt image appeared in these 18 previews. This is not a full-dataset acceptance rate.
- Text and ink appear clear enough for the first experiment. Speech balloons generally remain neutral, but some sound effects and diagram backgrounds are intentionally colored. A blanket preserve-all-text mask would conflict with some targets.
- Images are square, while visible panel fragments run to image boundaries. They are already processed page imagery; original dimensions and whether cropping/resizing distorted aspect ratios remain unverified. Do not describe every row as an intact original page without checking source metadata.
- Do not crop or resize input and target independently. Retain a shared crop and use the same geometry.
- Hunter X Hunter comprises 6,141/11,920 rows (~51.5%) in the remote inventory. Balance the initial pilot across titles, and report title-specific validation performance.
- No chapter/page identity columns appear in the schema (`bw_image`, `color_image`, `title`, `tags`). Chapter-level splitting cannot be assumed possible from these columns alone. Avoid random row splits: related neighboring pages and possible alternate crops can leak across splits.

## Next bounded action

Prepare a split manifest before training or patch extraction. The simplest currently supported grouping is **title-level separation**, with an explicit held-out-title generalization goal. A chapter split needs additional reliable chapter/page metadata first. Keep validation and test titles distinct from training; inspect coverage before choosing the allocation. Confirm image-byte dimensions/conversion and scan duplicates on the server in that preparation step.

This audit authorizes no new pod spending by itself. The earlier 60-minute allowance was for the completed download-and-stop operation; the pod remains stopped.

## Contact sheets

Contact sheets and sampled images remain in the original local archive and are intentionally excluded from Git. Re-run the audit script to regenerate them.

Source: [MichaelP84/manga-colorization-dataset](https://huggingface.co/datasets/MichaelP84/manga-colorization-dataset), pinned revision above.
