# Dataset acquisition record

Historical run completed November 5, 2026. Dataset downloaded, verified, and pod stopped after the operation. Current remote state has not been queried during this repository import.

- Source: https://huggingface.co/datasets/MichaelP84/manga-colorization-dataset
- Revision: `a4f5be088cc1c47460f0bc07cafe8328e4ac8897`.
- 43 parquet shards: **21,164,532,246 bytes**; 11,920 rows.
- Including README and .gitattributes: **21,164,534,953 bytes**.
- Every shard size and published LFS SHA256 checked during the recorded remote download.
- Schema: `bw_image`, `color_image`, `title`, `tags`.
- Persistent destination: `/workspace/manga-colorization/datasets/manga-colorization-dataset`.
- Remote receipts: `download-manifest.json` (complete) and `download-receipt.json` in that destination. Full remote receipts were not available locally for this import.
- Reusable downloader: [scripts/download_manga_dataset.py](scripts/download_manga_dataset.py). It is a fuller reusable variant, not the exact historically deployed script.
- Pinned upstream inventory and published hashes: [TensorDock/dataset-metadata.json](TensorDock/dataset-metadata.json).

| Actual title value | Rows |
| --- | ---: |
| One Piece - Digital Colored Comics | 400 |
| Bleach - Digital Colored Comics | 878 |
| Naruto Full Color! | 2,474 |
| Death Note [Colored Edition] | 258 |
| Hunter x Hunter Full Color | 6,141 |
| Shadows House - Digital Colored Comics | 1,769 |
| **Total** | **11,920** |


These are title labels, not verified coloring provenance. Hunter × Hunter supplies 51.5% of rows. The publisher's single `train` partition is not our train/validation/test allocation. See the [audit](Manga%20colorization%20-%20initial%20dataset%20audit.md) and [split proposal](Manga%20colorization%20-%20split%20proposal.md).

Raw files, images, account identifiers, console URLs, connection details, billing records and local screenshots are excluded. This record does not authorize starting paid compute.
