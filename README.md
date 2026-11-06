# ECS 174A — Manga colorization

Private final-project repository for paired grayscale-to-color manga experiments. The immediate baseline is a three-convolution CNN (1→16→16→3), separate from the original proposal's larger U-Net ambition. **This snapshot contains data preparation, an audit, and diagnostic model code; it does not yet contain a full manga trainer, evaluation CLI, or inference app.**

November 6 update: the existing RunPod C32 run was located in the training Mac's saved artifacts. Its selected checkpoint and real manga comparisons can now be imported into local Manga Lab; see [archived RunPod previews](docs/RUNPOD_PREVIEWS.md). The full GPU trainer remains in its separate working project.

## Structure

| Path | Contents |
| --- | --- |
| `scripts/` | Persistent-volume downloader and 18-pair preview audit |
| `TensorDock/` | Pinned dataset inventory/card and legacy RTX 5090 preparation + loader/backprop smoke check |
| `runpod/check_environment.py` | CPU/MPS/CUDA synthetic environment benchmark; not a manga-quality experiment |
| `manifests/` | Stable audit row IDs, historical synthetic measurement, import provenance |
| `output/dataset-audit/metrics.json` | Small measured audit summary; image outputs excluded |
| `Manga colorization - *.md` | Workflow, research, audit findings and proposed split decisions |
| `output/submissions/` | Original one-page project proposal only |
| `dashboard/` | Existing Manga Lab source, versioned architecture/run contract, and image/import APIs |
| `architectures/` | Versioned architecture descriptions; implemented diagnostic CNN is distinct from the proposal |
| `manga_tracking/` | MLflow logger, immutable bundle exporter, isolated Git publisher, and dashboard importer |
| `docs/PREVIEWS.md` | Fixed held-out image selection, actual-model inference hook, and visual comparison setup |
| `docs/RUNPOD_PREVIEWS.md` | Verified import of the existing C32 GPU checkpoint and real validation comparisons |
| `docs/AUTOMATIC_PREVIEW_SYNC.md` | Background archive collector, current activation status, and direct-pod setup requirement |
| `docs/TRACKING.md` | Training hooks, synchronization commands, verification, and remaining activation step |

## Environment

Use Python **3.11+**. These are new minimal direct-dependency files; no existing project dependency lockfile or manga notebook was found. Install and lock versions for the chosen training machine before controlled experiments.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-data.txt
# Optional diagnostic/model code (choose the official CUDA wheel build on NVIDIA):
python -m pip install -r requirements-smoke.txt
```

No credential file is required for the current public, ungated dataset. Use existing GitHub authentication for cloning/pushing. Never store access tokens, private keys or signed service URLs in Git.

## Dataset preparation

Selected source: `MichaelP84/manga-colorization-dataset`, pinned inventory revision `a4f5be088cc1c47460f0bc07cafe8328e4ac8897`, 11,920 pairs / six titles / about 21.2 GB. Pairing and image usage terms are poorly documented. The audit's 18 sampled inputs appear to be desaturated targets; original-B&W manga needs separate evaluation.

On an **already authorized remote persistent volume**, the RunPod downloader writes beneath `/workspace/manga-colorization`:

```sh
python scripts/download_manga_dataset.py --root /workspace/manga-colorization
```

It requires `/workspace` to be a mounted volume. It pins the revision returned by the API on the first run and reuses that recorded revision on retries; it does not accept a revision flag. Compare the resulting manifest against the pinned inventory above before using it for reproduction. It never starts a pod or training. Existing downloaded shards should be reused rather than downloaded again.

The alternative legacy preparation script is **specific to exactly one visible RTX 5090** and includes image decoding plus a loader/backward smoke check:

```sh
python TensorDock/prepare_dataset.py --root /path/to/manga-data --metadata TensorDock/dataset-metadata.json
```

This pins the recorded revision and downloads into `<root>/raw`. Do not use this hardware-specific command on a Mac or RTX 4090. It resizes sample pairs only for the smoke check; it is not the production training loader.

Regenerate the bounded preview audit from the repository root:

```sh
python scripts/audit_manga_previews.py
```

That script fetches 18 public preview pairs and writes ignored images/retrieval responses under `output/dataset-audit/`. It requires the macOS Helvetica font path; use a Mac for this unchanged imported script. Metrics are tracked, so review their diff after rerunning.

## Training and evaluation status

This checkout does not contain the full remote manga trainer or a final-test evaluation command. The separate RunPod project completed a C32 run using a recorded split manifest and validation checkpoint selection; [its archived results](docs/RUNPOD_PREVIEWS.md) are available to the local dashboard. The [workflow](Manga%20colorization%20-%20workflow.md) describes the original planning context.

Keep all **878 Bleach pairs reserved for final desaturation testing**. The archived C32 run records its applied split by manifest hash; earlier planning allocations remain in the split proposal. Split source groups before crops; chapter IDs are absent from the supplied schema. Keep original-B&W validation/test results separate from desaturated-input results.

Optional tiny synthetic diagnostic (no manga dataset, one optimization step):

```sh
python runpod/check_environment.py --device cpu --size 16 --batch 1 --warmup 0 --steps 1 --output diagnostics/cpu-smoke.json
```

Use `--device mps` or `--device cuda` with an appropriate environment for hardware measurements. Historical RTX 4090 timing in `manifests/rtx4090-synthetic-benchmark.json` excludes loading/validation/saving and does not measure colorization quality.

## Synchronization and next integration

GitHub holds code, small manifests/configurations and findings. Datasets, weights, large artifacts, local MLflow databases and credentials stay outside Git. The **existing Manga Lab dashboard** is included under `dashboard/`, with the MLflow publishing/import setup described below. No replacement dashboard is added.

This repository imports no unrelated coursework or history from the older public `ecs174a-final-project` repository. Original working folders and running jobs are left untouched.

## MLflow and Manga Lab

The initial push has been pulled into the dashboard Mac's new checkout. The existing Manga Lab source is now under `dashboard/`; its original checkout and hosted Site identity are preserved. The training adapter and GitHub-based publishing/import workflow are implemented. See [tracking setup](docs/TRACKING.md).

```sh
python -m pip install -r requirements-tracking.lock.txt
python -m manga_tracking --help
```

The optional `--mlflow` flag on `runpod/check_environment.py` records a separate hardware diagnostic after timing; it cannot publish as a training-quality result. The separate RunPod trainer still needs to call the provided `MangaRun` hooks for live tracking; importing its existing archive does not add that connection.

Training writes to a local MLflow store. A separate publisher exports small immutable snapshots to `experiment-results`; GitHub Actions imports them into the existing private dashboard and reads them back. The required `MANGA_LAB_TOKEN` repository secret is configured after explicit owner approval. Local end-to-end verification uses labelled synthetic records; hosted bootstrap imports register the actual implemented architecture without inventing training results.
