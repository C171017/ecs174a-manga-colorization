# MLflow -> GitHub -> Manga Lab

Implemented November 5, 2026 (America/Los_Angeles). This integration uses the existing private Manga Lab Site and its unchanged v1 import contract. It does not replace the dashboard, provision a training machine, start cloud training, or transfer a dataset/checkpoint to GitHub.

## Current status

- Training Mac's initial `main` commit `6576d79` was cloned into a separate checkout.
- Existing dashboard source and lockfile are in `dashboard/`; copy provenance is in `manifests/dashboard-source-snapshot.json`. No dashboard UI/API behavior was changed. Existing `dashboard/docs/BUILD_STATUS.md` is historical; this document records the integration work.
- The implemented three-convolution diagnostic model has a separate architecture ID, `cnn-3-bias-v1`, with biases explicitly enabled (2,915 parameters). Its parent is the existing dashboard's proposed `cnn-3-v1`. This does not claim a real manga-trained model exists.
- A reusable logger/exporter, isolated Git publisher, import/readback client, and GitHub workflows are provided.
- Automatic hosted imports use the encrypted GitHub Actions secret `MANGA_LAB_TOKEN`, configured after explicit owner approval. The private Site's access settings are preserved. The hosted bootstrap imports the actual implemented architecture; synthetic QA runs stay on localhost.
- The repository still has no full manga trainer or applied training split. Add the hooks below to that trainer when implemented; keep unmeasured results unknown.

## Fixed visual previews (November 6 update)

The real-model preview hook and comparison gallery are now implemented. See [fixed image previews](PREVIEWS.md) for six seeded, frozen held-out examples, checkpoint-linked inference, latest-set logging, Results comparisons, and the explicit distinction between hosted and localhost imports. Production manga previews still require a real trainer, approved split, and trained checkpoint.

## Install on the training Mac

On a clean, idle checkout, pull the updated `main` branch. Do not pull into a running job's code directory. Use an isolated Git checkout/revision for each active job.

```sh
git pull --ff-only
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-tracking.lock.txt
python -m manga_tracking --help
```

Use Python 3.11+; the tracking lock records the exact dependencies tested on the dashboard Mac. Install the project's data/PyTorch requirements separately for the chosen hardware. The tracker installation intentionally does not install PyTorch or download a dataset. GitHub Actions also runs the tracking tests on Python 3.12.

Without `MLFLOW_TRACKING_URI`, the logger creates a local SQLite store at `.training-state/mlflow.db`, with artifacts under `.training-state/artifacts/`. Run from the repository root. All of that state is ignored by Git. An explicit `MLFLOW_TRACKING_URI` can select a different absolute SQLite location or a separately configured HTTP tracking server. The GitHub-based flow needs no shared SSD or inbound network access to the training Mac.

## Hook into a real trainer

This is a hook example, **not an executable manga trainer**. Use actual dataset/split IDs, the exact model architecture, and measured losses. If model code, normalization, activation, loss definition, or topology changes, save a corresponding new architecture version instead of rewriting one already imported.

```python
import json
from pathlib import Path
from manga_tracking.logger import MangaRun

architecture = json.loads(Path("architectures/cnn-3-bias-v1.json").read_text())
with MangaRun(
    architecture=architecture,
    dataset_version=dataset_manifest_id,
    split_version=split_manifest_id,
    seed=seed,
    hyperparameters={"optimizer": "Adam", "learning_rate": learning_rate},
    name=experiment_name,
) as record:
    print("MLflow run ID:", record.id, flush=True)
    for epoch in range(epochs):
        train_loss = train_one_epoch(...)
        validation_loss = validate(...)
        record.log_losses(epoch, train=train_loss, validation=validation_loss)
        if should_save_checkpoint:
            save_actual_checkpoint(checkpoint_path)
            reference = record.log_checkpoint(checkpoint_path)
            record.log_evaluation(
                "mse", validation_loss,
                definition="Mean squared RGB error; normalized range [0,1]; mean over all pixels and validation images",
                split="validation", dataset_version=dataset_manifest_id,
                checkpoint=reference, step=epoch,
            )
```

Only use that evaluation definition if it matches the real loader and aggregation. Save model/optimizer/seed/preprocessing state needed for reproduction in the actual checkpoint. `log_checkpoint` copies the file into a content-addressed MLflow artifact directory; overwriting a local filename later does not change an old reference. These weights do not enter GitHub or the dashboard database.

Use `record.log_sample(sample_id, input=path, prediction=path, target=path, dataset_version=..., split="validation", checkpoint=reference)` for aligned PNG/JPEG/WebP trios. Use a new sample ID for a new checkpoint association. Samples must belong to the exact recorded checkpoint and split. The logger cannot prove the images are aligned or the architecture JSON matches the executed model; the training code must ensure that.

The context manager records FINISHED or FAILED. Exporting FINISHED as a completed dashboard run requires dataset version, split version, and an actual logged checkpoint. Diagnostically successful execution alone is insufficient.

## Inspect/export before publishing

```sh
python -m manga_tracking export --run-id RUN_ID --output .training-state/review
```

This writes `.training-state/review/RUN_ID/*.bundle.json`, `latest.json`, and content-addressed sample images. The exporter retains complete curves to date and links each new snapshot to the prior one. Re-exporting unchanged evidence produces the same snapshot ID/file. Loss steps are sorted, and a repeated logged step uses its latest value. More than 20,000 curve steps or oversized imports fail explicitly instead of silently dropping data.

Keep the export directory/history intact. The dashboard rejects conflicting content under an existing architecture/snapshot ID. A `runs:/...` checkpoint URI identifies an artifact in the source MLflow store; it is not an assurance that another Mac can download the weights. Keep that store/checkpoints backed up separately.

## Automatic publishing after activation

First authenticate Git on the training Mac with a GitHub account that can push to this private repository. GitHub CLI authentication and the browser's GitHub login are separate. No access token belongs in a remote URL, script, or configuration file.

Run the publisher in a separate terminal/process alongside training:

```sh
python -m manga_tracking sync --run-id RUN_ID --watch --interval 60
```

One-shot/retry:

```sh
python -m manga_tracking sync --run-id RUN_ID
```

The publisher clones into a temporary, separate checkout, extends `experiment-results`, commits only this run's export directory, and pushes normally. It never checks out/pulls/commits inside the training job's checkout and never force-pushes. It retries concurrent branch updates; watch mode retries network failures after the interval. The durable source remains local MLflow, so the next attempt can regenerate the complete latest curve. Watch mode exits after a successful final FINISHED/FAILED/KILLED snapshot. Stop it with Ctrl-C when desired.

`.github/workflows/import-experiments.yml` runs for exported snapshots pushed to `experiment-results`, or by manual dispatch. It reads importer code from `main`, imports ancestors before their descendants, uploads images, and verifies snapshot IDs through `/api/experiments`. Replaying an export is safe under the existing dashboard's immutable import rules. Failed actions remain visible and can be rerun; source-branch CI passing does not prove a hosted import succeeded.

The workflow uses Python's standard library and a read-only GitHub repository token. Its private Site service credential is read from the encrypted Actions secret, sent only to the exact existing Site, and never printed. That credential authorizes private Site access and was transferred with explicit owner approval. Missing credentials cause a clear failure; the code does not weaken the Site's private audience.

No recurring Codex task, GitHub schedule, background watcher, or actual training job was started by this setup. The training Mac starts its own publisher when a real run is ready.

## Local verification

```sh
python -m unittest discover -s tests -v
```

These checks exercise a real temporary MLflow SQLite store, running/failed/completed snapshots, checkpoint content identity, sample exports, diagnostic rejection, an actual local bare Git remote, repeat publishing, import dependency ordering, origin restrictions, and missing readback failures.

With a separately initialized local dashboard dev server at `http://127.0.0.1:5173`:

```sh
python scripts/verify_tracking_pipeline.py
```

That smoke check creates only explicitly labelled synthetic QA records on localhost. It checks two linked snapshots, the real Zod/API validation, image upload/readback, and unchanged hashes/timestamps after reimport. It refuses hosted test writes. QA files remain in ignored `.training-state/qa/`; they are never pushed as real findings.

Optional existing environment benchmark logging (requires the hardware-appropriate PyTorch environment):

```sh
python runpod/check_environment.py --device mps --size 16 --batch 1 --warmup 0 --steps 1 --output diagnostics/mps-smoke.json --mlflow
```

Timing excludes MLflow logging. The run goes to `manga-environment-diagnostics` with `manga.kind=diagnostic`; the exporter refuses to publish it as a colorization experiment. Logging failure retains the original benchmark result and reports a warning.

## References

- [MLflow tracking](https://mlflow.org/docs/latest/ml/tracking/)
- [MLflow tracking server and remote artifact transport](https://mlflow.org/docs/latest/self-hosting/architecture/tracking-server/)
- Existing dashboard contract: `dashboard/docs/INTEGRATION.md` and `dashboard/lib/contract.ts`.
