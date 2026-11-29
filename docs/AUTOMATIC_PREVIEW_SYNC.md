# Automatic real-preview collection

## Enabled on the dashboard Mac

`com.mangalab.runpod-sync` is a per-user LaunchAgent. It runs at login and every 30 seconds, collecting completed real training sessions from the configured sources. Manga Lab refreshes saved data every 15 seconds while visible. Transfer time is additional.

The initial configured source is the training Mac's archived runs under `manga-baseline`, `manga-variant-b`, `manga-variant-c`, and `manga-leaky-a`. SSH uses the existing `macbook-pro` alias and credentials. The collector does not start, stop or rent a GPU.

**Direct C32 RunPod pickup is enabled and tested.** The collector uses that pod's existing authenticated Jupyter connection. Its credential is stored only in the ignored local configuration, with mode 0600. It collects completed runs from `experiment-3-lab/runs`, validates and imports the packet, then writes a matching delivery acknowledgement to the pod. A real C32 import and acknowledgement handshake passed without training.

The C32 launcher's completion wrapper is installed both on the persistent pod volume and in the training Mac's source. The launcher calls `python -m manga_sync_runner train` instead of invoking the trainer directly. The wrapper runs the original trainer unchanged, then waits at most 75 seconds for delivery, never beyond the training deadline minus 15 seconds. Failure retains the run on persistent storage and does not suppress normal shutdown. The original trainer SHA256 remains `b7c216afe1a8d14ce3e2a0796b2a0ebe929d236468d0d7c2cdb1a51db96c9495`, preserving existing checkpoint resume compatibility. Launcher backups are preserved. Other pods require their own connection and completion wrapper; the archive fallback remains enabled for the configured Mac folders.

The setup pod used CPU-only mode at the displayed $0.45/hour rate for approximately nine minutes across two short checks, within the approved $0.15 cap. No training was started. The local collector does not automatically start stopped pods.

## Files and behavior

- `scripts/sync_runpod_sessions.py`: scans configured SSH sources, downloads compact verified packets, exports them, and imports them into localhost.
- `scripts/export_runpod_session.py`: validates checkpoint/config/split/epoch identity and extracts recorded image triptychs. Supports the existing 3-convolution 3×3 and 5×5 variants.
- `scripts/jupyter_transport.py`: bounded authenticated collection, with temporary kernel cleanup.
- `scripts/preview_completion_hook.py`: bounded completion-to-delivery handshake.
- `scripts/manga_sync_runner.py`: trainer wrapper preserving original source hashes and exit behavior.
- `scripts/install_preview_hook.py`: idempotent wrapper/launcher installation with backups.
- `requirements-sync.txt`: optional synchronization dependencies.
- `.training-state/automatic-sync/config.json`: machine-local source configuration; not committed.
- `.training-state/automatic-sync/status.json`: latest check, imported sessions and errors.
- `.training-state/automatic-sync/receipts.json`: successful imports only. Failed transfers or imports retry on later checks.
- `.training-state/automatic-sync/agent*.log`: local service output.
- `~/Library/LaunchAgents/com.mangalab.runpod-sync.plist`: installed user agent.

An exclusive lock prevents overlapping scans. Only sessions with `status=complete`, a selected checkpoint and matching validation previews are imported. Checkpoint metadata and weight topology must match the recorded configuration. The collector does not train, infer new images, alter numeric metrics, or import diagnostic fixtures. Display copies are compressed; source and transport hashes are retained. Models, datasets and credentials remain outside Git.

The dashboard server and dashboard Mac must be available when training completes. Sleeping/offline machines delay synchronization; later checks retry when the pod is accessible again. A stopped pod cannot serve files. A migrated pod or changed Jupyter token requires updating its local connection configuration. This collector targets the local dashboard database; the hosted site's existing GitHub/MLflow publisher is a separate path.

## Visual scoring on the model tree

The loopback development dashboard starts a Node reviewer alongside Vite. It checks committed snapshots every 30 seconds and catches up after restarts. It uses FFmpeg and the signed-in Codex CLI with GPT-6.2 Sol. To use the OpenAI Responses API directly, set the server environment variable `MANGA_OPENAI_API_KEY` before starting the reviewer. Keep this dedicated project secret outside the browser and Git. Both paths send the same anonymous image triptychs and use the same four 0–25 criteria. Set `MANGA_VISUAL_REVIEW=off` to disable the development worker.

For a hosted dashboard, deploy the API and run the following process on an always-on backend with Node 22.13+, FFmpeg and either the project API key or a Codex sign-in. Set `MANGA_LAB_TOKEN` for dashboard writes. An optional `--once` pass processes the backlog and exits. External HTTPS image hosts require an explicit comma-separated `MANGA_REVIEW_IMAGE_ORIGINS` allowlist. Uploaded dashboard assets work by default.

```sh
node --experimental-strip-types dashboard/scripts/review-models.mjs https://ecs174.c171017.com
```

The reviewer matches validation samples to the snapshot’s dataset and checkpoint. It uses six fixed source pages (rows 70–75 of group 1 in shard 36). Fewer benchmark pages produce a provisional score. If the benchmark is unavailable, up to six alternate validation pages receive a provisional score marked “alt.” A snapshot without eligible images stays unscored. A later immutable snapshot with more images is evaluated independently. Each review stores the per-page component grades under its rubric/model version and summarizes them with the rounded mean of the page totals. The dashboard claims work atomically and expires interrupted claims to allow retries.

The version tree displays the validation loss for the selected best checkpoint. Its borders scale from green to coral across runs with comparable unclipped RGB MAE on the same validation split. Metrics on a different scale, such as cross-entropy, retain a gray border and show their recorded value.

## Check or run manually

```sh
python scripts/sync_runpod_sessions.py --config .training-state/automatic-sync/config.json
launchctl print gui/$(id -u)/com.mangalab.runpod-sync
```

Changing a supported training topology produces a separate architecture entry. A new completed session on an existing topology creates an immutable run snapshot. The original one-off C32 archive entry is preserved. The exporter supports recorded ReLU and LeakyReLU TinyCNN variants, including the recorded negative slope in the architecture identity. Other hidden activations require an adapter and fail safely rather than being mislabeled.

## November 6 freshness repair

The newer completed LeakyReLU run is imported with all ten epoch records, 46,280 updates, best epoch five, validation MAE `0.025015336362335928`, and five available selected-checkpoint previews. One of six source PNGs is missing from the training Mac archive. Missing images no longer block numeric history: the dashboard reports available/expected counts, and the collector's session signature changes when an absent preview appears. Source packets retain hashes and an explicit missing-file list. Changes to the exporter also refresh cached sessions without downloading their images again.

Historical A/B report entries are separately labeled. B has ten epoch values transcribed from its live monitor and rounded to seven decimal places; A has only summary results locally, so its loss history remains empty. The importer does not invent a curve, checkpoint verification or missing images. The original full archives remain on stopped RunPod volumes; no GPU was started for this repair.

The viewer defaults to following the latest saved snapshot while retaining historical selections. Loss labels distinguish training L1 from validation MAE; B's reported curve uses an epoch axis. Database polling timestamps are not presented as proof that a stopped source is live.
