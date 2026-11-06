# Automatic real-preview collection

## Enabled on the dashboard Mac

`com.mangalab.runpod-sync` is a per-user LaunchAgent. It runs at login and every 60 seconds, collecting completed real training sessions from the configured sources. Manga Lab refreshes saved data every 15 seconds while visible. Transfer time is additional.

The initial configured source is the training Mac's archived runs under `manga-baseline`, `manga-variant-b`, `manga-variant-c`, and `manga-leaky-a`. SSH uses the existing `macbook-pro` alias and credentials. The collector does not start, stop or rent a GPU.

**Direct RunPod pickup is not yet enabled.** The existing pods have no configured SSH access, and their supervisors package results and stop the pod without downloading them. A direct connection or an upload hook must be installed while the chosen pod is running, before claiming automatic RunPod-to-dashboard delivery. The archive collector alone cannot retrieve files left solely on a stopped pod.

## Files and behavior

- `scripts/sync_runpod_sessions.py`: scans configured SSH sources, downloads compact verified packets, exports them, and imports them into localhost.
- `scripts/export_runpod_session.py`: validates checkpoint/config/split/epoch identity and extracts recorded image triptychs. Supports the existing 3-convolution 3×3 and 5×5 variants.
- `.training-state/automatic-sync/config.json`: machine-local source configuration; not committed.
- `.training-state/automatic-sync/status.json`: latest check, imported sessions and errors.
- `.training-state/automatic-sync/receipts.json`: successful imports only. Failed transfers or imports retry on later checks.
- `.training-state/automatic-sync/agent*.log`: local service output.
- `~/Library/LaunchAgents/com.mangalab.runpod-sync.plist`: installed user agent.

An exclusive lock prevents overlapping scans. Only sessions with `status=complete`, a selected checkpoint and matching validation previews are imported. Checkpoint metadata and weight topology must match the recorded configuration. The collector does not train, infer new images, alter numeric metrics, or import diagnostic fixtures. Display copies are compressed; source and transport hashes are retained. Models, datasets and credentials remain outside Git.

The dashboard server and relevant source computer must be available. Sleeping/offline machines delay synchronization; later checks retry. This collector targets the local dashboard database; the hosted site's existing GitHub/MLflow publisher is a separate path.

## Check or run manually

```sh
python scripts/sync_runpod_sessions.py --config .training-state/automatic-sync/config.json
launchctl print gui/$(id -u)/com.mangalab.runpod-sync
```

Changing training topology produces a separate architecture entry. A new completed session on an existing topology creates an immutable run snapshot. The original one-off C32 archive entry is preserved.
