#!/usr/bin/env python3
"""Run on RunPod: download the selected dataset to persistent storage only.

Requires huggingface_hub from PyPI. Does not load/execute dataset code or train.
"""
import argparse
import hashlib
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

REPO = "MichaelP84/manga-colorization-dataset"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/workspace/manga-colorization"))
    args = parser.parse_args()
    root = args.root.resolve()
    if not root.is_relative_to(Path("/workspace")) or not Path("/workspace").is_mount():
        raise SystemExit("Refusing download: /workspace must be a mounted persistent volume.")

    from huggingface_hub import HfApi, snapshot_download

    root.mkdir(parents=True, exist_ok=True)
    destination = root / "datasets" / "manga-colorization-dataset"
    destination.mkdir(parents=True, exist_ok=True)
    manifest_path = destination / "download-manifest.json"
    previous = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    # Keep a retry pinned to the same revision if an earlier attempt recorded one.
    revision = previous.get("revision") if previous.get("repo_id") == REPO else None
    info = HfApi().dataset_info(REPO, revision=revision, files_metadata=True)
    files = [f for f in info.siblings if f.rfilename.endswith(".parquet") or f.rfilename in {"README.md", ".gitattributes"}]
    if not files or not any(f.rfilename.endswith(".parquet") for f in files):
        raise SystemExit("Dataset has no expected parquet shards; inspect the upstream layout.")
    if any(f.size is None for f in files):
        raise SystemExit("Missing file size metadata; storage requirement cannot be checked.")
    total = sum(f.size for f in files)
    existing = sum(min((destination / f.rfilename).stat().st_size, f.size)
                   for f in files if (destination / f.rfilename).is_file())
    free = shutil.disk_usage(destination).free
    required = total - existing + 2 * 1024**3
    if free < required:
        raise SystemExit(f"Insufficient free space: {free:,} bytes available, {required:,} required.")
    manifest = {
        "repo_id": REPO, "revision": info.sha, "destination": str(destination),
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "expected_bytes": total, "status": "downloading",
        "files": [{"path": f.rfilename, "bytes": f.size,
                   "sha256": getattr(f.lfs, "sha256", None)} for f in files],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"Downloading {REPO}@{info.sha}: {total / 1e9:.2f} GB to {destination}", flush=True)
    snapshot_download(repo_id=REPO, repo_type="dataset", revision=info.sha,
                      local_dir=str(destination), allow_patterns=[f.rfilename for f in files],
                      max_workers=2)
    for item in manifest["files"]:
        path = destination / item["path"]
        if path.stat().st_size != item["bytes"]:
            raise RuntimeError(f"Size mismatch: {item['path']}")
        if item["sha256"]:
            with path.open("rb") as handle:
                digest = hashlib.file_digest(handle, "sha256").hexdigest()
            if digest != item["sha256"]:
                raise RuntimeError(f"SHA256 mismatch: {item['path']}")
        print(f"Verified {item['path']}", flush=True)
    manifest["status"] = "complete"
    manifest["completed_utc"] = datetime.now(timezone.utc).isoformat()
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"COMPLETE: {manifest_path}", flush=True)


if __name__ == "__main__":
    main()
