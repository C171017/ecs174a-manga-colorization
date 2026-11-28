"""Standard-library importer for GitHub Actions and local verification."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import urllib.error
import urllib.parse
import urllib.request

SITE_URL = "https://ecs174.c171017.com"
LEGACY_SITE_URL = "https://ecs174a-manga-lab.c171017.chatgpt.site"


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class DashboardClient:
    def __init__(self, url=None, token=None):
        self.url = (url or os.environ.get("MANGA_LAB_URL") or SITE_URL).rstrip("/")
        parsed = urllib.parse.urlparse(self.url)
        self.local = parsed.hostname in ("localhost", "127.0.0.1")
        if parsed.username or parsed.password or parsed.query or parsed.fragment or parsed.path not in ("", "/"):
            raise ValueError("Dashboard URL must be a plain approved origin")
        if not ((self.local and parsed.scheme == "http") or self.url in (SITE_URL, LEGACY_SITE_URL)):
            raise ValueError("Refusing an unapproved dashboard origin")
        self.token = token or os.environ.get("MANGA_LAB_TOKEN")
        if not self.local and not self.token:
            raise ValueError("MANGA_LAB_TOKEN is required for hosted writes")
        self.opener = urllib.request.build_opener(NoRedirect)

    def request(self, path, body=None, mime="application/json"):
        headers = {"User-Agent": "MangaLab-Experiment-Importer/1.0"}
        if body is not None:
            headers["Content-Type"] = mime
        if self.token and not self.local:
            header = "OAI-Sites-Authorization" if self.url == LEGACY_SITE_URL else "Authorization"
            headers[header] = "Bearer " + self.token
        request = urllib.request.Request(self.url + path, data=body, headers=headers)
        try:
            with self.opener.open(request, timeout=90) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            # No response bodies/headers: hosted error pages may contain private data.
            raise RuntimeError(f"Dashboard request {path.split('?')[0]} failed: HTTP {error.code}") from None
        except urllib.error.URLError:
            raise RuntimeError("Dashboard is unavailable; retry this immutable export later") from None

    def import_directory(self, directory, *, allow_test_data=False):
        root = Path(directory).resolve()
        if allow_test_data and not self.local:
            raise ValueError("Integration-test imports are allowed only on localhost")
        pending = []
        for file in sorted(root.rglob("*.bundle.json")):
            bundle = json.loads(file.read_text())
            if not allow_test_data and any(
                run.get("notes", "").startswith("INTEGRATION TEST") for run in bundle.get("runs", [])
            ):
                raise ValueError("Test data cannot publish to the real dashboard")
            pending.append((file, bundle))
        if not pending:
            return {"imported": 0, "verified": 0, "architecturesVerified": 0}
        existing = self.request("/api/experiments")
        known_runs = {item["id"] for item in existing["runs"]}
        known_architectures = {item["id"] for item in existing["architectures"]}
        verified = set()
        verified_architectures = set()
        imported = 0
        while pending:
            progress = False
            for file, original in list(pending):
                architecture_ids = {item["id"] for item in original.get("architectures", [])}
                run_ids = {item["id"] for item in original.get("runs", [])}
                if any(
                    item.get("parentId") and item["parentId"] not in known_architectures | architecture_ids
                    for item in original.get("architectures", [])
                ) or any(
                    item.get("previousSnapshotId") and item["previousSnapshotId"] not in known_runs | run_ids
                    for item in original.get("runs", [])
                ):
                    continue
                bundle = copy.deepcopy(original)
                for run in bundle.get("runs", []):
                    for sample in run.get("samples", []):
                        for label in ("input", "prediction", "target"):
                            reference = sample[label]
                            if reference.startswith("https://") or reference.startswith("/api/assets?key="):
                                continue
                            asset = (file.parent / reference).resolve()
                            if not asset.is_relative_to(root) or not asset.is_file():
                                raise ValueError("Sample path escapes the export directory or is missing")
                            if asset.stat().st_size > 10_000_000:
                                raise ValueError("Sample exceeds the dashboard's 10 MB limit")
                            response = self.request("/api/assets", asset.read_bytes(), "application/octet-stream")
                            sample[label] = response["url"]
                encoded = json.dumps(bundle, allow_nan=False).encode()
                if len(encoded) > 8_000_000:
                    raise ValueError("Bundle exceeds the dashboard's 8 MB limit")
                self.request("/api/import", encoded)
                known_runs.update(run_ids)
                known_architectures.update(architecture_ids)
                verified.update(run_ids)
                verified_architectures.update(architecture_ids)
                pending.remove((file, original))
                imported += 1
                progress = True
            if not progress:
                raise ValueError("Missing parent architecture/previous snapshot, or a dependency cycle")
        readback = self.request("/api/experiments")
        persisted = {item["id"] for item in readback["runs"]}
        persisted_architectures = {item["id"] for item in readback["architectures"]}
        if not verified <= persisted or not verified_architectures <= persisted_architectures:
            raise RuntimeError("Dashboard import returned success but readback is missing records")
        return {"imported": imported, "verified": len(verified),
                "architecturesVerified": len(verified_architectures)}
