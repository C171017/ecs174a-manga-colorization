"""Publish only export files from a separate Git checkout; never force-push."""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path
from urllib.parse import urlparse

from .exporter import export_run

REPOSITORY = "https://github.com/C171017/ecs174a-manga-colorization.git"
BRANCH = "experiment-results"


def git(directory, *args, check=True):
    return subprocess.run(["git", "-C", str(directory), *args], capture_output=True, text=True, check=check)


def publish_run(run_id, *, uri=None, repository=REPOSITORY):
    parsed = urlparse(str(repository))
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("Repository URL must not contain credentials or query parameters")
    # Clone again after a race so each retry extends the newly published history.
    for attempt in range(3):
        with tempfile.TemporaryDirectory(prefix="manga-publish-") as temporary:
            checkout = (Path(temporary) / "repository").resolve()
            subprocess.run(["git", "clone", "--quiet", str(repository), str(checkout)],
                           check=True, capture_output=True, text=True)
            if git(checkout, "show-ref", "--verify", f"refs/remotes/origin/{BRANCH}", check=False).returncode == 0:
                git(checkout, "switch", "-c", BRANCH, "--track", "origin/" + BRANCH)
            else:
                git(checkout, "switch", "-c", BRANCH, "origin/main")
            path = export_run(run_id, checkout / "experiments/exports", uri=uri)
            relative = path.parent.relative_to(checkout)
            git(checkout, "add", "--", str(relative))
            if git(checkout, "diff", "--cached", "--quiet", check=False).returncode == 0:
                return {"changed": False, "branch": BRANCH, "snapshot": path.name}
            git(checkout, "-c", "user.name=Manga Lab Publisher",
                "-c", "user.email=manga-lab-publisher@users.noreply.github.com",
                "commit", "-m", f"Publish experiment snapshot {path.stem}")
            pushed = git(checkout, "push", "origin", f"HEAD:refs/heads/{BRANCH}", check=False)
            if pushed.returncode == 0:
                return {"changed": True, "branch": BRANCH, "snapshot": path.name}
            if not any(text in pushed.stderr for text in ("non-fast-forward", "fetch first", "cannot lock ref")):
                raise RuntimeError("GitHub publish failed; check authentication/network and retry")
    raise RuntimeError("Concurrent publishers changed the branch; retry later")
