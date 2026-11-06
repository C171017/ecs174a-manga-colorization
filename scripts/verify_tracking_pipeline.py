"""Local-only MLflow -> exports -> real Manga Lab API smoke verification.

Creates clearly labelled synthetic QA records only. Never accepts a hosted origin.
Run from the repository root with the dashboard dev server on localhost.
"""
import argparse
import base64
import copy
import json
from pathlib import Path
import sys
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from manga_tracking.delivery import DashboardClient
from manga_tracking.exporter import export_run
from manga_tracking.logger import MangaRun


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dashboard-url", default="http://127.0.0.1:5173")
    args = parser.parse_args()
    client = DashboardClient(args.dashboard_url)
    if not client.local:
        parser.error("This verification writes test records and must use localhost")
    identity = "qa-" + uuid.uuid4().hex[:12]
    root = (Path(".training-state/qa") / identity).resolve()
    root.mkdir(parents=True)
    architecture = copy.deepcopy(json.loads(Path("architectures/cnn-3-bias-v1.json").read_text()))
    architecture.update(id=identity, name="LOCAL INTEGRATION TEST — not a manga experiment",
                        description="Synthetic pipeline verification only; no manga training happened.")
    uri = "sqlite:///" + str(root / "mlflow.db")
    run = MangaRun(architecture=architecture, dataset_version="synthetic-qa-only",
                   split_version="synthetic-qa-only", seed=174, uri=uri,
                   kind="integration-test", experiment="local-pipeline-qa")
    run.log_losses(0, train=0.9, validation=0.95)
    export_run(run.id, root / "exports", uri=uri, include_test_runs=True)
    checkpoint = root / "qa-checkpoint.bin"
    checkpoint.write_bytes(b"LOCAL TEST FIXTURE; not trained model weights")
    run.log_checkpoint(checkpoint)
    image = root / "qa.png"
    image.write_bytes(base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRZkAAAAASUVORK5CYII="))
    run.log_sample("qa-pair", input=image, prediction=image, target=image,
                   dataset_version="synthetic-qa-only", split="validation")
    run.log_evaluation("qa_mse", 0.1, definition="Synthetic fixture constant; not a model-quality measurement",
                       split="validation", dataset_version="synthetic-qa-only")
    run.log_losses(1, train=0.7, validation=0.8)
    run.finish()
    final_path = export_run(run.id, root / "exports", uri=uri, include_test_runs=True)
    result = client.import_directory(root / "exports", allow_test_data=True)
    assert result == {"imported": 2, "verified": 2, "architecturesVerified": 1}, result
    saved = [r for r in client.request("/api/experiments")["runs"] if r["runId"] == "mlflow-" + run.id]
    before = {r["id"]: (r["_hash"], r["_savedAt"]) for r in saved}
    client.import_directory(root / "exports", allow_test_data=True)
    again = [r for r in client.request("/api/experiments")["runs"] if r["runId"] == "mlflow-" + run.id]
    assert before == {r["id"]: (r["_hash"], r["_savedAt"]) for r in again}
    final_id = json.loads(final_path.read_text())["runs"][0]["id"]
    final = next(r for r in again if r["id"] == final_id)
    assert final["status"] == "completed" and len(final["history"]) == 2
    with client.opener.open(client.url + final["samples"][0]["input"], timeout=30) as response:
        assert response.read() == image.read_bytes()
    print(json.dumps({"result": "PASS", "scope": "localhost only; synthetic QA records",
                      "runId": run.id, "snapshots": len(again), "status": final["status"],
                      "checks": ["real MLflow SQLite", "architecture contract", "linked snapshots",
                                 "image upload/readback", "completed provenance", "idempotent retry"]}, indent=2))


if __name__ == "__main__":
    main()
