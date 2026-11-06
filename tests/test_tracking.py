"""Real local MLflow, immutable exports, isolated Git publication, and importer failures."""
import base64
import copy
import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from manga_tracking.delivery import DashboardClient
from manga_tracking.exporter import export_run
from manga_tracking.logger import MangaRun, log_diagnostic
from manga_tracking.publisher import publish_run

ARCHITECTURE = {
    "id": "qa-synthetic-v1", "name": "INTEGRATION TEST — not a trained manga model",
    "createdAt": "2026-11-06T06:00:00.000Z", "status": "implemented",
    "description": "Synthetic fixture used only to test the tracking/import pipeline.",
    "nodes": [{"id": "input", "label": "Test input", "type": "input", "shape": [1, 1, 1]}],
    "edges": [],
}
PNG = base64.b64decode("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mP8/x8AAwMCAO+jRZkAAAAASUVORK5CYII=")


class TrackingTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temporary = tempfile.TemporaryDirectory(prefix="manga-tracking-test-")
        cls.root = Path(cls.temporary.name)
        cls.uri = "sqlite:///" + str(cls.root / "test.db")
        cls.cwd = Path.cwd()
        os.chdir(cls.root)

    @classmethod
    def tearDownClass(cls):
        os.chdir(cls.cwd)
        cls.temporary.cleanup()

    def make_run(self, kind="integration-test"):
        return MangaRun(architecture=copy.deepcopy(ARCHITECTURE),
                        dataset_version="qa-fixture", split_version="qa-only",
                        seed=174, hyperparameters={"learning_rate": 0.001, "bias": True},
                        uri=self.uri, kind=kind, experiment="qa-only")

    def checkpoint(self, run):
        path = self.root / "fake-checkpoint.bin"
        path.write_bytes(b"TEST FIXTURE ONLY; not model weights")
        return run.log_checkpoint(path)

    def test_snapshot_retry_resume_and_completed_provenance(self):
        run = self.make_run()
        run.log_losses(0, train=0.9)
        output = self.root / "snapshot-test"
        first = export_run(run.id, output, uri=self.uri, include_test_runs=True)
        self.assertEqual(first, export_run(run.id, output, uri=self.uri, include_test_runs=True))
        run.log_losses(0, train=0.8, validation=0.85)
        run.log_losses(1, train=0.7)
        second = export_run(run.id, output, uri=self.uri, include_test_runs=True)
        bundle = json.loads(second.read_text())
        record = bundle["runs"][0]
        self.assertEqual(record["previousSnapshotId"], json.loads(first.read_text())["runs"][0]["id"])
        self.assertEqual(record["history"], [{"step": 0, "train": 0.8, "validation": 0.85}, {"step": 1, "train": 0.7}])
        with self.assertRaisesRegex(ValueError, "Only training"):
            export_run(run.id, output, uri=self.uri)
        run.finish()
        with self.assertRaisesRegex(ValueError, "Completed export"):
            export_run(run.id, output, uri=self.uri, include_test_runs=True)

    def test_checkpoint_identity_and_samples(self):
        run = self.make_run()
        original = self.checkpoint(run)
        path = self.root / "fake-checkpoint.bin"
        path.write_bytes(b"ANOTHER TEST CHECKPOINT")
        updated = run.log_checkpoint(path)
        self.assertNotEqual(original, updated)
        image = self.root / "test.png"
        image.write_bytes(PNG)
        run.log_sample("qa-pair", input=image, prediction=image, target=image,
                       dataset_version="qa-fixture", split="validation")
        run.log_evaluation("mse", 0.1, definition="Synthetic test fixture, not a measured model result",
                           split="validation", dataset_version="qa-fixture")
        run.finish()
        path = export_run(run.id, self.root / "sample-test", uri=self.uri, include_test_runs=True)
        record = json.loads(path.read_text())["runs"][0]
        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["metrics"][0]["checkpoint"], updated)
        sample = record["samples"][0]
        self.assertEqual(sample["checkpoint"], updated)
        self.assertEqual((path.parent / sample["input"]).read_bytes(), PNG)
        self.assertEqual(len(list((path.parent / "assets").iterdir())), 1)

    def test_failed_runs_and_invalid_measurements(self):
        run = self.make_run()
        with self.assertRaises(ValueError):
            run.log_losses(0, train=float("nan"))
        run.finish(failed=True)
        path = export_run(run.id, self.root / "failed-test", uri=self.uri, include_test_runs=True)
        self.assertEqual(json.loads(path.read_text())["runs"][0]["status"], "failed")

    def test_diagnostics_do_not_publish_as_training(self):
        run_id = log_diagnostic({"kind": "synthetic_environment_benchmark", "milliseconds_per_step": 3}, uri=self.uri)
        with self.assertRaisesRegex(ValueError, "Only training"):
            export_run(run_id, self.root / "diagnostic-test", uri=self.uri, include_test_runs=True)

    def test_isolated_git_publish_and_retry(self):
        # Mark this fixture as training only inside a local bare test remote;
        # the importer still rejects its explicit INTEGRATION TEST notes.
        run = self.make_run()
        run.client.set_tag(run.id, "manga.kind", "training")
        remote = self.root / "remote.git"
        seed = self.root / "seed"
        subprocess.run(["git", "init", "--bare", "-b", "main", str(remote)], check=True, capture_output=True)
        subprocess.run(["git", "clone", str(remote), str(seed)], check=True, capture_output=True)
        (seed / "README.md").write_text("Local test only\n")
        commands = [["add", "README.md"], ["-c", "user.name=Test", "-c", "user.email=test@example.invalid", "commit", "-m", "Test seed"], ["push", "origin", "main"]]
        for command in commands:
            subprocess.run(["git", "-C", str(seed), *command], check=True, capture_output=True)
        first = publish_run(run.id, uri=self.uri, repository=remote)
        self.assertTrue(first["changed"])
        self.assertFalse(publish_run(run.id, uri=self.uri, repository=remote)["changed"])
        run.log_losses(1, train=0.5)
        self.assertTrue(publish_run(run.id, uri=self.uri, repository=remote)["changed"])
        self.assertFalse((seed / "experiments").exists())
        run.finish(failed=True)


class DeliveryTest(unittest.TestCase):
    def test_origin_and_test_data_boundaries(self):
        for url in ("https://evil.invalid", "https://ecs174a-manga-lab.c171017.chatgpt.site.evil.invalid", "https://user:password@ecs174a-manga-lab.c171017.chatgpt.site", "http://127.0.0.1/redirect"):
            with self.assertRaises(ValueError):
                DashboardClient(url, token="test")
        with self.assertRaises(ValueError):
            DashboardClient(token="test").import_directory("unused", allow_test_data=True)

    def test_import_parent_order_and_readback(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            parent = {"schemaVersion": 1, "architectures": [{"id": "a"}], "runs": [{"id": "first"}]}
            child = {"schemaVersion": 1, "architectures": [], "runs": [{"id": "second", "previousSnapshotId": "first"}]}
            (root / "z.bundle.json").write_text(json.dumps(parent))
            (root / "a.bundle.json").write_text(json.dumps(child))
            known = []
            known_architectures = []
            client = DashboardClient("http://127.0.0.1:5173")
            def request(path, body=None, mime=None):
                if path == "/api/experiments":
                    return {"architectures": list(known_architectures), "runs": list(known)}
                bundle = json.loads(body)
                known.extend(bundle["runs"])
                known_architectures.extend(bundle.get("architectures", []))
                return {"ok": True}
            with patch.object(client, "request", side_effect=request):
                self.assertEqual(client.import_directory(root), {"imported": 2, "verified": 2, "architecturesVerified": 1})
            self.assertEqual([item["id"] for item in known], ["first", "second"])
            with patch.object(client, "request", return_value={"architectures": [], "runs": []}):
                with self.assertRaisesRegex(RuntimeError, "readback"):
                    client.import_directory(root)


if __name__ == "__main__":
    unittest.main()
