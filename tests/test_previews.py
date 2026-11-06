"""Synthetic fixtures only: frozen selection and actual inference provenance."""
import copy
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from manga_tracking.previews import freeze_preview_set, log_model_previews
from manga_tracking.logger import MangaRun
from manga_tracking.exporter import export_run
try:
    import torch
    from PIL import Image
except ImportError:
    torch = None


class SelectionTest(unittest.TestCase):
    def test_frozen_order_invariant_and_conflicts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'frozen.json'
            options = dict(path=path, dataset_version='synthetic-v1', split_version='heldout-v1')
            ids = [str(i) for i in range(20)]
            first = freeze_preview_set(ids, **options)
            self.assertEqual(first, freeze_preview_set(reversed(ids), **options))
            self.assertEqual(len(first.ids), 6)
            for changes in ({'seed': 43}, {'count': 5}, {'split_version': 'v2'},
                            {'dataset_version': 'v2'}):
                with self.assertRaises(ValueError):
                    freeze_preview_set(ids, **(options | changes))
            with self.assertRaises(ValueError):
                freeze_preview_set(ids + ['extra'], **options)
            for split in ('train', 'test'):
                with self.assertRaises(ValueError):
                    freeze_preview_set(ids, **options, split=split)
            with self.assertRaises(ValueError):
                freeze_preview_set(['x' * 201], **options, count=1)
            final = freeze_preview_set(ids, **(options | {'path': Path(tmp)/'final.json'}),
                                       split='test', allow_final_test=True)
            self.assertEqual(final.split, 'test')


@unittest.skipIf(torch is None, 'Optional Torch/Pillow preview dependencies not installed')
class InferenceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.cwd = Path.cwd()
        os.chdir(self.root)
        self.run = MangaRun(architecture={'id': 'synthetic-preview-v1', 'status': 'implemented',
                            'name': 'SYNTHETIC ONLY', 'nodes': [], 'edges': []},
                            dataset_version='synthetic', split_version='heldout', seed=42,
                            kind='integration-test', uri='sqlite:///'+str(self.root/'mlflow.db'))
        self.selection = freeze_preview_set([str(i) for i in range(8)], path=self.root/'set.json',
                                            dataset_version='synthetic', split_version='heldout')
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.scale = torch.nn.Parameter(torch.tensor(0.25))
            def forward(self, x):
                assert not self.training and not torch.is_grad_enabled()
                return x.expand(-1, 3, -1, -1) * self.scale
        self.model = Model()

    def tearDown(self):
        self.run.finish()
        os.chdir(self.cwd)
        self.tmp.cleanup()

    def pair(self, identifier):
        return torch.ones(1, 4, 5), torch.ones(3, 4, 5)

    def log(self, step=0, loader=None):
        checkpoint = self.root/'weights.pt'
        torch.save(self.model.state_dict(), checkpoint)
        reference = self.run.log_checkpoint(checkpoint)
        return log_model_previews(self.run, self.model, self.selection, loader or self.pair,
                                  step=step, checkpoint=reference, output_dir=self.root/'images')

    def test_real_inference_restore_hashes_and_bounded_sets(self):
        records = self.log()
        self.assertTrue(self.model.training)
        self.assertEqual(len(records), 6)
        for record in records:
            self.assertEqual(record['checkpoint'], self.run.checkpoint)
            self.assertIn(record['provenance']['sourcePairId'], self.selection.ids)
            paths = {label: self.run.client.download_artifacts(self.run.id, record[label])
                     for label in ('input', 'prediction', 'target')}
            for label, path in paths.items():
                with Image.open(path) as image:
                    self.assertEqual(image.size, (5, 4))
                self.assertEqual(hashlib.sha256(Path(path).read_bytes()).hexdigest(),
                                 record['provenance']['imageSha256'][label])
            self.assertNotEqual(Path(paths['prediction']).read_bytes(), Path(paths['target']).read_bytes())
        old = export_run(self.run.id, self.root/'exports', uri=self.run.client.tracking_uri,
                         include_test_runs=True)
        old_bytes = old.read_bytes()
        old_assets = {p: p.read_bytes() for p in (old.parent / "assets").iterdir()}
        initial_ids = {r['id'] for r in records}
        for step in range(1, 19):
            self.model.scale.data.fill_(step / 20)
            records = self.log(step)
        self.assertEqual(len(self.run.samples), 6)
        self.assertFalse(initial_ids & {r['id'] for r in records})
        self.assertEqual(old.read_bytes(), old_bytes)
        for path, body in old_assets.items():
            self.assertEqual(path.read_bytes(), body)

    def test_frozen_pair_pixels_cannot_drift(self):
        self.log()
        prior = list(self.run.samples)
        def changed_input(identifier):
            return torch.zeros(1, 4, 5), torch.ones(3, 4, 5)
        def changed_target(identifier):
            return torch.ones(1, 4, 5), torch.zeros(3, 4, 5)
        for loader in (changed_input, changed_target):
            with self.assertRaisesRegex(ValueError, 'drifted'):
                self.log(1, loader)
            self.assertEqual(self.run.samples, prior)
            self.assertTrue(self.model.training)

    def test_hash_provenance_and_nonpreview_retention(self):
        records = self.log()
        prior = copy.deepcopy(self.run.samples)
        invalid = copy.deepcopy(records)
        for record in invalid:
            for label in ('input', 'prediction', 'target'):
                record[label] = str(self.root / 'images' / record['id'] / (label + '.png'))
        invalid[0]['provenance']['imageSha256']['input'] = '0' * 64
        with self.assertRaisesRegex(ValueError, 'hash'):
            self.run.replace_preview_samples(invalid)
        self.assertEqual(self.run.samples, prior)
        image = self.root / 'ordinary.png'
        Image.new('RGB', (5, 4), 'blue').save(image)
        self.run.log_sample('ordinary-sample', input=image, prediction=image, target=image,
                            dataset_version='synthetic', split='validation')
        self.log(1)
        self.assertEqual(len(self.run.samples), 7)
        self.assertEqual(sum(bool(s.get('preview')) for s in self.run.samples), 6)
        self.assertIn('ordinary-sample', [s['id'] for s in self.run.samples])

    def test_failures_restore_and_leave_manifest(self):
        self.log()
        prior = list(self.run.samples)
        def bad(identifier):
            return torch.ones(1, 3, 5), torch.ones(3, 4, 5)
        with self.assertRaisesRegex(ValueError, 'aligned'):
            self.log(1, bad)
        self.assertTrue(self.model.training)
        self.assertEqual(self.run.samples, prior)
        with patch.object(self.model, 'forward', side_effect=RuntimeError('inference failed')):
            with self.assertRaises(RuntimeError):
                self.log(2)
        self.assertTrue(self.model.training)
        with patch.object(self.model, 'forward', return_value=torch.full((1, 3, 4, 5), float('nan'))):
            with self.assertRaisesRegex(ValueError, 'Prediction'):
                self.log(3)
        self.assertTrue(self.model.training)
        self.assertEqual(self.run.samples, prior)
        manifest = self.run.client.download_artifacts(self.run.id, 'manga/samples.json')
        before = Path(manifest).read_bytes()
        original_upload = self.run.client.log_artifact
        calls = []
        def failed_upload(*args, **kwargs):
            calls.append(args)
            if len(calls) == 2:
                raise OSError('synthetic upload failure')
            return original_upload(*args, **kwargs)
        with patch.object(self.run.client, 'log_artifact', side_effect=failed_upload):
            with self.assertRaises(OSError):
                log_model_previews(self.run, self.model, self.selection, self.pair,
                                   step=4, checkpoint=self.run.checkpoint, output_dir=self.root/'failure')
        self.assertEqual(Path(manifest).read_bytes(), before)
        self.assertEqual(self.run.samples, prior)
        self.run.split_version = 'different'
        with self.assertRaisesRegex(ValueError, 'dataset/split'):
            self.log(4)


if __name__ == '__main__':
    unittest.main()
