"""Local-only fixed-example inference -> MLflow -> actual dashboard verification.

Uses synthetic geometric fixtures and untrained weights, never manga results.
Requires requirements-tracking.lock.txt and requirements-preview.txt. No cloud
compute, training, remote imports or dataset downloads are performed.
"""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import uuid

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from manga_tracking.delivery import DashboardClient
from manga_tracking.exporter import export_run
from manga_tracking.logger import MangaRun
from manga_tracking.previews import freeze_preview_set, log_model_previews


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dashboard-url', default='http://127.0.0.1:5173')
    args = parser.parse_args()
    client = DashboardClient(args.dashboard_url)
    if not client.local:
        parser.error('This verification imports synthetic fixtures only into localhost')
    import numpy as np
    import torch
    from PIL import Image, ImageDraw
    torch.manual_seed(42)
    identity = 'preview-qa-' + uuid.uuid4().hex[:10]
    root = (Path('.training-state/qa') / identity).resolve()
    root.mkdir(parents=True)
    fixtures = {}
    for i in range(12):
        image = Image.new('RGB', (240, 280), '#faf7ef')
        draw = ImageDraw.Draw(image)
        palette = [(192, 75, 65), (71, 143, 183), (228, 168, 65), (79, 156, 125)]
        draw.rectangle((16, 35, 224, 264), outline='#272e32', width=4)
        draw.rectangle((30, 55, 115, 150), fill=palette[i % 4], outline='#272e32', width=3)
        draw.ellipse((110, 110, 205, 215), fill=palette[(i+1) % 4], outline='#272e32', width=3)
        draw.line((30, 245, 78+i*3, 178, 205, 245), fill='#272e32', width=4)
        draw.text((17, 12), f'SYNTHETIC QA / PAIR {i:02d}', fill='#272e32')
        array = np.asarray(image, dtype=np.float32).copy() / 255
        gray = np.asarray(image.convert('L'), dtype=np.float32).copy() / 255
        fixtures[f'synthetic-pair-{i:02d}'] = (torch.from_numpy(gray).unsqueeze(0), torch.from_numpy(array).permute(2, 0, 1))
    selection = freeze_preview_set(fixtures, path=root/'fixed-preview-set.json',
                                   dataset_version='synthetic-geometric-qa-v1',
                                   split_version='synthetic-heldout-fixture-only', count=6, seed=42)
    architecture = copy.deepcopy(json.loads(Path('architectures/cnn-3-bias-v1.json').read_text()))
    architecture.update(id=identity, name='LOCAL PREVIEW CHECK — synthetic / untrained',
                        description='Actual inference on synthetic fixtures with untrained weights. Not a manga training or quality result.')
    architecture.pop('parentId', None)
    uri = 'sqlite:///' + str(root/'mlflow.db')
    run = MangaRun(architecture=architecture, dataset_version=selection.dataset_version,
                   split_version=selection.split_version, seed=42, uri=uri,
                   kind='integration-test', experiment='local-preview-pipeline-qa',
                   notes='Synthetic geometric fixtures and two untrained weight states; no manga training performed.')
    model = torch.nn.Sequential(torch.nn.Conv2d(1,16,3,padding=1), torch.nn.ReLU(),
                                torch.nn.Conv2d(16,16,3,padding=1), torch.nn.ReLU(),
                                torch.nn.Conv2d(16,3,3,padding=1))
    paths = []
    try:
        for step in range(2):
            if step:
                with torch.no_grad():
                    model[-1].bias.add_(0.12)  # Two fixture weight states, not optimization.
            checkpoint_file = root/f'untrained-fixture-{step}.pt'
            torch.save({'model_state_dict': model.state_dict(), 'step': step,
                        'scope': 'SYNTHETIC QA ONLY; untrained'}, checkpoint_file)
            reference = run.log_checkpoint(checkpoint_file)
            records = log_model_previews(run, model, selection, fixtures.__getitem__,
                                         step=step, checkpoint=reference, output_dir=root/'images')
            assert len(records) == 6 and model.training
            if step == 1:
                run.finish()
            paths.append(export_run(run.id, root/'exports', uri=uri, include_test_runs=True))
        result = client.import_directory(root/'exports', allow_test_data=True)
        assert result['verified'] == 2, result
        records = [r for r in client.request('/api/experiments')['runs'] if r['runId'] == 'mlflow-'+run.id]
        assert len(records) == 2
        records.sort(key=lambda r:r['samples'][0]['provenance']['step'])
        assert all(len(r['samples']) == 6 for r in records)
        assert [[s['provenance']['sourcePairId'] for s in r['samples']] for r in records] == [list(selection.ids)]*2
        assert records[0]['checkpoint'] != records[1]['checkpoint']
        for r in records:
            for s in r['samples']:
                assert s['provenance']['imageSha256']['prediction'] != s['provenance']['imageSha256']['target']
                for label in ('input','prediction','target'):
                    with client.opener.open(client.url+s[label], timeout=30) as response:
                        assert hashlib.sha256(response.read()).hexdigest() == s['provenance']['imageSha256'][label]
        before={r['id']:(r['_hash'],r['_savedAt']) for r in records}
        client.import_directory(root/'exports', allow_test_data=True)
        again=[r for r in client.request('/api/experiments')['runs'] if r['runId']=='mlflow-'+run.id]
        assert before=={r['id']:(r['_hash'],r['_savedAt']) for r in again}
        invalid = {k:v for k,v in copy.deepcopy(records[-1]).items() if not k.startswith('_')}
        invalid['id'] += '-invalid-preview'
        invalid['samples'][0]['provenance']['splitVersion'] = 'wrong-split'
        try:
            client.request('/api/import', json.dumps({'schemaVersion':1, 'runs':[invalid]}).encode())
            raise AssertionError('Mismatched preview provenance was accepted')
        except RuntimeError as error:
            assert 'HTTP 400' in str(error), error
        assert invalid['id'] not in {r['id'] for r in client.request('/api/experiments')['runs']}
        print(json.dumps({'result':'PASS','scope':'Localhost only; synthetic fixtures / untrained inference',
                          'architectureId':identity,'runId':run.id,'selection':list(selection.ids),
                          'snapshots':2,'samplesPerSnapshot':6,'output':str(root),
                          'checks':['actual PyTorch inference','frozen held-out ids','checkpoint provenance',
                                    'real schema/importer','36 image hash readbacks','idempotent reimport','invalid provenance rejected atomically']},indent=2))
    finally:
        run.finish(failed=not run.closed)


if __name__=='__main__':
    main()
