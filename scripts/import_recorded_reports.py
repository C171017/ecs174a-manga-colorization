"""Prepare historical A/B reports; optionally import to localhost only.

These records describe reported completed training, not recovered checkpoints.
No images, weight hashes or missing metric points are invented. Input may retain
its course-directory layout or contain uniquely named report/config basenames.
"""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from scripts.export_runpod_session import architecture_for, canonical, immutable, number


def find(root, basename):
    matches = sorted(p for p in root.rglob(basename) if p.is_file())
    if len(matches) != 1:
        raise ValueError(f"Require one {basename}; found {len(matches)}")
    return matches[0]


def prepare(reports_dir, output_dir):
    root, output = Path(reports_dir).resolve(), Path(output_dir).resolve()
    architectures, runs, audits = [], [], []
    for label, result_name, config_name in [
        ('A','full-run-001-result.json','full-run-001.json'),
        ('B','training-001-result-observed.json','b-training-001.json'),
    ]:
        result_file, config_file = find(root,result_name), find(root,config_name)
        result, config = json.loads(result_file.read_text()), json.loads(config_file.read_text())
        if result.get('status') != 'complete' or config.get('run_authorized') is not True:
            raise ValueError('Require recorded completed run and its authorized run configuration')
        if result.get('best_epoch',0) > result.get('completed_epoch',0) or not result.get('selected_checkpoint'):
            raise ValueError('Invalid reported best epoch/checkpoint')
        for key in ['best_validation_mae','elapsed_seconds','steps']:
            number(result[key],key)
        revision=config.get('dataset_revision')
        if revision != 'a4f5be088cc1c47460f0bc07cafe8328e4ac8897':
            raise ValueError('Unexpected historical dataset revision')
        dataset='MichaelP84/manga-colorization-dataset@'+revision
        evidence_files=[result_file,config_file]
        epoch_report=None
        if label=='B':
            epoch_file=find(root,'training-001-epoch-metrics-observed.json')
            evidence_files.append(epoch_file)
            epoch_report=json.loads(epoch_file.read_text())
            epochs=epoch_report['epochs']
            if [r['epoch'] for r in epochs] != list(range(1,result['completed_epoch']+1)):
                raise ValueError('Reported epoch history is incomplete')
            for row in epochs:
                for key in ['train_l1','validation_mae','validation_mse']:
                    number(row[key],key)
            best=epochs[result['best_epoch']-1]
            if abs(best['validation_mae']-result['best_validation_mae']) > .000000051:
                raise ValueError('Rounded epoch MAE differs from exact reported result')
        else:
            evidence_files.append(find(root,'FULL-RUN-001.md'))
            epochs=[]
        hashes={p.relative_to(root).as_posix():hashlib.sha256(p.read_bytes()).hexdigest() for p in evidence_files}
        identity=hashlib.sha256(canonical(hashes).encode()).hexdigest()[:24]
        # Timestamp is the observation/import provenance, never a fabricated
        # checkpoint date. A has no exact timestamp and uses preserved report mtime.
        from datetime import datetime,timezone
        observed=result.get('completion_observed_utc') or datetime.fromtimestamp(result_file.stat().st_mtime,timezone.utc).isoformat(timespec='milliseconds').replace('+00:00','Z')
        architecture=architecture_for(config,'1970-01-01T00:00:00.000Z')
        architecture['id']='reported-'+architecture['id']
        architecture['name']=f"RunPod {label} · {config['kernel_size']}×{config['kernel_size']} · C16 · recorded report"
        architecture['description']='Implemented training architecture described in the original authorized configuration and completed-run report. Model weights were not recovered for this historical import.'
        architecture['source']='Original authorized run configuration; report-based topology, not independently checked against checkpoint weights'
        checkpoint=result['selected_checkpoint']
        definition='Reported best-checkpoint pixel-weighted RGB absolute error on 1,769 Shadows House validation pages, [0,1] targets and unclipped predictions; exact final result transcription, not independently recomputed.'
        metrics=[dict(name='Validation MAE',value=result['best_validation_mae'],definition=definition,split='validation',datasetVersion=dataset,checkpoint=checkpoint)]
        if label=='B':
            metrics.append(dict(name='Validation MSE · rounded report',value=best['validation_mse'],
                definition='Best epoch squared RGB error from live-monitor transcription rounded to seven decimal places; original full-precision log remains on the persistent volume. Not recomputed.',
                split='validation',datasetVersion=dataset,checkpoint=checkpoint))
        notes=('Historical completed-run report transcription. Original trained archive/checkpoint is unavailable locally; checkpoint is the reported remote path, not verified local weights. '
            'Split is the recorded quarantined title allocation; original manifest hash is unavailable in these reports and no SHA is asserted. '
            'Bleach final testing and original monochrome evaluation were not performed. No final-checkpoint preview images are available for this import. '
            + ('Training L1 and validation MAE history is rounded to seven decimal places from the original live monitor; horizontal axis is epoch, not optimizer step. '
               if label=='B' else 'Only final summary metrics are available; the missing training curve is intentionally empty. ')
            + ('createdAt is the recorded completion observation. ' if label=='B' else 'createdAt preserves the local report file mtime; it is not a verified original completion timestamp. '))
        run=dict(id=f'recorded-runpod-{label.lower()}-'+identity,runId='reported-'+('baseline-001' if label=='A' else 'b-training-001'),
            architectureId=architecture['id'],createdAt=observed,status='completed',datasetVersion=dataset,
            splitVersion=f'recorded-quarantined-title-split-{label}',seed=config.get('seed'),
            imageSize='Native 1024×1024 paired images · reported',cropSize=None if config.get('spatial_mode')=='native' else '256×256 configured crops',
            hyperparameters=dict(loss=config['loss'],learning_rate=config['learning_rate'],batch_size=config['batch_size'],
                completed_epochs=result['completed_epoch'],optimizer_steps=result['steps'],best_epoch=result['best_epoch'],
                precision=config['precision'],history_axis='epoch',evidence_level='reported summary; weights unavailable'),
            hardware='RunPod RTX 4090 · recorded report',durationSeconds=result['elapsed_seconds'],checkpoint=checkpoint,
            source='Historical report/config SHA256: '+canonical(hashes),metrics=metrics,
            history=[dict(step=r['epoch'],train=r['train_l1'],validation=r['validation_mae']) for r in epochs],
            samples=[],notes=notes)
        # Contract source has a 2,000-character limit; paths are kept relative.
        if len(run['source']) > 2000:
            raise ValueError('Source provenance exceeds dashboard contract')
        architectures.append(architecture);runs.append(run)
        audits.append(dict(label=label,source_sha256=hashes,run_id=run['id'],checkpoint_locally_verified=False))
    bundle=dict(schemaVersion=1,architectures=architectures,runs=runs)
    identity=hashlib.sha256(canonical(bundle).encode()).hexdigest()[:24]
    target=output/('recorded-reports-'+identity+'.bundle.json')
    immutable(target,(json.dumps(bundle,indent=2,allow_nan=False)+'\n').encode())
    immutable(output/('recorded-reports-'+identity+'.evidence.json'),(json.dumps(audits,indent=2)+'\n').encode())
    return dict(bundle=str(target),runs=[r['id'] for r in runs],imported=False)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reports-dir',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    parser.add_argument('--import',dest='do_import',action='store_true')
    parser.add_argument('--dashboard-url',default='http://127.0.0.1:5173')
    args=parser.parse_args()
    from manga_tracking.delivery import DashboardClient
    client=DashboardClient(args.dashboard_url)
    if not client.local:
        raise ValueError('Historical report imports are localhost only')
    report=prepare(args.reports_dir,args.output_dir)
    if args.do_import:
        report['import']=client.import_directory(args.output_dir)
        report['imported']=True
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
