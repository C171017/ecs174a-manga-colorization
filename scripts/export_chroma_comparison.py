"""Export the two verified MobileNetV3 L1 runs with previews from every epoch."""

import argparse
import hashlib
import json
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory

import torch

from scripts.export_patchgan_comparison import DATASET, SPLIT, export_samples
from scripts.export_runpod_session import immutable, number
from unet_training.common import digest
from unet_training.compare_patchgan import (
    EPOCHS, PARENT, SPLIT_SHA256, START_SHA256, VALIDATION_PAGES,
    epoch_rows, verify_matched_orders,
)

ARMS = (
    (PARENT + '-l1-control-v2', 'Plain L1', 'l1', 1.0),
    (PARENT + '-chroma-l1-v1', 'Chroma-weighted L1', 'chroma-weighted-l1', 2.0),
)
METRICS = (
    ('Validation MAE', 'mae', 'Mean absolute RGB error. Pixel-weighted RGB over 1,769 validation pages. Targets in [0,1]; predictions unclipped. BF16 forward, float32 error, float64 sums.'),
    ('Validation MSE', 'mse', 'Pixel-weighted squared RGB error, predictions unclipped.'),
    ('Validation MAE on colorful pixels', 'colorful_mae', 'RGB MAE where the target channel range is at least 32/255, predictions unclipped.'),
)


def export_arm(root, output, recipe, rows, created, validation_ids, loss, weight):
    config = json.loads((root / 'config.json').read_text())
    result = json.loads((root / 'result.json').read_text())
    environment = json.loads((root / 'environment.json').read_text())
    best = min(rows, key=lambda row: row['validation']['mae'])
    best_epoch = best['epoch']
    if (result['status'] != 'complete' or result['completed_epoch'] != EPOCHS
            or result['steps'] != rows[-1]['step'] or result['best_epoch'] != best_epoch
            or result['best_validation_mae'] != best['validation']['mae']
            or result['selected_checkpoint'] != f'epoch-{best_epoch:03d}.pt'
            or config['loss'] != loss or config['colorful_pixel_weight'] != weight
            or any(config.get(key) != value for key, value in recipe.items())):
        raise ValueError('Arm configuration or selected checkpoint differs from the verified recipe')

    checkpoints, samples, metrics, history = [], [], [], []
    for row in rows:
        epoch, step = row['epoch'], row['step']
        path = root / f'epoch-{epoch:03d}.pt'
        state = torch.load(path, map_location='cpu', weights_only=True)
        if (state['epoch'] != epoch or state['step'] != step or state['config'] != config
                or row['validation']['images'] != VALIDATION_PAGES):
            raise ValueError(f'Checkpoint or validation provenance differs in epoch {epoch}')
        checkpoint = 'sha256:' + digest(path)
        checkpoints.append(dict(epoch=epoch, step=step, checkpoint=checkpoint))
        samples.extend(export_samples(root, output, checkpoint, step, validation_ids, epoch=epoch))
        metrics.extend(dict(name=name, value=number(row['validation'][key], key), split='validation',
                            definition=definition, datasetVersion=DATASET, checkpoint=checkpoint)
                       for name, key, definition in METRICS)
        history.append(dict(step=step, train=number(row['train_loss'], 'training loss'),
                            validation=number(row['validation']['mae'], 'validation MAE')))
        del state
    selected = next(item['checkpoint'] for item in checkpoints if item['epoch'] == best_epoch)
    run_id = f'{root.name}-{selected.removeprefix("sha256:")[:12]}'
    hyperparameters = {key: config[key] for key in ('epochs', 'batch_size', 'precision', 'loss',
        'encoder_lr', 'decoder_lr', 'colorful_pixel_weight', 'colorful_pixel_threshold', 'initial_checkpoint_sha256')}
    hyperparameters.update(optimizer_steps=rows[-1]['step'], completed_epochs=EPOCHS, best_epoch=best_epoch)
    return dict(id=run_id, runId=run_id, architectureId=root.name, createdAt=created, status='completed',
                datasetVersion=DATASET, splitVersion=SPLIT, seed=config['seed'], imageSize='1024 × 1024',
                hardware=environment['gpu'], checkpoint=selected, checkpoints=checkpoints,
                durationSeconds=number(result['elapsed_seconds'], 'duration'),
                source='manga-chroma-l1-001 · matched MobileNetV3 comparison', hyperparameters=hyperparameters,
                metrics=metrics, history=history, samples=samples,
                notes='Epoch-averaged training objective and validation MAE. Both arms use the same six preview pages in each epoch.')


def export_comparison(archive, manifest, parent_json, output):
    receipt = json.loads(archive.with_suffix('.verified.json').read_text())
    if digest(archive) != receipt['sha256'] or archive.stat().st_size != receipt['bytes']:
        raise ValueError('Archive does not match its verified volume receipt')
    if digest(manifest) != SPLIT_SHA256:
        raise ValueError('Split manifest does not match the archived MobileNetV3 parent')
    validation_ids = {row['id'] for row in json.loads(manifest.read_text())['rows']
                      if row['usable'] and row['split'] == 'validation'}
    if len(validation_ids) != VALIDATION_PAGES:
        raise ValueError('Unexpected validation split')
    hosted = json.loads(parent_json.read_text())
    parent = next(item for item in hosted['architectures'] if item['id'] == PARENT)
    if not any(run['architectureId'] == PARENT and START_SHA256 in (run.get('checkpoint') or '')
               for run in hosted['runs']):
        raise ValueError('The exact starting checkpoint is missing from the parent dashboard run')
    with TemporaryDirectory() as temp, tarfile.open(archive) as tar:
        members = tar.getmembers()
        if any(not (member.isfile() or member.isdir()) or Path(member.name).parts[0] != 'run' for member in members):
            raise ValueError('Unexpected member in verified archive')
        tar.extractall(temp, members, filter='data')
        directory = Path(temp) / 'run'
        comparison = json.loads((directory / 'result.json').read_text())
        recipe = json.loads((directory / 'comparison.json').read_text())
        if (comparison['status'] != 'complete' or comparison['epochs_per_arm'] != EPOCHS
                or recipe['initial_checkpoint_sha256'] != START_SHA256 or recipe['manifest_sha256'] != SPLIT_SHA256
                or not recipe['save_every_epoch']):
            raise ValueError('Expected both complete arms, the original checkpoint and the original split')
        created = comparison['finished_at'].replace('+00:00', 'Z')
        histories = [epoch_rows(directory / arm) for arm, *_ in ARMS]
        verify_matched_orders(*histories)
        architectures, runs = [], []
        for (arm, name, loss, weight), rows in zip(ARMS, histories, strict=True):
            architecture = {key: value for key, value in parent.items() if not key.startswith('_')}
            description = 'MobileNetV3-Large U-Net fine-tuned from the shared archived epoch-4 checkpoint.'
            objective = 'RGB L1' if weight == 1 else 'RGB L1 with 2× weight on colorful target pixels'
            architecture.update(id=arm, parentId=PARENT, name=f'MobileNetV3 U-Net · {name}', createdAt=created,
                                loss=objective, description=description, coreML=None,
                                source='Matched MobileNetV3 comparison · shared epoch-4 initialization')
            architectures.append(architecture)
            runs.append(export_arm(directory / arm, output, recipe, rows, created, validation_ids, loss, weight))
    matched_panels = [[(s['provenance']['sourcePairId'], s['input'], s['target']) for s in run['samples']] for run in runs]
    if any(panels != matched_panels[0][:6] * EPOCHS for panels in matched_panels):
        raise ValueError('Expected the same six input and reference pages in every epoch and both arms')
    fingerprint = hashlib.sha256('\n'.join(run['id'] for run in runs).encode()).hexdigest()[:16]
    bundle = output / f'mobilenetv3-chroma-l1-{fingerprint}.bundle.json'
    immutable(bundle, (json.dumps(dict(schemaVersion=1, architectures=architectures, runs=runs),
                                  indent=2, allow_nan=False) + '\n').encode())
    return bundle


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('archive', 'manifest', 'parent-json', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    print(export_comparison(args.archive, args.manifest, args.parent_json, args.output))


if __name__ == '__main__':
    main()
