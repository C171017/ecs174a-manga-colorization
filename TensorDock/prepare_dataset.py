"""Run on the rented GPU, after installing torch (CUDA 12.8+), Pillow, numpy,
pyarrow and huggingface_hub. Downloads into the explicitly supplied remote path.
No training sweep, splitting, extraction, or publication.
"""
import argparse
import hashlib
import io
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from huggingface_hub import snapshot_download
from PIL import Image, ImageDraw
from torch import nn
from torch.utils.data import DataLoader, Dataset

REPO = 'MichaelP84/manga-colorization-dataset'
REVISION = 'a4f5be088cc1c47460f0bc07cafe8328e4ac8897'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, required=True)
    ap.add_argument('--metadata', type=Path, required=True)
    args = ap.parse_args()
    root = args.root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    assert torch.cuda.is_available(), 'CUDA unavailable; stop before download'
    assert torch.cuda.device_count() == 1, 'Expected exactly one visible GPU'
    prop = torch.cuda.get_device_properties(0)
    assert '5090' in prop.name, prop.name
    assert 30 < prop.total_memory / 2**30 < 34, prop.total_memory
    # Exercise native CUDA and convolution kernels before paying for a large download.
    model = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
                          nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(),
                          nn.Conv2d(16, 3, 3, padding=1)).cuda()
    model(torch.rand(2, 1, 256, 256, device='cuda')).mean().backward()
    torch.cuda.synchronize()
    model.zero_grad(set_to_none=True)
    meta = json.loads(args.metadata.read_text())
    assert meta['id'] == REPO and meta['sha'] == REVISION
    raw = root / 'raw'
    snapshot_download(REPO, repo_type='dataset', revision=REVISION,
                      local_dir=str(raw), max_workers=4)
    checks = []
    for f in meta['siblings']:
        path = raw / f['rfilename']
        assert path.stat().st_size == f['size'], path
        sha = hashlib.sha256()
        with path.open('rb') as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
                sha.update(block)
        if 'lfs' in f:
            assert sha.hexdigest() == f['lfs']['sha256'], path
        checks.append({'file': f['rfilename'], 'bytes': path.stat().st_size,
                       'sha256': sha.hexdigest()})
        print('verified', f['rfilename'], flush=True)
    counts = Counter()
    samples = []
    rows = 0
    # Decode every embedded image; retain only representative pairs in memory.
    for path in sorted(raw.glob('data/*.parquet')):
        parquet = pq.ParquetFile(path)
        assert {'bw_image', 'color_image', 'title', 'tags'} <= set(parquet.schema_arrow.names)
        for batch in parquet.iter_batches(batch_size=8):
            for row in batch.to_pylist():
                pair = []
                for key, mode in [('bw_image', 'L'), ('color_image', 'RGB')]:
                    assert row[key]['bytes'], (path, rows, key)
                    with Image.open(io.BytesIO(row[key]['bytes'])) as im:
                        im.load()
                        pair.append(im.convert(mode))
                assert pair[0].size == pair[1].size, (path, rows, 'size mismatch')
                counts[row['title']] += 1
                if len(samples) < 12 and (rows % 1000 == 0 or counts[row['title']] == 1):
                    samples.append((pair, row['title'], rows))
                rows += 1
    assert rows == 11920, rows
    class Pairs(Dataset):
        def __len__(self):
            return len(samples)
        def __getitem__(self, idx):
            pair = samples[idx][0]
            bw = np.asarray(pair[0].resize((256, 256)), dtype=np.float32).copy() / 255
            rgb = np.asarray(pair[1].resize((256, 256)), dtype=np.float32).copy() / 255
            return torch.from_numpy(bw[None]), torch.from_numpy(rgb).permute(2, 0, 1)
    x, y = next(iter(DataLoader(Pairs(), batch_size=2, num_workers=0)))
    torch.cuda.reset_peak_memory_stats()
    loss = nn.functional.l1_loss(model(x.cuda()), y.cuda())
    assert torch.isfinite(loss)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
    torch.cuda.synchronize()
    sheet = Image.new('RGB', (512, 280 * len(samples)), 'white')
    draw = ImageDraw.Draw(sheet)
    for i, (pair, title, idx) in enumerate(samples):
        draw.text((4, i * 280), f'row {idx}: {title}', fill='black')
        for j, im in enumerate(pair):
            thumb = im.copy().convert('RGB')
            thumb.thumbnail((256, 256))
            sheet.paste(thumb, (j * 256, i * 280 + 24))
    sheet.save(root / 'sample-pairs.jpg')
    report = {'repo': REPO, 'revision': REVISION, 'dataset_path': str(raw),
              'rows': rows, 'all_images_decoded': rows * 2, 'titles': dict(counts),
              'gpu': prop.name, 'vram_bytes': prop.total_memory,
              'torch': torch.__version__, 'cuda_runtime': torch.version.cuda,
              'capability': torch.cuda.get_device_capability(),
              'parameters': sum(p.numel() for p in model.parameters()),
              'loader_shapes': [list(x.shape), list(y.shape)], 'smoke_l1': loss.item(),
              'peak_allocated_bytes': torch.cuda.max_memory_allocated(), 'files': checks,
              'limits': 'No split or training run. Matching sizes do not establish alignment; inspect sample sheet.'}
    (root / 'verification.json').write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != 'files'}, indent=2))


if __name__ == '__main__':
    main()
