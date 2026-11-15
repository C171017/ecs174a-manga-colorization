"""Stream row groups, partition workers, and shuffle a bounded encoded buffer."""
from collections import defaultdict
import json
from pathlib import Path
import random

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import IterableDataset, DataLoader, get_worker_info

from .common import REVISION, TITLES, decode


def tensor(im):
    a = np.array(im, dtype=np.float32, copy=True)
    if a.ndim == 2: a = a[:, :, None]
    return torch.from_numpy(a.transpose(2, 0, 1).copy()) / 255.0


class Pairs(IterableDataset):
    def __init__(self, root, manifest, split, *, seed=42, epoch=0, shuffle_buffer=32,
                 crop_hw=None, selected_ids=None, allow_fixture=False):
        super().__init__()
        if split not in ("train", "validation", "test"): raise ValueError(split)
        self.root = Path(root)
        self.manifest = json.loads(Path(manifest).read_text())
        m = self.manifest
        if m["revision"] != REVISION or m["status"] != "ready":
            raise ValueError("Manifest is not ready or revision differs")
        if m.get("fixture") and not allow_fixture: raise ValueError("Synthetic fixture is not production data")
        if len({r["id"] for r in m["rows"]}) != len(m["rows"]):
            raise ValueError("Duplicate row identifiers in split manifest")
        if any(r["title"] not in TITLES or r["split"] != TITLES[r["title"]][0] for r in m["rows"]):
            raise ValueError("Manifest violates the approved title split/Bleach reservation")
        self.rows = [r for r in m["rows"] if r["split"] == split and r["usable"]
                     and (selected_ids is None or r["id"] in selected_ids)]
        if not self.rows: raise ValueError(f"Empty {split} partition")
        self.split, self.seed, self.epoch = split, seed, epoch
        self.shuffle_buffer, self.crop_hw = shuffle_buffer, crop_hw
        if crop_hw is None and len({(r["width"], r["height"]) for r in self.rows}) > 1:
            self.mixed_shapes = True
        else: self.mixed_shapes = False

    def __iter__(self):
        info = get_worker_info()
        worker, workers = (info.id, info.num_workers) if info else (0, 1)
        groups = defaultdict(dict)
        for r in self.rows: groups[(r["shard"], r["row_group"])][r["row"]] = r
        tasks = sorted(groups)
        rng = random.Random(self.seed + self.epoch * 100003)
        if self.split == "train": rng.shuffle(tasks)
        rng = random.Random(self.seed + self.epoch * 100003 + worker)
        buffer = []
        for shard, group in tasks[worker::workers]:
            wanted = groups[(shard, group)]
            path = (self.root / shard).resolve()
            if not path.is_relative_to(self.root.resolve()): raise ValueError("Shard outside dataset root")
            file = pq.ParquetFile(path)
            offset = 0
            for batch in file.iter_batches(batch_size=8, row_groups=[group], columns=["bw_image", "color_image", "title"]):
                for item in batch.to_pylist():
                    row = wanted.get(offset)
                    offset += 1
                    if row is None: continue
                    if item["title"] != row["title"]: raise ValueError("Manifest/title drift")
                    buffer.append((item, row))
                    if len(buffer) >= (self.shuffle_buffer if self.split == "train" else 1):
                        yield self.prepare(*buffer.pop(rng.randrange(len(buffer))), rng)
        while buffer:
            yield self.prepare(*buffer.pop(rng.randrange(len(buffer))), rng)

    def prepare(self, item, row, rng):
        x, y = decode(item["bw_image"], "L"), decode(item["color_image"], "RGB")
        if x.size != y.size or x.size != (row["width"], row["height"]):
            raise ValueError(f"Geometry drift: {row['id']}")
        if self.crop_hw:
            h, w = self.crop_hw
            if h > x.height or w > x.width: raise ValueError("Crop exceeds stored image")
            left, top = rng.randrange(x.width - w + 1), rng.randrange(x.height - h + 1)
            box = (left, top, left + w, top + h)
            x, y = x.crop(box), y.crop(box)
        return {"input": tensor(x), "target": tensor(y), "id": row["id"], "title": row["title"]}


def loader(ds, batch_size=2, workers=2, cuda=False):
    if ds.mixed_shapes and batch_size > 1:
        raise ValueError("Mixed native shapes: use batch size 1 or approved paired crops")
    kw = {"prefetch_factor": 2, "multiprocessing_context": "spawn"} if workers else {}
    return DataLoader(ds, batch_size=batch_size, num_workers=workers,
                      pin_memory=cuda, drop_last=False, persistent_workers=False,
                      generator=torch.Generator().manual_seed(ds.seed + ds.epoch), **kw)
