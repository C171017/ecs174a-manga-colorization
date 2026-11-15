"""Bounded, independently logged native-resolution U-Net runs."""
import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import time

import numpy as np
from PIL import Image
import torch

from .common import REVISION, digest, save_json
from .data import Pairs, loader
from .model import ColorUNet
from .stopping import EarlyStopping


def preview(path, x, pred, target):
    panels = torch.cat([x.expand(3, -1, -1), pred, target], dim=2)
    pixels = (panels.float().detach().cpu().clamp(0, 1).permute(1, 2, 0).numpy() * 255).round().astype("uint8")
    Image.fromarray(pixels).save(path)


def checkpoint(path, model, optimizer, config, epoch, step, best):
    tmp = path.with_suffix(".tmp")
    torch.save(dict(model=model.state_dict(), optimizer=optimizer.state_dict(), config=config,
                    epoch=epoch, step=step, best_mae=best), tmp)
    tmp.replace(path)


def run(config, out, deadline, smoke=False):
    random.seed(config["seed"]); np.random.seed(config["seed"]); torch.manual_seed(config["seed"])
    torch.cuda.manual_seed_all(config["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda")
    if not torch.cuda.is_available() or "4090" not in torch.cuda.get_device_name():
        raise RuntimeError("An RTX 4090 is required for this run")
    if config["dataset_revision"] != REVISION:
        raise ValueError("Unexpected dataset revision")
    manifest = Path(config["manifest"])
    if digest(manifest) != config["manifest_sha256"]:
        raise ValueError("Split manifest changed")
    metadata = json.loads(manifest.read_text())
    # Check the data before producing any results. Setup time counts toward the cap.
    for shard in metadata["shards"]:
        path = Path(config["dataset_root"]) / shard["path"]
        if time.time() >= deadline:
            raise TimeoutError("Deadline during data verification")
        if path.stat().st_size != shard["size"] or digest(path) != shard["sha256"]:
            raise ValueError("Dataset shard changed: " + shard["path"])
    model = ColorUNet(config["architecture"], pretrained=True).to(device)
    expected = 538819 if "v3" in config["architecture"] else 543811
    if model.counts()["decoder"] != expected:
        raise RuntimeError("Decoder differs from the dashboard proposal")
    save_json(out / "environment.json", {
        "gpu": torch.cuda.get_device_name(), "packages": {p: importlib.metadata.version(p)
        for p in ("torch", "torchvision", "timm", "numpy", "Pillow", "pyarrow")},
        "parameters": model.counts(), "pretrained": True,
    })
    encoder_ids = {id(p) for p in model.encoder.parameters()}
    optimizer = torch.optim.AdamW([
        {"params": model.encoder.parameters(), "lr": config["encoder_lr"]},
        {"params": [p for p in model.parameters() if id(p) not in encoder_ids], "lr": config["decoder_lr"]},
    ], weight_decay=config["weight_decay"])
    def data(split, epoch=0):
        return Pairs(config["dataset_root"], manifest, split, seed=config["seed"],
                     epoch=epoch, shuffle_buffer=32)
    amp = lambda: torch.autocast("cuda", dtype=torch.bfloat16)
    # Real forward/backward gate, before the full run. Restore every weight/buffer
    # afterward so this gate does not become unrecorded training.
    original = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    first = next(iter(loader(data("train"), 1, 0, True)))
    x, y = first["input"].to(device), first["target"].to(device)
    model.train()
    with amp():
        pred = model(x)
        loss = (pred.float()-y).abs().mean()
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
    if pred.shape != y.shape or not torch.isfinite(loss) or not torch.isfinite(norm):
        raise RuntimeError("Real-batch smoke test failed")
    optimizer.zero_grad(set_to_none=True)
    model.load_state_dict(original); del original, x, y, pred
    save_json(out/"smoke.json", {"passed": True, "loss": loss.item(),
        "shape": list(first["target"].shape), "grad_norm": norm.item(), "id": first["id"]})
    if smoke:
        return
    stopper = EarlyStopping(5, 0.0001)
    started = time.monotonic(); step = 0; completed = 0; reason = "epoch_cap"
    def log(row):
        with (out/"metrics.jsonl").open("a") as f:
            f.write(json.dumps(row)+"\n"); f.flush()
        print(json.dumps(row), flush=True)
    try:
        for epoch in range(1, config["epochs"]+1):
            model.train(); absolute = 0.; elements = 0
            for batch in loader(data("train", epoch), 1, config["workers"], True):
                if time.time() >= deadline: raise TimeoutError("Training deadline")
                x,y = batch["input"].to(device),batch["target"].to(device)
                optimizer.zero_grad(set_to_none=True)
                with amp():
                    pred = model(x)
                    loss = (pred.float()-y).abs().mean()
                if not torch.isfinite(loss): raise RuntimeError("Non-finite loss")
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step(); step += 1
                absolute += loss.item()*y.numel(); elements += y.numel()
                if step % 20 == 0:
                    log({"kind":"step","step":step,"epoch":epoch,"loss":loss.item()})
            model.eval(); ae=se=chroma_ae=0.; n=cn=count=0
            directory=out/f"validation-{epoch:03d}"; directory.mkdir()
            previews=[]
            with torch.inference_mode():
                for batch in loader(data("validation"),1,config["workers"],True):
                    if time.time() >= deadline: raise TimeoutError("Validation deadline")
                    x,y=batch["input"].to(device),batch["target"].to(device)
                    with amp(): pred=model(x)
                    delta=pred.float()-y
                    if pred.shape!=y.shape or not torch.isfinite(pred).all(): raise RuntimeError("Invalid validation prediction")
                    ae+=delta.abs().sum(dtype=torch.float64).item()
                    se+=delta.square().sum(dtype=torch.float64).item(); n+=y.numel()
                    mask=(y.amax(1)-y.amin(1))>=32/255
                    expanded=mask[:,None].expand_as(y)
                    chroma_ae+=delta.abs()[expanded].sum(dtype=torch.float64).item();cn+=expanded.sum().item()
                    if count<6:
                        name=f"preview-{count:02d}.png"; preview(directory/name,x[0],pred[0],y[0])
                        previews.append({"file":name,"id":batch["id"][0],"panels":["input","prediction","target"]})
                    count+=1
            if count!=len(data("validation").rows): raise RuntimeError("Incomplete validation")
            save_json(directory/"previews.json",previews)
            metrics={"mae":ae/n,"mse":se/n,"colorful_mae":chroma_ae/cn if cn else None,
                     "images":count,"aggregation":"pixel weighted RGB","target_range":[0,1],
                     "prediction_clipping":False,"precision":"bf16 forward; float32 error; float64 sums"}
            improved, stop=stopper.observe(metrics["mae"],epoch)
            checkpoint(out/"latest.pt",model,optimizer,config,epoch,step,stopper.best_mae)
            if improved: checkpoint(out/"best.pt",model,optimizer,config,epoch,step,stopper.best_mae)
            completed=epoch
            log({"kind":"epoch","epoch":epoch,"step":step,"train_loss":absolute/elements,
                 "validation":metrics,"elapsed_seconds":time.monotonic()-started,
                 "early_stopping":stopper.state_dict()})
            save_json(out/"progress.json",{"completed_epoch":completed,"step":step,
                "best_epoch":stopper.best_epoch,"best_validation_mae":stopper.best_mae})
            if stop: reason="early_stopping";break
    except TimeoutError:
        reason="time_cap"
        checkpoint(out/"partial.pt",model,optimizer,config,completed,step,stopper.best_mae)
    save_json(out/"result.json",{"status":"complete" if reason!="time_cap" else "capped",
        "stop_reason":reason,"completed_epoch":completed,"steps":step,
        "best_epoch":stopper.best_epoch,"best_validation_mae":stopper.best_mae if stopper.best_epoch else None,
        "elapsed_seconds":time.monotonic()-started,"selected_checkpoint":"best.pt" if stopper.best_epoch else None})


def main():
    p=argparse.ArgumentParser();p.add_argument("--config",required=True);p.add_argument("--out",required=True)
    p.add_argument("--deadline",required=True,type=float);p.add_argument("--smoke",action="store_true")
    args=p.parse_args();out=Path(args.out);out.mkdir(parents=True,exist_ok=False)
    config=json.loads(Path(args.config).read_text());save_json(out/"config.json",config)
    save_json(out/"source.json",{"code":{q.name:digest(q) for q in Path(__file__).parent.glob("*.py")}})
    save_json(out/"data.json",{"manifest_sha256":config["manifest_sha256"]})
    try: run(config,out,args.deadline,args.smoke)
    except BaseException as exc:
        save_json(out/"failure.json",{"type":type(exc).__name__,"message":str(exc)})
        raise


if __name__=="__main__": main()
