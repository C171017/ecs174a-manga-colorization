"""Check the training environment and time a synthetic three-layer CNN step.

No manga data is used; results are diagnostics, not model-quality measurements.
Run on both machines with identical arguments for a controlled comparison.
"""

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cuda", "mps", "cpu"], default="cuda")
    parser.add_argument("--size", type=int, default=256)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--steps", type=int, default=50)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mlflow", action="store_true", help="Record a diagnostic-only MLflow run after timing")
    parser.add_argument("--tracking-uri", help="Optional MLflow URI; otherwise use the local project store")
    args = parser.parse_args()
    if min(args.size, args.batch, args.steps) < 1 or args.warmup < 0:
        parser.error("Size, batch, and steps must be positive; warmup cannot be negative")

    import torch
    from torch import nn

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check the image and NVIDIA driver.")
    if args.device == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("Apple MPS is unavailable in this Python environment.")
    torch.manual_seed(174)
    device = torch.device(args.device)
    model = nn.Sequential(
        nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(),
        nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(),
        nn.Conv2d(16, 3, 3, padding=1),
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    x = torch.rand(args.batch, 1, args.size, args.size, device=device)
    target = torch.rand(args.batch, 3, args.size, args.size, device=device)

    def sync():
        if args.device == "cuda":
            torch.cuda.synchronize()
        elif args.device == "mps":
            torch.mps.synchronize()

    def step():
        optimizer.zero_grad(set_to_none=True)
        prediction = model(x)
        loss = nn.functional.mse_loss(prediction, target)
        loss.backward()
        optimizer.step()
        return loss

    # Keep precision explicit: this comparison does not enable AMP or TF32.
    if args.device == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = True
    model.train()
    for _ in range(args.warmup):
        step()
    sync()
    if args.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    for _ in range(args.steps):
        loss = step()
    sync()
    elapsed = time.perf_counter() - started
    if not torch.isfinite(loss).item():
        raise RuntimeError("Synthetic loss is non-finite")
    result = {
        "kind": "synthetic_environment_benchmark",
        "is_training_quality_result": False,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "device": args.device,
        "gpu": torch.cuda.get_device_name(0) if args.device == "cuda" else None,
        "compute_capability": list(torch.cuda.get_device_capability(0))
        if args.device == "cuda" else None,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "cuda_build": torch.version.cuda,
        "parameters": sum(p.numel() for p in model.parameters()),
        "precision": "float32_no_amp_no_tf32",
        "optimizer": "Adam",
        "batch": args.batch,
        "size": args.size,
        "warmup_steps": args.warmup,
        "timed_steps": args.steps,
        "seconds": elapsed,
        "milliseconds_per_step": elapsed * 1000 / args.steps,
        "images_per_second": args.steps * args.batch / elapsed,
        "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated()
        if args.device == "cuda" else None,
        "scope": "GPU-resident synthetic data; excludes loading, validation and saving",
    }
    if args.mlflow:
        # Logging is outside the measured region and cannot turn a hardware
        # diagnostic into a manga-quality experiment or interrupt its output.
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
        try:
            from manga_tracking.logger import log_diagnostic
            result["mlflow_run_id"] = log_diagnostic(result, uri=args.tracking_uri)
        except Exception as error:
            print(f"MLflow diagnostic logging failed ({type(error).__name__}); benchmark result is retained.", file=sys.stderr)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
