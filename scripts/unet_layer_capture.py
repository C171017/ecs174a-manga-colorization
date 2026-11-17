"""Replay saved colorization checkpoints at the dashboard's U-Net stage boundaries."""
from functools import lru_cache
import hashlib

import torch

ARCHITECTURES = (
    "unet-mobilenetv3-large-v1",
    "unet-mobilenetv4-conv-medium-v1",
)
ENCODER_STAGES = tuple(f"enc-{scale}" for scale in (2, 4, 8, 16, 32))
DECODER_STAGES = tuple(f"dec-{scale}" for scale in (16, 8, 4, 2, 1))
STAGES = ("input", "repeat", *ENCODER_STAGES, "bridge", *DECODER_STAGES, "output")


@lru_cache(maxsize=4)
def load_checkpoint(path, architecture):
    state = torch.load(path, map_location="cpu", weights_only=True)
    epoch, step = state["epoch"], state["step"]
    if state["config"]["architecture"] != architecture or epoch < 1 or step < 1:
        raise ValueError("Expected a trained checkpoint for " + architecture)
    from unet_training.model import ColorUNet

    model = ColorUNet(architecture, pretrained=False)
    model.load_state_dict(state["model"], strict=True)
    return model.eval(), {
        "epoch": epoch,
        "step": step,
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
    }


def capture(model, gray):
    outputs = {"input": gray[0]}
    hooks = [
        model.encoder.register_forward_pre_hook(
            lambda _module, args: outputs.update(repeat=args[0][0])
        ),
        model.encoder.register_forward_hook(
            lambda _module, _args, features: outputs.update(
                (stage, value[0]) for stage, value in zip(ENCODER_STAGES, features, strict=True)
            )
        ),
    ]

    def save(stage):
        def hook(_module, _args, value):
            outputs[stage] = value[0]
        return hook

    for stage, module in zip(("bridge", *DECODER_STAGES), (model.bridge, *model.decoder), strict=True):
        hooks.append(module.register_forward_hook(save(stage)))
    try:
        with torch.inference_mode():
            outputs["output"] = model(gray)[0]
    finally:
        for hook in hooks:
            hook.remove()
    if tuple(outputs) != STAGES:
        raise RuntimeError("U-Net replay did not capture the expected stages")
    return outputs
