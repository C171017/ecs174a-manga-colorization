"""Conditional 70×70 discriminator and alternating update for the paired trial."""

import torch
from torch import nn
from torch.nn import functional as F

ADVERSARIAL_WEIGHT = 0.01
DISCRIMINATOR_LR = 0.0002


class PatchGAN(nn.Sequential):
    def __init__(self):
        stages = [nn.Conv2d(4, 32, 4, stride=2, padding=1), nn.LeakyReLU(0.2)]
        for incoming, outgoing, stride in ((32, 64, 2), (64, 128, 2), (128, 256, 1)):
            stages.extend([
                nn.Conv2d(incoming, outgoing, 4, stride=stride, padding=1, bias=False),
                nn.GroupNorm(8, outgoing),
                nn.LeakyReLU(0.2),
            ])
        stages.append(nn.Conv2d(256, 1, 4, padding=1))
        super().__init__(*stages)

    def forward(self, gray, rgb):
        return super().forward(torch.cat((gray, rgb), dim=1) * 2 - 1)


def adversarial_step(discriminator, optimizer, gray, target, prediction, amp):
    """Train the discriminator once, then score fakes for the generator update."""
    fake = prediction.float().clamp(0, 1)
    optimizer.zero_grad(set_to_none=True)
    with amp():
        real_score = discriminator(gray, target)
    real_loss = F.softplus(-real_score.float()).mean()
    (0.5 * real_loss).backward()
    with amp():
        fake_score = discriminator(gray, fake.detach())
    fake_loss = F.softplus(fake_score.float()).mean()
    (0.5 * fake_loss).backward()
    nn.utils.clip_grad_norm_(discriminator.parameters(), 1.0, error_if_nonfinite=True)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)

    discriminator.requires_grad_(False)
    try:
        with amp():
            generator_score = discriminator(gray, fake)
    finally:
        discriminator.requires_grad_(True)
    return F.softplus(-generator_score.float()).mean(), (0.5 * (real_loss + fake_loss)).detach()
