"""
The teacher: Real-ESRGAN's RRDBNet, reimplemented to load the official weights.

Deliberately not `pip install basicsr`. That package pulls a large dependency
tree that breaks against current torch releases often enough to be a real
problem when the machine running this has no way to ask for help. RRDBNet is
about eighty lines, the checkpoints are plain state_dicts, and keeping it here
means the repo stands on its own.

This is where the look comes from. The student cannot learn a repainting style
from a reconstruction objective - L1 against the ground truth converges towards
the blurry average of every plausible answer, which is exactly why the existing
ESPCN models read as faithful but dull. So the target is not the ground truth:
it is what a much heavier network, already trained adversarially on anime art,
makes of the same frame. The student then only has to imitate a style that
already exists, at a size that fits in 66 ms.

Weights (put them in models/teacher/):

    RealESRGAN_x4plus_anime_6B.pth
    https://github.com/xinntao/Real-ESRGAN/releases/download/v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth

The 6B variant on purpose: it is the anime/illustration-tuned one, and pixel art
is far closer to illustration than to the photographs the general x4plus model
was fitted on.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualDenseBlock(nn.Module):
    """Five convolutions, each seeing every earlier output concatenated."""

    def __init__(self, num_feat: int = 64, num_grow_ch: int = 32):
        super().__init__()
        self.conv1 = nn.Conv2d(num_feat, num_grow_ch, 3, 1, 1)
        self.conv2 = nn.Conv2d(num_feat + num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv3 = nn.Conv2d(num_feat + 2 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv4 = nn.Conv2d(num_feat + 3 * num_grow_ch, num_grow_ch, 3, 1, 1)
        self.conv5 = nn.Conv2d(num_feat + 4 * num_grow_ch, num_feat, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(torch.cat((x, x1), 1)))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))
        x4 = self.lrelu(self.conv4(torch.cat((x, x1, x2, x3), 1)))
        x5 = self.conv5(torch.cat((x, x1, x2, x3, x4), 1))
        # The 0.2 is part of the trained weights, not a tunable.
        return x5 * 0.2 + x


class RRDB(nn.Module):
    def __init__(self, num_feat: int, num_grow_ch: int = 32):
        super().__init__()
        self.rdb1 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb2 = ResidualDenseBlock(num_feat, num_grow_ch)
        self.rdb3 = ResidualDenseBlock(num_feat, num_grow_ch)

    def forward(self, x):
        out = self.rdb3(self.rdb2(self.rdb1(x)))
        return out * 0.2 + x


class RRDBNet(nn.Module):
    """
    Layer names match the published checkpoints exactly - the state_dict is
    loaded with strict=True so a rename shows up as a load error rather than as
    silently untrained weights.

    Note where this spends its arithmetic: conv_up1/conv_up2/conv_hr all run
    AFTER the nearest-neighbour upsample, i.e. at 2x and 4x resolution. Those
    three layers alone are about a million MACs per input pixel, and they are
    the reason the whole thing lands near 220 GMAC on a 240x160 frame - roughly
    one frame per second on the handheld. Fine here, where it runs once per
    image on a desktop GPU; impossible on device, which is the entire argument
    for distilling it into a network whose only resolution change is a
    weightless sub-pixel tail.
    """

    def __init__(self, num_in_ch=3, num_out_ch=3, num_feat=64, num_block=6, num_grow_ch=32):
        super().__init__()
        self.conv_first = nn.Conv2d(num_in_ch, num_feat, 3, 1, 1)
        self.body = nn.Sequential(*[RRDB(num_feat, num_grow_ch) for _ in range(num_block)])
        self.conv_body = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up1 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_up2 = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_hr = nn.Conv2d(num_feat, num_feat, 3, 1, 1)
        self.conv_last = nn.Conv2d(num_feat, num_out_ch, 3, 1, 1)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

    def forward(self, x):
        feat = self.conv_first(x)
        feat = feat + self.conv_body(self.body(feat))
        feat = self.lrelu(self.conv_up1(F.interpolate(feat, scale_factor=2, mode="nearest")))
        feat = self.lrelu(self.conv_up2(F.interpolate(feat, scale_factor=2, mode="nearest")))
        return self.conv_last(self.lrelu(self.conv_hr(feat)))


def load_teacher(checkpoint: str, device: torch.device) -> RRDBNet:
    """
    Loads RealESRGAN_x4plus_anime_6B.pth (or the 23-block x4plus).

    Block count is read off the checkpoint rather than assumed, so pointing
    this at the general x4plus model works without a flag.
    """
    state = torch.load(checkpoint, map_location="cpu")
    # The releases wrap the weights differently depending on vintage.
    for key in ("params_ema", "params"):
        if key in state:
            state = state[key]
            break

    block_ids = {
        int(k.split(".")[1]) for k in state if k.startswith("body.") and k.split(".")[1].isdigit()
    }
    if not block_ids:
        raise ValueError(f"{checkpoint} does not look like an RRDBNet checkpoint")
    num_block = max(block_ids) + 1

    model = RRDBNet(num_block=num_block)
    model.load_state_dict(state, strict=True)
    model.eval().to(device)
    print(f"teacher: {checkpoint} ({num_block} RRDB blocks)")
    return model


def pick_device(preferred: str = "auto") -> torch.device:
    """
    CUDA, then Apple's MPS, then CPU.

    Worth knowing which you are on: the teacher is heavy enough that CPU turns
    a twenty-minute pass into an overnight one.
    """
    if preferred != "auto":
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
