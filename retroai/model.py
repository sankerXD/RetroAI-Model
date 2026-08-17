"""
The student network.

Shape of the thing, and why:

  head   3x3, 3 -> C
  body   N residual blocks, each conv-act-conv plus a skip
  join   3x3 C -> C, then a long skip back to the head output
  tail   3x3 C -> 3*scale^2, then PixelShuffle

EVERY convolution runs at NATIVE resolution. The only place resolution goes up
is the sub-pixel shuffle at the very end, and it has no weights. That single
property is what makes a network this deep affordable on a handheld.

For contrast, Real-ESRGAN's anime6B upsampler works the other way round -
nearest-neighbour upsample followed by 64-channel convolutions at 4x - and
those two layers alone cost about a million MACs per input pixel. Measured on
the target device (~250 GMAC/s), the whole of anime6B lands near 220 GMAC for a
240x160 frame: roughly one frame per second. It is not too big, it is spending
its budget in the wrong place.

The look does not come from the size anyway - it comes from the training
objective. An L1/L2 loss provably converges towards the blurry average of every
plausible answer, which is exactly why the current models read as faithful but
dull. Adversarial and perceptual terms are what make a network invent detail,
and they cost nothing at inference.
"""

from __future__ import annotations

import torch
import torch.nn as nn

from .ncnn_export import ACT_LEAKY_RELU, NcnnGraph


class ResidualBlock(nn.Module):
    """
    conv -> act -> conv, added back to the input.

    No BatchNorm, deliberately. It costs memory and time, and in
    super-resolution it is known to introduce artefacts while removing the
    range flexibility the task needs (EDSR dropped it for exactly this).
    """

    def __init__(self, channels: int, leaky_slope: float = 0.1):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.act = nn.LeakyReLU(leaky_slope, inplace=True)

    def forward(self, x):
        return x + self.conv2(self.act(self.conv1(x)))


class RetroSR(nn.Module):
    """
    Args:
        channels: width. Keep it a MULTIPLE OF 8 - ncnn's fp16 packing falls
            back to a scalar path otherwise, and the measured cost of that is
            worse than the extra channels: a 12/6 network ran 22.9 ms where a
            far larger 32/16 took 13.8 ms.
        blocks: depth in residual blocks (2 convolutions each).
        scale: upscale factor of the sub-pixel tail.
    """

    def __init__(
        self,
        channels: int = 64,
        blocks: int = 8,
        scale: int = 4,
        leaky_slope: float = 0.1,
    ):
        super().__init__()
        if channels % 8 != 0:
            raise ValueError(f"channels must be a multiple of 8, got {channels}")

        self.channels = channels
        self.blocks = blocks
        self.scale = scale
        self.leaky_slope = leaky_slope

        self.head = nn.Conv2d(3, channels, 3, padding=1)
        self.body = nn.ModuleList(
            [ResidualBlock(channels, leaky_slope) for _ in range(blocks)]
        )
        self.body_join = nn.Conv2d(channels, channels, 3, padding=1)
        self.tail = nn.Conv2d(channels, 3 * scale * scale, 3, padding=1)
        self.shuffle = nn.PixelShuffle(scale)

    def forward(self, x):
        head = self.head(x)
        h = head
        for block in self.body:
            h = block(h)
        h = self.body_join(h) + head
        return self.shuffle(self.tail(h))

    # ------------------------------------------------------------------ cost

    def macs_per_input_pixel(self) -> int:
        """
        Multiply-accumulates per pixel of INPUT, which is the number that
        decides whether this runs at an acceptable rate.

        Sized against a measured budget rather than guessed: the device does
        roughly 250 GMAC/s, so a 240x160 frame at 15 fps affords about
        17 GMAC, i.e. ~440k MAC per input pixel.
        """
        c = self.channels
        total = 3 * c * 9                      # head
        total += self.blocks * 2 * c * c * 9   # body
        total += c * c * 9                     # join
        total += c * (3 * self.scale ** 2) * 9  # tail
        return total

    def cost_report(self, width: int = 240, height: int = 160, fps_budget: float = 250e9) -> str:
        per_px = self.macs_per_input_pixel()
        total = per_px * width * height
        ms = total / fps_budget * 1000.0
        return (
            f"{self.channels}ch x {self.blocks} blocks, scale {self.scale}\n"
            f"  {per_px:,} MAC/input px\n"
            f"  {total / 1e9:.1f} GMAC for {width}x{height}\n"
            f"  ~{ms:.0f} ms  (~{1000.0 / ms:.0f} fps) at {fps_budget / 1e9:.0f} GMAC/s"
        )

    # ---------------------------------------------------------------- export

    def export_ncnn(self, param_path: str, bin_path: str) -> NcnnGraph:
        """
        Emits the graph in the same order forward() runs, so the .bin weight
        stream lines up with how ncnn will consume it.

        The skips are where this needed the new exporter: every value that is
        read twice - once by the block, once by the addition - has to go
        through an explicit Split first, or ncnn silently builds a different
        network from the one that was trained.
        """
        g = NcnnGraph()
        x = g.input("input")

        head = g.conv(x, self.head, "head")
        # The head output is consumed by the body AND by the long skip.
        head_body, head_skip = g.split(head, "head_split")

        h = head_body
        for i, block in enumerate(self.body):
            skip, inner = g.split(h, f"blk{i}_split")
            inner = g.conv(
                inner, block.conv1, f"blk{i}_conv1",
                activation=ACT_LEAKY_RELU, leaky_slope=self.leaky_slope,
            )
            inner = g.conv(inner, block.conv2, f"blk{i}_conv2")
            h = g.eltwise_sum([inner, skip], f"blk{i}_add")

        h = g.conv(h, self.body_join, "body_join")
        h = g.eltwise_sum([h, head_skip], "body_add")

        h = g.conv(h, self.tail, "tail")
        # "input"/"output" are what the on-device loader extracts by.
        g.pixel_shuffle(h, "shuffle", self.scale, output_name="output")

        g.save(param_path, bin_path)
        return g


def build(variant: str, scale: int = 4) -> RetroSR:
    """
    Named sizes, chosen against the 250 GMAC/s measurement.

    'base' is the one to train first: it leaves headroom for the temporal
    machinery that has to run alongside it, and if the look is not there at
    this size, more channels will not supply it - the loss function will.
    """
    # Sized against the 15 fps the device was budgeted for - 66 ms, about
    # 17 GMAC for a 240x160 frame. Note a "block" is TWO convolutions, which is
    # exactly the factor an earlier estimate got wrong.
    presets = {
        "small": dict(channels=48, blocks=6),   # ~11 GMAC, ~22 fps
        "base": dict(channels=48, blocks=8),    # ~14 GMAC, ~17 fps
        "large": dict(channels=64, blocks=8),   # ~25 GMAC, ~10 fps
    }
    if variant not in presets:
        raise ValueError(f"unknown variant '{variant}', pick from {list(presets)}")
    return RetroSR(scale=scale, **presets[variant])
