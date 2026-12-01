"""
The depth student: what actually has to run on the handheld.

The HD-2D pass needs to know which way surfaces face and what occludes what.
Everything else in that pass - bloom, tilt-shift, grading, vignette, the
lighting arithmetic itself - is a fragment shader with no weights. The depth
map is the one piece that needs a network, which makes it the only thing worth
paying inference time for.

WHY IT IS SO MUCH CHEAPER THAN THE UPSCALER

Depth is low-frequency. Measured against depth estimated at 960x640, computing
it at the native 240x160 changes the final shading by 2.17/255 - invisible -
for a sixteenth of the arithmetic.

That argument was once carried one step further, to running the body at HALF
the native resolution: a depth field has nothing at 240x160 that it does not
also have at 120x80, so the saving looked free. IT IS NOT FREE. It is paid for
in shift-equivariance, and that bill arrived as the shading visibly swimming
while the player walked. See RetroDepth's docstring; down defaults to 1.

Compare the repainting route, where every convolution had to run at full
native resolution because the whole point was per-pixel detail. That is the
difference between ~14 GMAC and well under one.

The upsampler is PixelShuffle, which the exporter already emits, so no new
layer types are needed - and unlike a bilinear resize it has weights feeding
it, so the network can learn how to put the detail back.
"""

from __future__ import annotations

import torch.nn as nn

from .ncnn_export import ACT_LEAKY_RELU, NcnnGraph


class ResidualBlock(nn.Module):
    """
    conv -> act -> conv, added back to the input.

    No BatchNorm, deliberately. It costs memory and time, and in
    super-resolution it is known to introduce artefacts while removing the
    range flexibility the task needs (EDSR dropped it for exactly this).
    """

    def __init__(self, channels: int, leaky_slope: float = 0.1, dilation: int = 1):
        super().__init__()
        self.dilation = dilation
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, dilation=1)
        self.act = nn.LeakyReLU(leaky_slope, inplace=True)

    def forward(self, x):
        return x + self.conv2(self.act(self.conv1(x)))


class RetroDepth(nn.Module):
    """
    RGB in at native resolution, one channel of depth out at the same size.

    Args:
        channels: width, a multiple of 8 - ncnn's fp16 packing degrades to a
            scalar path otherwise, and that costs more than the channels save.
        blocks: residual blocks (two convolutions each).
        down: how far the body runs below native. DEFAULTS TO 1, and the
            block below is why 2 is not the saving it looks like.

    DOWN IS NOT A FREE WIN, WHICH IS WHAT IT SAYS ABOVE AND WHAT IT SAID HERE.

    It costs shift-equivariance, and that turned out to be the whole of the
    shimmer seen while walking. Both ends of the network are aliased at down=2:
    the head is a 3x3 stride-2 convolution, which samples on even positions
    with no low-pass in front of it, and the tail synthesises the 2x2 output
    phases from DIFFERENT CHANNELS of the same half-resolution map, with
    nothing tying those channels to each other. Scroll the picture one pixel
    and a given piece of scene geometry is analysed on the other lattice and
    rebuilt by the other channel.

    Measured on 48 corpus frames (scripts/probe_shift.py), depth error after
    shifting the input and shifting the answer back:

        odd shifts   0.0274      <- content sits on the other phase
        even shifts  0.0041      <- content sits where it was
        ratio        6.7

    That is a period-2 square wave, not noise, and it is why every temporal
    remedy tried against it landed on one lag/flicker curve with no way off it:
    averaging a deterministic oscillation trades its amplitude for lag at
    exactly one rate, so there was never a second dimension to search.
    It is also why the --vshift augmentation improved the shift test without
    moving the flicker at all - integer-shift augmentation AVERAGES the two
    phases, it cannot merge them. The aliasing is in the operator, not in the
    weights, so no amount of data teaches it away.

    At down=1 the head is stride 1 and PixelShuffle(1) is the identity, so the
    network is a stack of stride-1 convolutions and is exactly equivariant to
    integer translation by construction. It costs down^2 the arithmetic in the
    body, which is where nearly all of it is.
    """

    def __init__(self, channels: int = 32, blocks: int = 4, down: int = 1,
                 leaky_slope: float = 0.1,
                 dilations: tuple[int, ...] | list[int] | None = None):
        super().__init__()
        if channels % 8 != 0:
            raise ValueError(f"channels must be a multiple of 8, got {channels}")
        if dilations is None:
            self.dilations = (1,) * blocks
        else:
            if len(dilations) != blocks:
                raise ValueError(
                    f"dilations length ({len(dilations)}) must match blocks ({blocks})"
                )
            self.dilations = tuple(int(d) for d in dilations)

        self.channels = channels
        self.blocks = blocks
        self.down = down
        self.leaky_slope = leaky_slope

        # Strided head: downsampling and feature extraction in one layer, so
        # nothing is ever computed at full resolution. At down=1 this is a
        # plain stride-1 convolution and the aliasing above does not arise.
        self.head = nn.Conv2d(3, channels, 3, stride=down, padding=1)
        self.body = nn.ModuleList(
            [ResidualBlock(channels, leaky_slope, dilation=d) for d in self.dilations]
        )
        self.body_join = nn.Conv2d(channels, channels, 3, padding=1)
        self.tail = nn.Conv2d(channels, down * down, 3, padding=1)
        self.shuffle = nn.PixelShuffle(down)

    def forward(self, x):
        head = self.head(x)
        h = head
        for block in self.body:
            h = block(h)
        h = self.body_join(h) + head
        return self.shuffle(self.tail(h))

    def macs_per_input_pixel(self) -> int:
        """
        Per pixel of INPUT. The body runs at 1/down^2 of that count, which is
        where nearly all of the saving comes from.
        """
        c, d = self.channels, self.down
        at_body = 3 * c * 9                       # head (produces the body's map)
        at_body += self.blocks * 2 * c * c * 9    # body
        at_body += c * c * 9                      # join
        at_body += c * (d * d) * 9                # tail
        return at_body // (d * d)

    def cost_report(self, width: int = 240, height: int = 160,
                    throughput: float = 236e9) -> str:
        per_px = self.macs_per_input_pixel()
        total = per_px * width * height
        ms = total / throughput * 1000.0
        dil = f", dilations {self.dilations}" if any(d > 1 for d in self.dilations) else ""
        return (
            f"{self.channels}ch x {self.blocks} blocks, body at 1/{self.down}{dil}\n"
            f"  {per_px:,} MAC/input px\n"
            f"  {total / 1e9:.2f} GMAC for {width}x{height}\n"
            f"  ~{ms:.1f} ms  (~{1000.0 / ms:.0f} fps) at {throughput / 1e9:.0f} GMAC/s"
        )

    def export_ncnn(self, param_path: str, bin_path: str) -> NcnnGraph:
        g = NcnnGraph()
        x = g.input("input")

        head = g.conv(x, self.head, "head")
        head_body, head_skip = g.split(head, "head_split")

        h = head_body
        for i, block in enumerate(self.body):
            skip, inner = g.split(h, f"blk{i}_split")
            inner = g.conv(inner, block.conv1, f"blk{i}_conv1",
                           activation=ACT_LEAKY_RELU, leaky_slope=self.leaky_slope)
            inner = g.conv(inner, block.conv2, f"blk{i}_conv2")
            h = g.eltwise_sum([inner, skip], f"blk{i}_add")

        h = g.conv(h, self.body_join, "body_join")
        h = g.eltwise_sum([h, head_skip], "body_add")
        if self.down == 1:
            # PixelShuffle(1) is the identity. Emitting it anyway would leave a
            # layer in the graph whose only job is to be a no-op, and the tail
            # already produces the single output channel - so the tail simply
            # writes the blob the runtime extracts by name.
            g.conv(h, self.tail, "tail", output_name="output")
        else:
            h = g.conv(h, self.tail, "tail")
            g.pixel_shuffle(h, "shuffle", self.down, output_name="output")

        g.save(param_path, bin_path)
        return g


def build(variant: str, down: int = 1,
          dilations: tuple[int, ...] | list[int] | None = None) -> RetroDepth:
    presets = {
        "tiny": dict(channels=32, blocks=3, dilations=(1, 2, 4)),
        "base": dict(channels=32, blocks=5, dilations=(1, 2, 3, 4, 2)),
        "wide": dict(channels=48, blocks=5, dilations=(1, 2, 3, 4, 2)),
    }
    if variant not in presets:
        raise ValueError(f"unknown variant '{variant}', pick from {list(presets)}")
    cfg = dict(presets[variant])
    if dilations is not None:
        cfg["dilations"] = tuple(int(d) for d in dilations)
    return RetroDepth(down=down, **cfg)


def build_from_checkpoint(state, variant: str | None = None,
                          down: int | None = None) -> RetroDepth:
    """
    Builds the architecture a checkpoint's weights actually fit.

    `down` changes the tail's output channel count, so a checkpoint trained at
    one setting will not load into a model built at another - it fails with a
    shape error if you are lucky and silently mismatches nothing if you are
    not. The training script records both keys; the arguments here are only for
    checkpoints predating that, and they lose to what the file says.
    """
    variant = state.get("variant", variant or "base")
    # A checkpoint with no `down` key predates the flag, and everything
    # trained before it was down=2 - so the LEGACY fallback is 2 even
    # though the current default is 1.
    down = state.get("down", down if down is not None else 2)
    blocks_for = {"tiny": 3, "base": 5, "wide": 5}
    if "dilations" in state:
        dilations = tuple(int(d) for d in state["dilations"])
    else:
        # Checkpoints predating `dilations` used plain dilation=1 everywhere.
        dilations = (1,) * blocks_for[variant]
    return build(variant, down=down, dilations=dilations)
