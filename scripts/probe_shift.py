#!/usr/bin/env python3
"""
Where does the shading wobble when the picture scrolls?

    python scripts/probe_shift.py
    python scripts/probe_shift.py --frames 40 --max-shift 16

THE SYMPTOM THIS IS FOR

Walking upward, the shading swims: the shape of the light changes and it does
so BACK AND FORTH, a wave running up and down rather than a drift. On-device
bisection put all of it in the lighting - the bokeh and bloom rings are clean,
and the picture with the lighting alone reproduces it in full.

A back-and-forth wobble under a STEADY scroll is not noise. Noise does not
return. It says the output is a deterministic function of where the content
sits relative to some fixed grid, which is shift-variance, and shift-variance
has a period. Two things in this pipeline have one:

  network   the head is a stride-2 conv and the tail is a PixelShuffle, so the
            even and odd output rows are synthesised by different channels of
            the same half-resolution map. PERIOD 2.
  mip read  the shader reads depth through textureLod(..., 3.0), an 8x8 box
            decimation anchored to the texture grid, reconstructed bilinearly.
            The content moves through it while the boxes stay put. PERIOD 8.

Both are measured here, separately, and then together in the only unit that
counts: how much the final shading multiplier changes per pixel of scroll.

WHY THIS WAS NEVER SEEN OFFLINE

retroai/hd2d.py models that depth read as _box(depth, 4) - a separable box mean
at full resolution, commented as "~ mip level 3". It is not mip level 3. A box
mean is shift-INVARIANT: translate the input and the output translates with it.
An anchored mip is not. Every offline evaluation of this pass has therefore run
against a filter that cannot exhibit the defect.

That is the same mistake twice. An earlier attempt to remove a horizontal band
took its wide average from mip level 6, was validated against an edge-clamped
box mean written in numpy, and did nothing whatsoever on the device - because
the numpy and the GL were not the same operation either. A MODEL OF THE
IMPLEMENTATION IS NOT THE IMPLEMENTATION, and the app repository now compares
the two on every build rather than by hand.

WHAT THE NUMBERS MEAN

For each shift the picture is moved, re-estimated, and moved back. A pipeline
that is shift-equivariant returns the frame it started with, so anything left
is the defect. Reported as a fraction of the shading's full range, and next to
a control: the change the shading legitimately undergoes between two different
frames. A wobble worth chasing has to be a real fraction of that.
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from PIL import Image

from retroai.depth import build_from_checkpoint
from retroai import hd2d

H, W = 160, 240


# --------------------------------------------------------------------------
# The two candidate depth reads, as the SHADER performs them.
# --------------------------------------------------------------------------

def gl_mip_lod3(depth: np.ndarray) -> np.ndarray:
    """
    textureLod(tex, uv, 3.0) on a 240x160 texture, as GL actually does it.

    glGenerateMipmap halves repeatedly with a 2x2 box, so level 3 is an 8x8
    average on a grid anchored at multiples of 8 - not a sliding window. The
    fragment then samples that 30x20 image bilinearly. Both halves matter: the
    decimation aliases anything finer than 16 native pixels, and the bilinear
    reconstruction puts a slope discontinuity on every 8-pixel cell boundary,
    at a FIXED position on screen while the content slides past it.
    """
    d = depth.astype("float32")
    for _ in range(3):
        h, w = d.shape
        d = d[:h - h % 2, :w - w % 2]
        d = d.reshape(d.shape[0] // 2, 2, d.shape[1] // 2, 2).mean((1, 3))

    # Bilinear back to native, sampling at the same uv the fragment uses:
    # uv = (i + 0.5) / size at native, which lands at (i + 0.5) / 8 - 0.5 in
    # level-3 texel coordinates.
    lh, lw = d.shape
    ys = (np.arange(H) + 0.5) / 8.0 - 0.5
    xs = (np.arange(W) + 0.5) / 8.0 - 0.5
    y0 = np.clip(np.floor(ys).astype(int), 0, lh - 1)
    x0 = np.clip(np.floor(xs).astype(int), 0, lw - 1)
    y1 = np.clip(y0 + 1, 0, lh - 1)
    x1 = np.clip(x0 + 1, 0, lw - 1)
    fy = np.clip(ys - np.floor(ys), 0, 1)[:, None]
    fx = np.clip(xs - np.floor(xs), 0, 1)[None, :]
    top = d[y0][:, x0] * (1 - fx) + d[y0][:, x1] * fx
    bot = d[y1][:, x0] * (1 - fx) + d[y1][:, x1] * fx
    return top * (1 - fy) + bot * fy


def sliding_box(depth: np.ndarray, radius: int = 4) -> np.ndarray:
    """
    The proposed replacement, and what hd2d.py has always modelled: a real
    sliding box mean at native resolution. Shift-invariant by construction -
    translate the input and the output translates exactly with it.
    """
    return hd2d._box(depth.astype("float32"), radius)


# --------------------------------------------------------------------------
# The shading, driven by whichever depth read is under test.
# --------------------------------------------------------------------------

def shading_multiplier(depth: np.ndarray, wide_fn) -> np.ndarray:
    """
    lambert * far from applyShading(), with the shipped uniforms. Returns the
    multiplier the picture gets scaled by, which is the thing the eye sees.

    uDepthBias is 0 on the device, so detail == wide and the row profile drops
    out; this mirrors that rather than the code path it disabled.
    """
    wide = wide_fn(depth)
    gx = hd2d._shift(wide, 0, 6) - hd2d._shift(wide, 0, -6)
    gy = hd2d._shift(wide, 6, 0) - hd2d._shift(wide, -6, 0)
    lambert = np.clip(1.0 + (gx * -0.55 + gy * -0.80) * 6.0, 0.72, 1.35)
    far = 1.0 - hd2d.soft_min((1.0 - wide) * 0.55, 0.22, 0.20)
    return lambert * far


def shift_down(a: np.ndarray, k: int) -> np.ndarray:
    """Scroll the content down k rows, padding with the edge row - not wrapped."""
    if k == 0:
        return a.copy()
    out = np.empty_like(a)
    out[:k] = a[0]
    out[k:] = a[:-k]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--console", default="GBA")
    ap.add_argument("--checkpoint", default="models/retrodepth_base.pt")
    ap.add_argument("--frames", type=int, default=24)
    ap.add_argument("--max-shift", type=int, default=16)
    ap.add_argument("--margin", type=int, default=8, metavar="ROWS",
                    help="rows discarded below the fabricated top pad before "
                         "anything is compared. The pad is not the content that "
                         "was really above those rows, so every row the network "
                         "can see it from is contaminated - and the network's "
                         "reach is its EFFECTIVE receptive field, not the 8 this "
                         "started at. Sweep it: a residual that falls as the "
                         "margin widens was the probe's, one that holds is the "
                         "network's.")
    args = ap.parse_args()

    state = torch.load(args.checkpoint, map_location="cpu")
    net = build_from_checkpoint(state)
    net.load_state_dict(state.get("model", state.get("state_dict", state)))
    net.eval()
    print(f"{args.checkpoint}: variant {state.get('variant', 'base')}, "
          f"down {state.get('down', 2)}")

    raw = os.path.join("data", "raw", args.console)
    names = sorted(f for f in os.listdir(raw) if f.lower().endswith(".png"))
    names = names[:: max(1, len(names) // args.frames)][: args.frames]
    print(f"{len(names)} frames, shifts 0..{args.max_shift}\n")

    # Per shift: the three errors, each averaged over frames. Rows outside the
    # padded strip only, so the fabricated edge never enters a number.
    net_err = np.zeros(args.max_shift + 1)
    mip_err = np.zeros(args.max_shift + 1)
    box_err = np.zeros(args.max_shift + 1)
    full_err = np.zeros(args.max_shift + 1)
    fixed_err = np.zeros(args.max_shift + 1)
    counts = 0

    # Control: how much the shading changes between two genuinely different
    # frames. Without this the wobble is a number with no scale on it (12.6).
    control = []
    prev_mul = None

    for name in names:
        rgb = np.asarray(Image.open(os.path.join(raw, name)).convert("RGB"),
                         dtype="float32") / 255.0
        if rgb.shape[:2] != (H, W):
            continue
        with torch.no_grad():
            t = torch.from_numpy(rgb).permute(2, 0, 1)[None]
            d0 = net(t)[0, 0].numpy()

        mul0_mip = shading_multiplier(d0, gl_mip_lod3)
        mul0_box = shading_multiplier(d0, sliding_box)
        if prev_mul is not None:
            control.append(np.abs(mul0_mip - prev_mul).mean())
        prev_mul = mul0_mip

        for k in range(args.max_shift + 1):
            v = slice(k + args.margin, H - 8)   # skip the pad, its reach, and the border

            # (a) the network alone: shift in, estimate, shift back.
            with torch.no_grad():
                tk = torch.from_numpy(shift_down(rgb, k)).permute(2, 0, 1)[None]
                dk = net(tk)[0, 0].numpy()
            net_err[k] += np.abs(dk[v] - shift_down(d0, k)[v]).mean()

            # (b) the mip read alone, network held PERFECT: feed it the exact
            #     shifted depth, so anything it reports is the read's own.
            ideal = shift_down(d0, k)
            mip_err[k] += np.abs(
                shading_multiplier(ideal, gl_mip_lod3)[v]
                - shift_down(mul0_mip, k)[v]).mean()

            # (c) the same with a sliding box - the proposed fix, same input.
            box_err[k] += np.abs(
                shading_multiplier(ideal, sliding_box)[v]
                - shift_down(mul0_box, k)[v]).mean()

            # (d) both together, which is what the device runs.
            full_err[k] += np.abs(
                shading_multiplier(dk, gl_mip_lod3)[v]
                - shift_down(mul0_mip, k)[v]).mean()

            # (e) both together with the mip replaced. The end-to-end number,
            #     and the only one that answers "is it fixed" - (b) and (c)
            #     hold the network perfect, which it is not.
            fixed_err[k] += np.abs(
                shading_multiplier(dk, sliding_box)[v]
                - shift_down(mul0_box, k)[v]).mean()
        counts += 1

    if counts == 0:
        print("no frames at 240x160")
        return 1
    net_err /= counts
    mip_err /= counts
    box_err /= counts
    full_err /= counts
    fixed_err /= counts
    ctl = float(np.mean(control)) if control else float("nan")

    print("shift   net depth   mip read   sliding box   both (mip)   both (fixed)")
    print("        (0..1)      shading    shading       shading      shading")
    for k in range(args.max_shift + 1):
        print(f"{k:4d}    {net_err[k]:.5f}     {mip_err[k]:.5f}    "
              f"{box_err[k]:.5f}       {full_err[k]:.5f}      {fixed_err[k]:.5f}")

    print(f"\ncontrol: shading change between two different frames  {ctl:.5f}")

    # A period shows up as a difference between the odd and even shifts (2) or
    # as a peak at the half-cell (8). Reported rather than eyeballed.
    def parity(a):
        odd = a[1::2][:6].mean()
        even = a[2::2][:6].mean()
        return odd, even

    o, e = parity(net_err)
    print(f"\nnetwork  odd shifts {o:.5f}  even shifts {e:.5f}"
          f"   ratio {o / max(e, 1e-9):.2f}   <- period 2 if this is > 1")
    if args.max_shift >= 8:
        print(f"mip read at shift 4 (half cell) {mip_err[4]:.5f}"
              f"   at shift 8 (full cell) {mip_err[8]:.5f}"
              f"   <- period 8 if 4 >> 8")
        print(f"box read at shift 4             {box_err[4]:.5f}"
              f"   at shift 8            {box_err[8]:.5f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
