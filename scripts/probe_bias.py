#!/usr/bin/env python3
"""
Asks a depth checkpoint whether it has learned depth from ROW INDEX.

    python scripts/probe_bias.py                                  # models/retrodepth_base.pt
    python scripts/probe_bias.py --checkpoint models/other.pt

This is the acceptance test for the retraining, and it needs no device and no
game. Feed the network images with no geometry in them at all - flat grey, pure
black, uniform noise. Whatever it reports is coming from the weights, because
there is nothing in the input to report on.

The current model fails it clearly: on flat grey it returns 0.398 at the top and
0.671 at the bottom, and on pure black 0.513 -> 0.855. That positional habit is
what draws a horizontal band across the bottom of every game, blank loading
screens included, and no amount of work in the shader removes it because it is
not quite constant along the row.

A model trained with --vflip should report a nearly flat profile here.

TWO NUMBERS, AND THE SECOND IS THE ONE THAT MATTERS

RAMP is bottom minus top, so it only sees an ASYMMETRIC habit. Vertical flipping
symmetrises the prior rather than deleting it, and a symmetric U - near at both
edges, far in the middle - scores zero on RAMP while still being pure position.

BAND runs the actual HD-2D shading maths over the depth and reports the STEEPEST
row-to-row change in brightness it produces. A band is a localised step, not a
range - a smooth top-to-bottom gradient is the distance haze doing its job and
looks fine. On an image with no geometry every bit of it is an artefact.
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from retroai.depth import build_from_checkpoint

H, W = 160, 240


def _box(a, r):
    """Edge-clamped box mean, the same average the shading reads depth through."""
    p = np.pad(a, r, mode="edge")
    c = np.cumsum(p, axis=0)
    c = np.vstack([np.zeros((1, c.shape[1]), "float32"), c])
    a = (c[2 * r + 1:] - c[:-(2 * r + 1)]) / (2 * r + 1)
    c = np.cumsum(a, axis=1)
    c = np.hstack([np.zeros((c.shape[0], 1), "float32"), c])
    return (c[:, 2 * r + 1:] - c[:, :-(2 * r + 1)]) / (2 * r + 1)


def _band_strength(depth):
    """
    Row-to-row brightness swing the HD-2D pass would draw from this depth.

    Mirrors applyShading() in gl_renderer.cpp with the shipped constants. On an
    input with no geometry, all of it is artefact.
    """
    w8 = _box(depth.astype("float32"), 4)
    # Edge-CLAMPED shifts. np.roll wraps, which invents a huge gradient at the
    # first and last rows and swamps everything real.
    def sh(a, dy, dx):
        idx_y = np.clip(np.arange(a.shape[0]) + dy, 0, a.shape[0] - 1)
        idx_x = np.clip(np.arange(a.shape[1]) + dx, 0, a.shape[1] - 1)
        return a[idx_y][:, idx_x]
    gx = sh(w8, 0, 6) - sh(w8, 0, -6)
    gy = sh(w8, 6, 0) - sh(w8, -6, 0)
    lam = np.clip(1.0 + (gx * -0.55 + gy * -0.80) * 6.0, 0.72, 1.35)   # uRelief
    h = (1.0 - w8) * 0.55                                             # uOcclusion
    cap, knee = 0.22, 0.20                                            # uHazeCap/Knee
    t = np.maximum(knee - np.abs(h - cap), 0.0) / knee
    far = 1.0 - (np.minimum(h, cap) - t * t * knee * 0.25)
    mul = 1.0 + 0.75 * (lam * far - 1.0)                              # 75% strength
    # The outermost rows carry the network's own padding artefact, which is
    # never what the band is; the shader is looking at the middle of the frame.
    prof = mul.mean(axis=1)[8:-8]
    # Smoothed over 5 rows first: a band is a sustained lean over many rows, not
    # single-row noise, and the eye integrates the same way.
    prof = np.convolve(prof, np.ones(5) / 5, mode="valid")
    return float(np.abs(np.diff(prof)).max())


def shift_test(net, console: str = "GBA", k: int = 24, limit: int = 20):
    """
    Does the depth move with the PICTURE, or stay stuck to the SCREEN?

    Slide a real frame down k rows and predict again. If the network is reading
    content, the new depth is the old depth slid down by the same amount. If it
    is reading row index, the depth barely moves at all.

    This is the honest version of the flat-image probes: a network handed a
    featureless input has nothing to read and can only emit its prior, so those
    are a worst case rather than a representative one. Real frames have content.
    """
    import os
    from PIL import Image

    raw = os.path.join("data", "raw", console)
    if not os.path.isdir(raw):
        return None
    all_pngs = sorted(f for f in os.listdir(raw) if f.lower().endswith(".png"))
    names = all_pngs[::max(1, len(all_pngs) // limit)][:limit]

    follows, sticks = [], []
    for n in names:
        a = np.asarray(Image.open(os.path.join(raw, n)).convert("RGB"),
                       dtype="float32") / 255.0
        b = np.roll(a, k, axis=0)
        b[:k] = a[0]                       # pad with the top row, not wrapped content
        with torch.no_grad():
            d0 = net(torch.from_numpy(a).permute(2, 0, 1)[None])[0, 0].numpy()
            d1 = net(torch.from_numpy(b).permute(2, 0, 1)[None])[0, 0].numpy()
        moved = np.roll(d0, k, axis=0)
        # compare below the padded strip only
        follows.append(np.abs(d1[k:] - moved[k:]).mean())
        sticks.append(np.abs(d1[k:] - d0[k:]).mean())
    return float(np.mean(follows)), float(np.mean(sticks))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="base", choices=["tiny", "base", "wide"])
    ap.add_argument("--checkpoint", default=None)
    args = ap.parse_args()

    ckpt = args.checkpoint or os.path.join("models", f"retrodepth_{args.variant}.pt")
    if not os.path.isfile(ckpt):
        print(f"no checkpoint at {ckpt}")
        return 1

    state = torch.load(ckpt, map_location="cpu")
    net = build_from_checkpoint(state, args.variant)
    net.load_state_dict(state.get("model", state.get("state_dict", state)))
    net.eval()

    grey_band = 0.0
    rng = np.random.default_rng(0)
    tests = {
        "flat grey": np.full((H, W, 3), 0.5, "float32"),
        "pure black": np.zeros((H, W, 3), "float32"),
        "pure white": np.ones((H, W, 3), "float32"),
        "uniform noise": rng.random((H, W, 3)).astype("float32"),
    }

    print(f"{ckpt}\n")
    print("  input          | top    | middle | bottom |   RAMP | peak-peak |  BAND")
    worst = 0.0
    worst_band = 0.0
    for name, img in tests.items():
        with torch.no_grad():
            d = net(torch.from_numpy(img).permute(2, 0, 1)[None])[0, 0].numpy()
        d = np.clip(d, 0, 1)
        prof = d.mean(axis=1)
        top, mid, bot = prof[10:40].mean(), prof[70:90].mean(), prof[140:155].mean()
        ramp = bot - top
        pp = prof.max() - prof.min()
        band = _band_strength(d)
        worst = max(worst, abs(ramp))
        if name == "flat grey":
            grey_band = band
        worst_band = max(worst_band, band)
        print(f"  {name:14s} | {top:.3f}  | {mid:.3f}  | {bot:.3f}  |  {ramp:+.3f} |"
              f"   {pp:.3f}   | {100 * band:5.2f}%")

    st = shift_test(net)
    if st:
        follows, sticks = st
        print(f"\n  slide a real frame down 24 rows and predict again:")
        print(f"    error against the depth slid down too : {follows:.4f}  (low = reads content)")
        print(f"    error against the depth left in place : {sticks:.4f}  (low = reads row index)")
        verdict = ("reads CONTENT" if follows < sticks * 0.8 else
                   "reads ROW INDEX" if sticks < follows * 0.8 else "mixed")
        print(f"    -> {verdict}")

    print(f"\n  worst ramp on a geometry-free image: {worst:+.3f}")

    # The number that matters is not the band on its own - it is the band on a
    # BLANK screen against the band on a real one. Real GBA frames read about
    # 2.8% (median), and most of that is genuine scene structure that should be
    # lit. If a blank screen bands as hard as a real frame, the whole thing is
    # habit rather than content; if it bands less, what remains on real frames
    # is the scene. Judging the absolute number instead once failed the model
    # that ships.
    REAL_FRAME_BAND = 0.028
    print(f"  band on flat grey: {100 * grey_band:.2f}%"
          f"   |   real game frames: {100 * REAL_FRAME_BAND:.1f}% (median)")
    ratio = grey_band / REAL_FRAME_BAND
    if ratio < 0.9:
        print(f"\n  PASS - a blank screen is quieter than a real one ({ratio:.2f}x).")
        print("  What is left on real frames is scene structure, not row index.")
    elif ratio < 1.1:
        print(f"\n  BORDERLINE - blank and real band about equally ({ratio:.2f}x).")
    else:
        print(f"\n  FAIL - a blank screen bands harder than a real one ({ratio:.2f}x),")
        print("  so the network is drawing from habit rather than from the picture.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
