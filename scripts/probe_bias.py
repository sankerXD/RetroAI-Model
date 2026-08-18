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

A model trained with --vflip should report a nearly flat profile here. Judge the
RAMP column; the absolute level does not matter, since the depth is relative and
normalised per image anyway.
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch

from retroai.depth import build

H, W = 160, 240


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="base", choices=["tiny", "base", "wide"])
    ap.add_argument("--checkpoint", default=None)
    args = ap.parse_args()

    ckpt = args.checkpoint or os.path.join("models", f"retrodepth_{args.variant}.pt")
    if not os.path.isfile(ckpt):
        print(f"no checkpoint at {ckpt}")
        return 1

    net = build(args.variant)
    state = torch.load(ckpt, map_location="cpu")
    net.load_state_dict(state.get("model", state.get("state_dict", state)))
    net.eval()

    rng = np.random.default_rng(0)
    tests = {
        "flat grey": np.full((H, W, 3), 0.5, "float32"),
        "pure black": np.zeros((H, W, 3), "float32"),
        "pure white": np.ones((H, W, 3), "float32"),
        "uniform noise": rng.random((H, W, 3)).astype("float32"),
    }

    print(f"{ckpt}\n")
    print("  input          | top    | middle | bottom |   RAMP")
    worst = 0.0
    for name, img in tests.items():
        with torch.no_grad():
            d = net(torch.from_numpy(img).permute(2, 0, 1)[None])[0, 0].numpy()
        d = np.clip(d, 0, 1)
        prof = d.mean(axis=1)
        top, mid, bot = prof[10:40].mean(), prof[70:90].mean(), prof[140:155].mean()
        ramp = bot - top
        worst = max(worst, abs(ramp))
        print(f"  {name:14s} | {top:.3f}  | {mid:.3f}  | {bot:.3f}  |  {ramp:+.3f}")

    print(f"\n  worst ramp on a geometry-free image: {worst:+.3f}")
    if worst < 0.05:
        print("  PASS - the network reads the picture, not the row number.")
    elif worst < 0.15:
        print("  BETTER, but a positional habit is still there.")
    else:
        print("  FAIL - depth is still largely a function of row index.")
        print("  (the model shipped before this change scores about 0.27)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
