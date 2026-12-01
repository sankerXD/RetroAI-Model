#!/usr/bin/env python3
"""
Runs the whole HD-2D pass over a few frames and writes a comparison sheet.

    python scripts/preview_hd2d.py --console GBA --samples 3

Four columns: the source frame, RetroDepth's estimate, the interface-panel mask,
and the result. Looking at the middle two is the point - almost every mistake
this pass has made was visible in the depth or the mask long before it was
visible in the output, and section "先看输出" in implementation.md is there
because twice it was not looked at.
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
from retroai.hd2d import hd2d
from retroai.panels import panels


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--console", default="GBA")
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--variant", default="base")
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--scale", type=int, default=2, help="output zoom, nearest")
    args = ap.parse_args()

    raw_dir = os.path.join("data", "raw", args.console)
    if not os.path.isdir(raw_dir):
        print(f"no frames at {raw_dir} - see the README on the corpus")
        return 1

    ckpt = args.checkpoint or os.path.join("models", f"retrodepth_{args.variant}.pt")
    if not os.path.isfile(ckpt):
        print(f"no checkpoint at {ckpt}")
        return 1
    state = torch.load(ckpt, map_location="cpu")
    net = build_from_checkpoint(state, args.variant)
    net.load_state_dict(state.get("model", state.get("state_dict", state)))
    net.eval()

    names = sorted(f for f in os.listdir(raw_dir) if f.lower().endswith(".png"))
    step = max(1, len(names) // max(args.samples, 1))
    rows = []
    for name in names[::step][: args.samples]:
        rgb = np.asarray(Image.open(os.path.join(raw_dir, name)).convert("RGB"),
                         dtype="float32") / 255.0
        with torch.no_grad():
            depth = net(torch.from_numpy(rgb).permute(2, 0, 1)[None])[0, 0].numpy()
        depth = np.clip(depth, 0, 1)
        mask, _ = panels(rgb)
        out = hd2d(rgb, depth, mask.astype("float32"))
        grey = lambda a: np.repeat(a[..., None], 3, axis=2)
        rows.append(np.concatenate([rgb, grey(depth), grey(mask.astype("float32")), out],
                                   axis=1))
        print(f"  {name}  panels {100 * mask.mean():.0f}%")

    sheet = np.clip(np.concatenate(rows, axis=0), 0, 1)
    img = Image.fromarray((sheet * 255).astype("uint8"))
    if args.scale > 1:
        img = img.resize((img.width * args.scale, img.height * args.scale),
                         Image.NEAREST)
    dst = args.out or os.path.join("data", f"hd2d_{args.console}.png")
    os.makedirs(os.path.dirname(dst) or ".", exist_ok=True)
    img.save(dst)
    print(f"\nsource | depth | panels | result  ->  {dst}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
