#!/usr/bin/env python3
"""
Marks the interface panels in each frame, so the trainer can skip them.

    python scripts/prepare_uimask.py --console GBA

Reads   data/raw/<CONSOLE>/*.png
Writes  data/uimask/<CONSOLE>/<name>.png   255 = supervise here, 0 = ignore

WHY NOT JUST DROP THOSE FRAMES

Dropping them was tried and measured. A dialogue box is not geometry - Depth
Anything marks one as very near - so those frames teach the student that the
bottom of the screen is close, which is what puts a horizontal band across the
bottom of every game at runtime.

But the box is a small part of the frame, and the rest of it is perfectly good
scene. Against the teacher's own targets:

    all 833 frames, every pixel supervised     ramp +0.494
    576 frames kept by dropping (31% lost)     ramp +0.420   -15%
    all 833 frames, panel PIXELS excluded      ramp +0.408   -18%

Masking wins on both counts: it removes more of the bias and costs 16% of the
pixels instead of 31% of the frames, which matters on a corpus this size.

WHAT IT DOES NOT FIX

Most of that ramp is not the dialogue boxes at all - it is the teacher's own
photographic prior, that the bottom of a picture is the ground and the ground is
near. It survives on clean scene frames and is CONSISTENT across all of them,
which is what lets the network learn depth from row index instead of from the
picture. Only train_depth.py --vflip addresses that. This step is worth doing,
but it is the smaller half by a wide margin.
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from PIL import Image

from retroai.panels import panels


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--console", default="GBA")
    args = ap.parse_args()

    raw = os.path.join("data", "raw", args.console)
    out = os.path.join("data", "uimask", args.console)
    if not os.path.isdir(raw):
        print(f"no frames at {raw}")
        return 1
    os.makedirs(out, exist_ok=True)

    names = sorted(f for f in os.listdir(raw) if f.lower().endswith(".png"))
    covered = 0.0
    for i, n in enumerate(names, 1):
        rgb = np.asarray(Image.open(os.path.join(raw, n)).convert("RGB"),
                         dtype="float32") / 255.0
        mask, _ = panels(rgb)
        covered += float(mask.mean())
        Image.fromarray(((~mask) * 255).astype("uint8")).save(os.path.join(out, n))
        if i % 100 == 0:
            print(f"  {i}/{len(names)}")

    print(f"\nwrote {len(names)} masks to {out}")
    print(f"{100 * covered / max(len(names), 1):.0f}% of pixels marked as interface "
          f"and excluded from the loss")
    return 0


if __name__ == "__main__":
    sys.exit(main())
