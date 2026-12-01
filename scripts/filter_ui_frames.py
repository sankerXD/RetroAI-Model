#!/usr/bin/env python3
"""
Moves frames whose bottom is mostly a dialogue box out of the training set.

    python scripts/filter_ui_frames.py --console GBA            # report only
    python scripts/filter_ui_frames.py --console GBA --apply    # move them
    python scripts/filter_ui_frames.py --console GBA --restore  # put them back

WHY

A dialogue box is not geometry. Depth Anything marks one as very near, so every
frame with a box across the bottom teaches the student "the bottom of the screen
is close" - and the student learns that as a function of ROW INDEX, not of
content. Proof: feed the trained net a flat grey image with no geometry at all
and it still reports the bottom as near, ramping +0.15 from top to bottom, and
+0.30 on pure black. That positional habit is what puts a horizontal band across
the bottom of every game, blank loading screens included.

WHAT THIS DOES AND DOES NOT FIX

Measured over the 833-frame GBA corpus, the teacher's top-to-bottom ramp is

    +0.644  on the 161 frames with a big bottom panel   (19%)
    +0.458  on the 672 frames without one

so removing them takes about 29% off. The remaining +0.458 is the teacher's own
photographic prior - the bottom of a photo is the ground, and the ground is
near - and it is present on clean scene frames. It is also CONSISTENT across
every frame, which is what lets the network learn it positionally.

To stop that, the position itself has to stop being predictive, which is what
train_depth.py's --vflip does. Filtering and flipping attack different halves;
neither is a substitute for the other.

Moved files go to data/raw/<CONSOLE>_uipanel/ and are fully restorable, matching
how the cleaning step parks its rejects.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from PIL import Image

from retroai.panels import panels

# Fraction of the bottom third that must be panel for the frame to be pulled.
BOTTOM_FROM = 107
COVERAGE = 0.25
# ...and the top third must be mostly clear. The detector occasionally accepts a
# rectangle covering the whole frame on scene art with long straight edges. In
# the app that is harmless - the lighting just switches off for that frame - but
# here it would discard perfectly good training data, and the thing being
# removed is by definition bottom-ANCHORED.
TOP_TO = 53
TOP_MAX = 0.15


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--console", default="GBA")
    ap.add_argument("--apply", action="store_true", help="actually move the files")
    ap.add_argument("--restore", action="store_true", help="move them back")
    args = ap.parse_args()

    raw = os.path.join("data", "raw", args.console)
    depth = os.path.join("data", "depth", args.console)
    park_raw = os.path.join("data", "raw", f"{args.console}_uipanel")
    park_depth = os.path.join("data", "depth", f"{args.console}_uipanel")

    if args.restore:
        moved = 0
        for src, dst in ((park_raw, raw), (park_depth, depth)):
            if not os.path.isdir(src):
                continue
            for n in sorted(os.listdir(src)):
                shutil.move(os.path.join(src, n), os.path.join(dst, n))
                moved += 1
        print(f"restored {moved} files")
        return 0

    if not os.path.isdir(raw):
        print(f"no frames at {raw}")
        return 1

    names = sorted(f for f in os.listdir(raw) if f.lower().endswith(".png"))
    hits = []
    for i, n in enumerate(names, 1):
        rgb = np.asarray(Image.open(os.path.join(raw, n)).convert("RGB"),
                         dtype="float32") / 255.0
        mask, _ = panels(rgb)
        cover = float(mask[BOTTOM_FROM:].mean())
        top = float(mask[:TOP_TO].mean())
        if cover > COVERAGE and top < TOP_MAX:
            hits.append((n, cover))
        if i % 100 == 0:
            print(f"  scanned {i}/{len(names)}")

    print(f"\n{len(hits)} of {len(names)} frames have a big bottom panel "
          f"({100 * len(hits) / max(len(names), 1):.0f}%)")
    for n, c in hits[:10]:
        print(f"    {n}  bottom coverage {c:.2f}")
    if len(hits) > 10:
        print(f"    ... and {len(hits) - 10} more")

    if not args.apply:
        print("\nreport only - pass --apply to move them, --restore to undo")
        return 0

    os.makedirs(park_raw, exist_ok=True)
    os.makedirs(park_depth, exist_ok=True)
    for n, _ in hits:
        shutil.move(os.path.join(raw, n), os.path.join(park_raw, n))
        d = os.path.join(depth, n)
        if os.path.exists(d):
            shutil.move(d, os.path.join(park_depth, n))
    print(f"\nmoved {len(hits)} frames to {park_raw} (and their depth targets)")
    print(f"{len(names) - len(hits)} frames remain for training")
    return 0


if __name__ == "__main__":
    sys.exit(main())
