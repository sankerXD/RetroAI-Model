#!/usr/bin/env python3
"""
HD-2D style pass: modernise the light, leave the pixels alone.

    python scripts/preview_hd2d.py --console GBA --samples 3

WHY THIS INSTEAD OF REPAINTING

Generative repainting was measured against this corpus and does not work here.
The teacher only changes anything where the artist drew a hard edge - sprite
outlines, bitmap glyphs, texture - and that is precisely where its changes are
damage rather than improvement. Masking those areas off leaves it painting only
the flat regions, where by definition there was nothing to paint: measured, the
teacher differs from a plain nearest upscale by 15.4/255 inside the protected
areas and 1.7/255 outside them. Permit it where it is safe and it does nothing;
permit it where it does something and it destroys faces and text. There is no
setting in between.

HD-2D sidesteps the whole conflict, because that is what HD-2D actually is: the
sprites stay pixel art, and what gets modernised is the lighting and the depth
cues around them. Every effect here is global and non-generative - not one of
the artist's pixels is replaced, only lit differently.

  bloom        bright areas bleed, the way they do on a real display
  tilt-shift   a focus band with blur above and below, which is the single
               most recognisable HD-2D cue and needs no depth estimation -
               a fixed band is a good enough stand-in for a real depth buffer
  grading      cool shadows, warm highlights, a gentle S-curve
  vignette     draws the eye to the middle

The focus band is why this reads as depth: the eye takes "sharp in the middle,
soft at top and bottom" as a shallow depth of field, and in a side-on 2D game
the top of the frame really is farther away.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from PIL import Image


from retroai.hd2d import hd2d


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--console", default="GBA")
    ap.add_argument("--samples", type=int, default=3)
    ap.add_argument("--files", nargs="*", default=None)
    args = ap.parse_args()

    raw_dir = os.path.join("data", "raw", args.console)
    if not os.path.isdir(raw_dir):
        print(f"no frames at {raw_dir}")
        return 1

    files = sorted(f for f in os.listdir(raw_dir) if f.lower().endswith(".png"))
    if args.files:
        names = args.files
    else:
        import random
        random.seed(3)
        names = random.sample(files, min(args.samples, len(files)))

    from PIL import ImageDraw
    for name in names:
        src = Image.open(os.path.join(raw_dir, name)).convert("RGB")
        nearest = src.resize((src.width * 4, src.height * 4), Image.NEAREST)
        no_shade = hd2d(src, shade=False)
        shaded = hd2d(src, shade=True)

        panels = [("nearest 4x", nearest),
                  ("HD-2D no shading", no_shade),
                  ("HD-2D + shading", shaded)]
        sheet = Image.new("RGB", (nearest.width * 3, nearest.height + 22), (18, 18, 22))
        draw = ImageDraw.Draw(sheet)
        for i, (label, img) in enumerate(panels):
            sheet.paste(img, (i * nearest.width, 22))
            draw.text((i * nearest.width + 8, 5), label, fill=(235, 235, 240))
        path = os.path.join("data", f"hd2d_{os.path.splitext(name)[0][-9:]}.png")
        sheet.save(path)
        print(f"  {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
