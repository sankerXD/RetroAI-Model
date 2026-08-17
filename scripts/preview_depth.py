#!/usr/bin/env python3
"""
Does an estimated depth map beat luminance as the basis for the lighting?

    python scripts/preview_depth.py --console GBA --samples 3

Four panels per frame:

    nearest 4x | estimated depth | shading from luminance | shading from depth

WHAT IS ACTUALLY BEING TESTED

The HD-2D pass needs to know which way surfaces face and what occludes what.
There is no geometry in a captured frame, so the first version used luminance
as a stand-in for height. That works because this art paints lit tops brighter
than shaded sides - but it cannot distinguish dark from far, so a dark object
on a pale floor is lit as a hole rather than a bump.

Depth estimation would answer the question properly. Whether it CAN here is
the open part: these models are trained on photographs, and a 240x160 frame of
sprite art is nothing like their training distribution. Top-down RPG maps are
also a poor fit conceptually - most of the scene is at much the same distance,
and what matters is height and occlusion rather than range.

So this is a test, not an implementation. Look at the depth panel first: if it
separates floor from wall from character, the approach is worth distilling into
something real-time. If it is noise, that is worth knowing in ten minutes
rather than after a training run - the same discipline that killed the
repainting route before it cost a day.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from PIL import Image, ImageDraw

from retroai.hd2d import bloom, depth_shading, grade, shading, tilt_shift, vignette

MODEL = "depth-anything/Depth-Anything-V2-Small-hf"


def finish(rgb: np.ndarray) -> Image.Image:
    """Everything after the lighting, so the two variants differ only there."""
    out = tilt_shift(rgb)
    out = bloom(out)
    out = grade(out)
    out = vignette(out)
    return Image.fromarray((np.clip(out, 0, 1) * 255 + 0.5).astype("uint8"))


def colourise(depth: np.ndarray) -> Image.Image:
    """Near = warm, far = cold, so the panel is readable at a glance."""
    d = (depth - depth.min()) / max(1e-5, depth.max() - depth.min())
    rgb = np.stack([d, np.clip(1.0 - np.abs(d - 0.5) * 2.0, 0, 1), 1.0 - d], axis=-1)
    return Image.fromarray((rgb * 255).astype("uint8"))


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

    import torch
    from transformers import pipeline

    device = "mps" if torch.backends.mps.is_available() else (
        "cuda" if torch.cuda.is_available() else "cpu")
    print(f"device: {device}\nloading {MODEL}")
    estimator = pipeline("depth-estimation", model=MODEL, device=device)

    files = sorted(f for f in os.listdir(raw_dir) if f.lower().endswith(".png"))
    if args.files:
        names = args.files
    else:
        import random
        random.seed(3)
        names = random.sample(files, min(args.samples, len(files)))

    for name in names:
        src = Image.open(os.path.join(raw_dir, name)).convert("RGB")
        nearest = src.resize((src.width * 4, src.height * 4), Image.NEAREST)
        base = np.asarray(nearest, dtype="float32") / 255.0

        # Fed at 4x: the model expects something photograph-sized, and nearest
        # keeps the pixels honest while getting the resolution up.
        depth = np.asarray(estimator(nearest)["depth"], dtype="float32")

        panels = [
            ("nearest 4x", nearest),
            ("estimated depth", colourise(depth)),
            ("shading from luminance", finish(shading(base))),
            ("shading from depth", finish(depth_shading(base, depth))),
        ]

        w, h = nearest.size
        sheet = Image.new("RGB", (w * len(panels), h + 22), (18, 18, 22))
        draw = ImageDraw.Draw(sheet)
        for i, (label, img) in enumerate(panels):
            sheet.paste(img, (i * w, 22))
            draw.text((i * w + 8, 5), label, fill=(235, 235, 240))
        path = os.path.join("data", f"depth_{os.path.splitext(name)[0][-9:]}.png")
        sheet.save(path)
        print(f"  {path}")

    print("\nJudge the depth panel first. If floor, wall and character are not")
    print("separated there, the lighting built on it cannot be right either.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
