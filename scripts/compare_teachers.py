#!/usr/bin/env python3
"""
Puts candidate teachers side by side so the target can be chosen by eye.

    python scripts/compare_teachers.py --console GBA

Writes data/teacher_compare_<name>.png, one strip per sample frame:

    nearest 4x | anime6B direct | anime6B via 2x pre-upscale

WHY THIS EXISTS

The first teacher was picked on reputation and it was the wrong tool. Models
trained on anime illustration assume their input is a degraded version of a
smooth drawing, so they treat a sprite's hard edges as compression damage to be
smoothed away and 8-pixel bitmap text as blur to be reconstructed. Pixel art is
not a degraded drawing - it is finished work at its own resolution, and the
hard edges are the art. On pre-rendered illustration the same model does well,
which is exactly what makes the failure easy to miss on a first look.

Whatever the student is trained against is what it will learn to produce, so
this choice is worth more than any amount of architecture tuning afterwards.

THE PRE-UPSCALE VARIANT

Nearest-upscale to 2x first, run the teacher, then take the result back down.
The teacher then sees structures at twice the size relative to its receptive
field, which may stop it reading whole sprites as noise. Cheap to test, and no
new weights needed - worth knowing before hunting for a different model.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from PIL import Image

from retroai.target import blend, edge_mask, repaint, run_teacher
from retroai.teacher import load_teacher, pick_device

DEFAULT_TEACHER = "models/teacher/RealESRGAN_x4plus_anime_6B.pth"
LABEL_H = 22


def pick_samples(raw_dir: str, count: int) -> list[str]:
    """
    Spreads the samples over edge density, because that is the axis the
    failure lives on: flat scenes survive any teacher, dense sprite-and-text
    screens are where they come apart.
    """
    files = sorted(f for f in os.listdir(raw_dir) if f.lower().endswith(".png"))
    scored = []
    for name in files:
        grey = np.asarray(Image.open(os.path.join(raw_dir, name)).convert("L"), dtype=int)
        scored.append((np.mean(np.abs(np.diff(grey, axis=1)) > 24), name))
    scored.sort()
    idx = np.linspace(0, len(scored) - 1, count).astype(int)
    return [scored[i][1] for i in idx]


def strip(panels: list[tuple[str, Image.Image]]) -> Image.Image:
    from PIL import ImageDraw

    w, h = panels[0][1].size
    sheet = Image.new("RGB", (w * len(panels), h + LABEL_H), (18, 18, 22))
    draw = ImageDraw.Draw(sheet)
    for i, (label, img) in enumerate(panels):
        sheet.paste(img, (i * w, LABEL_H))
        draw.text((i * w + 8, 5), label, fill=(235, 235, 240))
    return sheet


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--console", default="GBA")
    ap.add_argument("--teacher", default=DEFAULT_TEACHER)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--samples", type=int, default=4)
    ap.add_argument("--files", nargs="*", default=None, help="specific frames instead of auto-picked")
    args = ap.parse_args()

    raw_dir = os.path.join("data", "raw", args.console)
    if not os.path.isdir(raw_dir):
        print(f"no frames at {raw_dir}")
        return 1
    if not os.path.isfile(args.teacher):
        print(f"teacher weights missing: {args.teacher}")
        return 1

    names = args.files or pick_samples(raw_dir, args.samples)
    device = pick_device(args.device)
    model = load_teacher(args.teacher, device)
    print(f"device: {device}\ncomparing on {len(names)} frames\n")

    for name in names:
        src = Image.open(os.path.join(raw_dir, name)).convert("RGB")
        w, h = src.size

        nearest = src.resize((w * 4, h * 4), Image.NEAREST)
        direct = run_teacher(model, src, device)
        # 2x nearest first, teacher, then back down to the same 4x total.
        via_pre = repaint(model, src, device)

        mask = edge_mask(src, 4)
        blended = blend(nearest, via_pre, mask)

        out = strip([
            ("nearest 4x", nearest),
            ("anime6B", direct),
            ("anime6B + 2x pre", via_pre),
            ("BLEND: edges kept, flats repainted", blended),
        ])
        path = os.path.join("data", f"teacher_compare_{os.path.splitext(name)[0][-9:]}.png")
        out.save(path)
        print(f"  {path}")

    print("\nPick by looking at sprite edges and small text, not at backgrounds -")
    print("backgrounds flatter any of these, and text is where they break.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
