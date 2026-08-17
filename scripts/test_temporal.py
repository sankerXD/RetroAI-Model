#!/usr/bin/env python3
"""
Does the estimated depth hold still when the picture does?

    python scripts/test_temporal.py --console GBA --start 211509 --end 211514

A depth map that is right per frame but jitters between frames is worse than
no shading at all. Lighting derived from it would crawl over every static
surface, and crawling shadows on a still background are far more distracting
than flat ones - the eye locks onto motion that should not be there.

WHAT IS MEASURED

Depth is estimated per frame, then compared only where the PICTURE did not
change. Those pixels are the test: the input was identical, so any difference
in the output is the estimator being unstable rather than the scene moving.

  static drift   mean |depth change| where RGB is unchanged  <- the number
  moving drift   the same where RGB did change               <- the control

Static drift near zero means the map is usable as-is. A static drift close to
the moving one means the estimator is re-deciding the geometry every frame,
and the depth would have to be temporally filtered - or abandoned.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from PIL import Image, ImageDraw

MODEL = "depth-anything/Depth-Anything-V2-Small-hf"
# Below this an RGB pixel counts as unchanged, which at 8-bit is a hair above
# nothing - the captures are pixel-exact, so identical really is identical.
STATIC_TOLERANCE = 2.0


def normalise(depth: np.ndarray) -> np.ndarray:
    d = depth.astype("float32")
    return (d - d.min()) / max(1e-5, d.max() - d.min())


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--console", default="GBA")
    ap.add_argument("--start", required=True, help="timestamp fragment, e.g. 211509")
    ap.add_argument("--end", required=True)
    args = ap.parse_args()

    raw_dir = os.path.join("data", "raw", args.console)
    names = sorted(
        f for f in os.listdir(raw_dir)
        # Name is CONSOLE_WxH_YYYYMMDD-HHMMSS-mmm.png, so the time of day is
        # the second dash-separated field of the third underscore-separated one.
        if f.lower().endswith(".png")
        and args.start <= f.split("_")[2].split("-")[1] <= args.end
    )
    if len(names) < 3:
        print(f"only {len(names)} frames in that range - need a burst")
        return 1
    print(f"{len(names)} consecutive frames\n")

    import torch
    from transformers import pipeline

    device = "mps" if torch.backends.mps.is_available() else (
        "cuda" if torch.cuda.is_available() else "cpu")
    estimator = pipeline("depth-estimation", model=MODEL, device=device)

    frames, depths = [], []
    for name in names:
        src = Image.open(os.path.join(raw_dir, name)).convert("RGB")
        big = src.resize((src.width * 4, src.height * 4), Image.NEAREST)
        frames.append(np.asarray(big, dtype="float32"))
        depths.append(normalise(np.asarray(estimator(big)["depth"], dtype="float32")))

    static_drift, moving_drift, static_share = [], [], []
    for i in range(1, len(frames)):
        rgb_change = np.abs(frames[i] - frames[i - 1]).mean(2)
        depth_change = np.abs(depths[i] - depths[i - 1])
        static = rgb_change < STATIC_TOLERANCE
        if static.sum() < 100 or (~static).sum() < 100:
            continue
        static_drift.append(depth_change[static].mean())
        moving_drift.append(depth_change[~static].mean())
        static_share.append(static.mean())

    sd, md = float(np.mean(static_drift)), float(np.mean(moving_drift))
    print(f"unchanged pixels per frame pair: {100 * np.mean(static_share):.0f}%")
    print(f"  static drift  {sd:.4f}   <- input identical, so this is pure instability")
    print(f"  moving drift  {md:.4f}   <- control")
    print(f"  ratio         {sd / max(md, 1e-6):.2f}")
    print()
    if sd < 0.01:
        print("STABLE - usable without temporal filtering")
    elif sd < 0.03:
        print("MILD JITTER - a small temporal blend would settle it")
    else:
        print("UNSTABLE - shading from this would crawl on still surfaces")

    # A visible version of the same thing: consecutive depth maps, and the
    # frame-to-frame change with the genuinely moving parts masked away.
    n = min(5, len(depths))
    w, h = depths[0].shape[1], depths[0].shape[0]
    sheet = Image.new("RGB", (w * n, h * 2 + 44), (18, 18, 22))
    draw = ImageDraw.Draw(sheet)
    draw.text((8, 5), "depth per frame", fill=(235, 235, 240))
    draw.text((8, h + 27), "instability only (moving parts removed)", fill=(235, 235, 240))
    for i in range(n):
        sheet.paste(Image.fromarray((depths[i] * 255).astype("uint8")).convert("RGB"), (i * w, 22))
        if i == 0:
            continue
        rgb_change = np.abs(frames[i] - frames[i - 1]).mean(2)
        d = np.abs(depths[i] - depths[i - 1]) * (rgb_change < STATIC_TOLERANCE)
        # x14 so drift that matters is visible; pure black here is the good case.
        sheet.paste(
            Image.fromarray((np.clip(d * 14, 0, 1) * 255).astype("uint8")).convert("RGB"),
            (i * w, h + 44),
        )
    out = os.path.join("data", "temporal_depth.png")
    sheet.resize((sheet.width // 2, sheet.height // 2)).save(out)
    print(f"\n{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
