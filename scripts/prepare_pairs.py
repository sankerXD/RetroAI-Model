#!/usr/bin/env python3
"""
Runs the teacher over the captured frames to build the training targets.

    python scripts/prepare_pairs.py --console GBA

Reads   data/raw/<CONSOLE>/*.png     native-resolution frames off the device
Writes  data/pairs/<CONSOLE>/<name>.png   the teacher's 4x rendering of each

The low-resolution half of every pair is the raw file itself, so nothing is
duplicated; training pairs them up by name.

Safe to interrupt and re-run - finished files are skipped, which matters
because this is the slow step and the machine running it may be the one
without a way to ask questions.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
from PIL import Image

from retroai.teacher import load_teacher, pick_device

DEFAULT_TEACHER = "models/teacher/RealESRGAN_x4plus_anime_6B.pth"


def to_tensor(image: Image.Image) -> torch.Tensor:
    import numpy as np

    arr = np.asarray(image.convert("RGB"), dtype="float32") / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def to_image(tensor: torch.Tensor) -> Image.Image:
    import numpy as np

    arr = tensor.squeeze(0).clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    return Image.fromarray((arr * 255.0 + 0.5).astype("uint8"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--console", default="GBA", help="subdirectory under data/raw")
    ap.add_argument("--teacher", default=DEFAULT_TEACHER)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--limit", type=int, default=0, help="stop after N images (0 = all)")
    ap.add_argument("--redo", action="store_true", help="regenerate targets that already exist")
    args = ap.parse_args()

    raw_dir = os.path.join("data", "raw", args.console)
    out_dir = os.path.join("data", "pairs", args.console)

    if not os.path.isdir(raw_dir):
        print(f"no frames at {raw_dir}")
        print("pull them off the handheld first, e.g.")
        print(f"  adb pull /storage/emulated/0/RetroAIScaler/dataset/{args.console} {raw_dir}")
        return 1

    if not os.path.isfile(args.teacher):
        print(f"teacher weights missing: {args.teacher}")
        print("download RealESRGAN_x4plus_anime_6B.pth into models/teacher/ from")
        print("  https://github.com/xinntao/Real-ESRGAN/releases/tag/v0.2.2.4")
        return 1

    frames = sorted(f for f in os.listdir(raw_dir) if f.lower().endswith(".png"))
    if not frames:
        print(f"{raw_dir} has no .png files")
        return 1

    os.makedirs(out_dir, exist_ok=True)
    device = pick_device(args.device)
    print(f"device: {device}")
    if device.type == "cpu":
        print("WARNING running the teacher on CPU is roughly 50x slower than a GPU")

    model = load_teacher(args.teacher, device)

    pending = [
        f for f in frames
        if args.redo or not os.path.isfile(os.path.join(out_dir, f))
    ]
    if args.limit:
        pending = pending[: args.limit]

    done_already = len(frames) - len(pending)
    if done_already:
        print(f"skipping {done_already} already rendered")
    print(f"rendering {len(pending)} frames -> {out_dir}")

    started = time.time()
    sizes: set = set()
    for i, name in enumerate(pending, 1):
        image = Image.open(os.path.join(raw_dir, name))
        sizes.add(image.size)
        with torch.no_grad():
            out = model(to_tensor(image).to(device))
        to_image(out).save(os.path.join(out_dir, name), "PNG")

        if i % 20 == 0 or i == len(pending):
            elapsed = time.time() - started
            rate = i / elapsed
            remaining = (len(pending) - i) / rate if rate > 0 else 0
            print(
                f"  {i}/{len(pending)}  {rate:.1f} img/s  "
                f"~{remaining / 60:.0f} min left"
            )

    # A corpus that is not all one resolution means something upstream drifted -
    # a different console selected mid-session, or a capture taken while the
    # detected window was wrong. Better to hear about it now than to have the
    # dataloader quietly crop around it.
    if len(sizes) > 1:
        print(f"WARNING mixed source resolutions in {raw_dir}: {sorted(sizes)}")

    print(f"done in {(time.time() - started) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
