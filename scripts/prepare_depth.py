#!/usr/bin/env python3
"""
Runs the depth teacher over the corpus to make the training targets.

    python scripts/prepare_depth.py --console GBA

Reads   data/raw/<CONSOLE>/*.png        native-resolution frames
Writes  data/depth/<CONSOLE>/<name>.png  8-bit depth, same size as the input

Safe to interrupt and re-run: finished files are skipped.

WHY THE TARGETS ARE STORED AT NATIVE RESOLUTION

Depth is low-frequency. Estimating it at 960x640 and estimating it at 240x160
change the final shading by 2.17/255 - invisible - so the student is trained to
produce what it will actually be asked for, at a sixteenth of the arithmetic.

The teacher is still RUN at 4x, though: it was trained on photographs and does
noticeably better when the input is at a photograph-like size. Downscaling its
output afterwards costs nothing and keeps the target's quality.

WHY EACH MAP IS NORMALISED ON ITS OWN

Depth Anything predicts RELATIVE depth - the scale and offset are arbitrary per
image, and comparing two maps without aligning them first measures that drift
rather than anything about the scene. Storing each one normalised to 0..255
fixes the convention in one place, so the trainer never has to think about it.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from PIL import Image

MODEL = "depth-anything/Depth-Anything-V2-Large-hf"
MODEL_ALIASES = {
    "small": "depth-anything/Depth-Anything-V2-Small-hf",
    "base": "depth-anything/Depth-Anything-V2-Base-hf",
    "large": "depth-anything/Depth-Anything-V2-Large-hf",
}
# The teacher sees the frame at this multiple of native; the target is saved at
# native. 4x is what the resolution comparison was run against.
TEACHER_SCALE = 4


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--console", default="GBA")
    ap.add_argument("--model", default=MODEL,
                    help="HuggingFace model ID or alias (small/base/large)")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--redo", action="store_true")
    args = ap.parse_args()
    model_id = MODEL_ALIASES.get(args.model.lower(), args.model)

    raw_dir = os.path.join("data", "raw", args.console)
    out_dir = os.path.join("data", "depth", args.console)
    if not os.path.isdir(raw_dir):
        print(f"no frames at {raw_dir}")
        print(f"  adb pull /storage/emulated/0/RetroAIScaler/dataset/{args.console} {raw_dir}")
        return 1

    frames = sorted(f for f in os.listdir(raw_dir) if f.lower().endswith(".png"))
    if not frames:
        print(f"{raw_dir} has no .png files")
        return 1

    import torch
    from transformers import pipeline

    if args.device == "auto":
        device = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu")
    else:
        device = args.device
    print(f"device: {device}")
    if device == "cpu":
        print("WARNING the teacher on CPU is far slower than on a GPU")

    print(f"model: {model_id}")
    estimator = pipeline("depth-estimation", model=model_id, device=device)
    os.makedirs(out_dir, exist_ok=True)

    pending = [f for f in frames
               if args.redo or not os.path.isfile(os.path.join(out_dir, f))]
    # Counted BEFORE --limit, or the message calls frames the limit excluded
    # "already done" and a partial run looks like a complete one.
    already = len(frames) - len(pending)
    if already:
        print(f"skipping {already} already done")
    if args.limit and len(pending) > args.limit:
        print(f"limited to {args.limit} of {len(pending)} remaining")
        pending = pending[: args.limit]
    print(f"estimating {len(pending)} frames -> {out_dir}")

    started = time.time()
    for i, name in enumerate(pending, 1):
        src = Image.open(os.path.join(raw_dir, name)).convert("RGB")
        big = src.resize((src.width * TEACHER_SCALE, src.height * TEACHER_SCALE),
                         Image.NEAREST)
        depth = np.asarray(estimator(big)["depth"], dtype="float32")
        lo, hi = np.percentile(depth, [2.0, 98.0])
        depth = np.clip((depth - lo) / max(1e-5, float(hi - lo)), 0.0, 1.0)
        Image.fromarray((depth * 255 + 0.5).astype("uint8")).resize(
            src.size, Image.BILINEAR
        ).save(os.path.join(out_dir, name), "PNG")

        if i % 20 == 0 or i == len(pending):
            rate = i / (time.time() - started)
            print(f"  {i}/{len(pending)}  {rate:.1f} img/s  "
                  f"~{(len(pending) - i) / max(rate, 1e-5) / 60:.0f} min left")

    print(f"done in {(time.time() - started) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
