#!/usr/bin/env python3
"""
Sifts the captured frames before they become training data.

    python scripts/clean_corpus.py --console GBA            # report only
    python scripts/clean_corpus.py --console GBA --contact  # + a contact sheet
    python scripts/clean_corpus.py --console GBA --apply    # move the rejects

Reports by default and moves nothing. The thresholds below are guesses until
they have been looked at against a real corpus, and a filter that silently eats
good frames is worse than no filter - the damage only shows up much later as a
model that never learned some kind of scene.

Rejects are MOVED to data/raw/<CONSOLE>_rejected/, never deleted, so a
too-aggressive rule can be undone and the leftovers can be eyeballed.

WHAT GETS THROWN OUT, AND WHY

  flat        Fades and loading screens. Nothing to reconstruct, and they drag
              the corpus towards black.
  few_colours Almost-solid frames the flatness test misses because one bright
              element survives the fade.
  bordered    A uniform ring around the edge. Either the game is letterboxing
              or the capture rect took in pixels outside the emulator's
              viewport - the second case means every pixel is suspect, so
              these are worth looking at rather than trusting.
  duplicate   The on-device filter only compares against the LAST frame it
              kept, so revisiting a screen an hour later slips straight past
              it. This compares everything to everything.
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from PIL import Image

# Grey range below this and there is nothing in the frame worth learning.
FLAT_RANGE = 12
# Distinct RGB triples.
MIN_COLOURS = 8
# Ring thickness, in pixels, that has to be uniform before a frame is flagged.
BORDER_RING = 2
# Hamming distance between 64-bit dHashes; 0 is identical, <=3 is "same screen".
DUPLICATE_DISTANCE = 3


def dhash(grey: np.ndarray) -> int:
    """64-bit difference hash - cheap, and stable against a pixel of jitter."""
    small = np.asarray(
        Image.fromarray(grey.astype("uint8")).resize((9, 8), Image.BILINEAR),
        dtype=int,
    )
    bits = small[:, 1:] > small[:, :-1]
    out = 0
    for bit in bits.ravel():
        out = (out << 1) | int(bit)
    return out


def classify(path: str) -> tuple[str | None, np.ndarray, int]:
    image = Image.open(path).convert("RGB")
    rgb = np.asarray(image, dtype=int)
    grey = rgb.mean(2)

    if grey.max() - grey.min() < FLAT_RANGE:
        return "flat", grey, 0

    colours = len(np.unique(rgb.reshape(-1, 3), axis=0))
    if colours < MIN_COLOURS:
        return "few_colours", grey, 0

    ring = np.concatenate([
        rgb[:BORDER_RING].reshape(-1, 3),
        rgb[-BORDER_RING:].reshape(-1, 3),
        rgb[:, :BORDER_RING].reshape(-1, 3),
        rgb[:, -BORDER_RING:].reshape(-1, 3),
    ])
    if len(np.unique(ring, axis=0)) == 1:
        return "bordered", grey, dhash(grey)

    return None, grey, dhash(grey)


def contact_sheet(paths: list[str], out_path: str, columns: int = 10) -> None:
    """A single image of everything rejected, so it can be checked at a glance."""
    if not paths:
        return
    thumbs = [Image.open(p).convert("RGB").resize((120, 80), Image.NEAREST) for p in paths[:200]]
    rows = (len(thumbs) + columns - 1) // columns
    sheet = Image.new("RGB", (columns * 122, rows * 82), (24, 24, 28))
    for i, thumb in enumerate(thumbs):
        sheet.paste(thumb, ((i % columns) * 122 + 1, (i // columns) * 82 + 1))
    sheet.save(out_path)
    print(f"contact sheet: {out_path} ({len(thumbs)} shown)")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--console", default="GBA")
    ap.add_argument("--apply", action="store_true", help="move rejects out of the corpus")
    ap.add_argument("--contact", action="store_true", help="write a contact sheet of rejects")
    args = ap.parse_args()

    raw_dir = os.path.join("data", "raw", args.console)
    if not os.path.isdir(raw_dir):
        print(f"no frames at {raw_dir}")
        return 1

    files = sorted(f for f in os.listdir(raw_dir) if f.lower().endswith(".png"))
    if not files:
        print(f"{raw_dir} has no .png files")
        return 1

    print(f"examining {len(files)} frames in {raw_dir}\n")

    verdicts: dict[str, str] = {}
    hashes: list[tuple[int, str]] = []
    sizes: Counter = Counter()

    for name in files:
        path = os.path.join(raw_dir, name)
        reason, grey, h = classify(path)
        sizes[Image.open(path).size] += 1
        if reason:
            verdicts[name] = reason
            continue
        # Compared against everything kept so far, not just the previous frame.
        clash = next((kept for kh, kept in hashes if bin(kh ^ h).count("1") <= DUPLICATE_DISTANCE), None)
        if clash:
            verdicts[name] = "duplicate"
        else:
            hashes.append((h, name))

    counts = Counter(verdicts.values())
    kept = len(files) - len(verdicts)
    for reason in ("flat", "few_colours", "bordered", "duplicate"):
        if counts[reason]:
            print(f"  {reason:<12} {counts[reason]:5d}")
    print(f"  {'KEPT':<12} {kept:5d}   ({100.0 * kept / len(files):.0f}%)")

    if len(sizes) > 1:
        print(f"\nWARNING mixed resolutions: {dict(sizes)}")

    if args.contact:
        contact_sheet(
            [os.path.join(raw_dir, n) for n in verdicts],
            os.path.join("data", f"rejected_{args.console}.png"),
        )

    if not args.apply:
        print("\nreport only - nothing moved. Check the rejects, then re-run with --apply")
        for reason in ("bordered", "duplicate", "flat", "few_colours"):
            examples = [n for n, r in verdicts.items() if r == reason][:3]
            if examples:
                print(f"  {reason}: {', '.join(examples)}")
        return 0

    reject_dir = os.path.join("data", "raw", f"{args.console}_rejected")
    os.makedirs(reject_dir, exist_ok=True)
    for name in verdicts:
        shutil.move(os.path.join(raw_dir, name), os.path.join(reject_dir, name))
    print(f"\nmoved {len(verdicts)} frames to {reject_dir}")
    print(f"{kept} frames remain in {raw_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
