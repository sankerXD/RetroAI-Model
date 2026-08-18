#!/usr/bin/env python3
"""
How much temporal averaging does the depth still need, and what does it cost?

    python scripts/probe_smoothing.py --checkpoint models/retrodepth_base_d1.pt
    python scripts/probe_smoothing.py --checkpoint models/retrodepth_base.pt

WHY THIS IS WORTH RE-ASKING

The shipped constants (kDepthSmoothing 0.35, relaxed to 0.55 where the picture
moves) were chosen against a trade that was recorded as one-dimensional and
unavoidable: average less and the estimator's frame-to-frame wobble shows, and
average more and the light trails behind a moving sprite.

That wobble has since been identified. It was not the estimator disagreeing
with itself - it was shift-variance, a stride-2 head and a PixelShuffle tail
making the depth a deterministic function of which lattice the content landed
on (see scripts/probe_shift.py). At down=1 it is gone by construction.

So the premise is void, and the constants are now answering a question nobody
asked any more. Worse, they cost more than they used to: inference went from
7 ms to 20 ms, and a fixed per-inference blend rate means the LAG IN WALL CLOCK
grew with it. That lag is what is now visible - the shading slides a little way
in the direction of travel and eases back when the player stops.

WHAT IS MEASURED

Real burst sequences from the corpus, found automatically. Between consecutive
frames:

  noise   mean |depth change| where the PICTURE did not change. The input was
          identical, so this is the estimator disagreeing with itself, and it
          is the only thing temporal averaging legitimately removes.
  signal  the same where the picture DID change - the control.

Then the blend is simulated over each sequence at a range of rates, reporting
what survives of the noise and how far the output trails the truth. Pick the
rate from these two columns rather than from the ones that were tuned against
a defect that no longer exists.
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from PIL import Image

from retroai.depth import build_from_checkpoint

H, W = 160, 240
# At 8 bit a pixel counts as unchanged only if it is genuinely unchanged: the
# captures are the emulator's own pixels through an integer-scaled window, so
# identical really is identical and there is no tolerance to spend.
STATIC_TOLERANCE = 2.0


def bursts(raw: str, gap: float = 0.25, least: int = 4):
    """Runs of frames captured close enough together to be one motion."""
    def when(name):
        stamp = name.rsplit("_", 1)[1].rsplit(".", 1)[0]
        return datetime.strptime(stamp, "%Y%m%d-%H%M%S-%f")

    names = sorted(n for n in os.listdir(raw) if n.lower().endswith(".png"))
    out, run = [], [names[0]]
    for a, b in zip(names, names[1:]):
        if (when(b) - when(a)).total_seconds() <= gap:
            run.append(b)
        else:
            if len(run) >= least:
                out.append(run)
            run = [b]
    if len(run) >= least:
        out.append(run)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--console", default="GBA")
    ap.add_argument("--checkpoint", default="models/retrodepth_base_d1.pt")
    ap.add_argument("--sequences", type=int, default=12)
    args = ap.parse_args()

    state = torch.load(args.checkpoint, map_location="cpu")
    net = build_from_checkpoint(state)
    net.load_state_dict(state.get("model", state.get("state_dict", state)))
    net.eval()
    print(f"{args.checkpoint}: variant {state.get('variant', 'base')}, "
          f"down {state.get('down', 2)}")

    raw = os.path.join("data", "raw", args.console)
    runs = bursts(raw)[: args.sequences]
    print(f"{len(runs)} burst sequences, "
          f"{sum(len(r) for r in runs)} frames\n")

    rates = [0.35, 0.55, 0.70, 0.85, 1.00]
    noise, signal = [], []
    kept = {a: [] for a in rates}
    lag = {a: [] for a in rates}

    for run in runs:
        depths, frames = [], []
        for name in run:
            rgb = np.asarray(Image.open(os.path.join(raw, name)).convert("RGB"),
                             dtype="float32") / 255.0
            if rgb.shape[:2] != (H, W):
                continue
            frames.append(rgb)
            with torch.no_grad():
                t = torch.from_numpy(rgb).permute(2, 0, 1)[None]
                depths.append(net(t)[0, 0].numpy())
        if len(depths) < 3:
            continue

        for i in range(1, len(depths)):
            still = np.abs(frames[i] - frames[i - 1]).mean(2) * 255.0 < STATIC_TOLERANCE
            change = np.abs(depths[i] - depths[i - 1])
            # NOISE IS ONLY MEASURABLE WHILE THE CAMERA HOLDS STILL, and this
            # is the correction to how it was measured before. "This pixel did
            # not change" is not "this pixel's INPUT did not change": the
            # network reads a neighbourhood more than a dozen pixels across, so
            # in a scrolling scene a pixel in the middle of a flat field can be
            # bit-identical while everything it is being judged against slid
            # past. An equivariant network is then RIGHT to answer differently,
            # and counting that as instability inflates the noise and argues
            # for averaging that is not needed.
            if still.mean() > 0.80:
                if still.sum() > 100:
                    noise.append(change[still].mean())
                if (~still).sum() > 100:
                    signal.append(change[~still].mean())

        # Run the blend the device runs, at each rate, over the whole sequence.
        for a in rates:
            hist = depths[0].copy()
            resid, trail = [], []
            for i in range(1, len(depths)):
                hist = hist * (1.0 - a) + depths[i] * a
                still = np.abs(frames[i] - frames[i - 1]).mean(2) * 255.0 < STATIC_TOLERANCE
                # What the eye sees as shimmer is the blended field still
                # moving where the picture does not, so the residual is
                # measured against the blend's own previous state.
                if i > 1 and still.mean() > 0.80 and still.sum() > 100:
                    resid.append(np.abs(hist - prev)[still].mean())
                # Lag is the blend disagreeing with the truth it is chasing.
                trail.append(np.abs(hist - depths[i]).mean())
                prev = hist.copy()
            if resid:
                kept[a].append(np.mean(resid))
            if trail:
                lag[a].append(np.mean(trail))

    print(f"estimator noise  (picture unchanged)  {np.mean(noise):.5f}")
    print(f"signal           (picture changed)    {np.mean(signal):.5f}")
    print(f"ratio                                 "
          f"{np.mean(noise) / max(np.mean(signal), 1e-9):.3f}\n")

    print("blend rate   shimmer left   lag behind truth")
    for a in rates:
        tag = ""
        if a == 0.35:
            tag = "  <- shipped, still pixels"
        elif a == 0.55:
            tag = "  <- shipped, moving pixels"
        elif a == 1.00:
            tag = "  <- no averaging at all"
        print(f"   {a:.2f}      {np.mean(kept[a]):.5f}        "
              f"{np.mean(lag[a]):.5f}{tag}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
