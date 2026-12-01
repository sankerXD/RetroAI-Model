#!/usr/bin/env python3
"""
Why the shading still shivers at the edges while the scroll is steady.

    python scripts/probe_latency.py --checkpoint models/retrodepth_base_d1.pt

THE SYMPTOM

Walking, the shading slides in the direction of travel and settles at an
offset - that part is understood, it is the inference latency, and no blend
rate reaches it. But at that settled offset the EDGES alternate light and dark
across one or two pixels, as though the shading keeps trying to advance one
more pixel, manages it on one frame, and falls back on the next.

A steady scroll producing a two-state alternation means something in the
pipeline is sampling on a different clock from the thing it describes.

WHAT IS SIMULATED

The device runs three clocks that do not divide into each other:

    display     60 Hz, and the game scrolls a whole pixel per display frame
    inference   ~20 ms, so a depth result lands every ~1.2 display frames
    depth       held between results - the picture keeps moving, it does not

Every display frame is stepped here with that schedule, and the shading is
built from whatever depth was last available. Two candidate causes are
separated, because they have different fixes:

  hold      the depth is a zero-order sample of a field that never stops
            moving, so the offset between picture and shading sawtooths
            between results. Beating a ~50 Hz sawtooth against a 60 Hz display
            leaves neighbouring frames on different parts of the ramp.
  quantise  depthHistory_ is uint8 and the blend rounds into it every result,
            so a smooth field's contour lines step a whole level at a time,
            and the lighting multiplies that step by uRelief.

MEASURED: it is entirely the hold. Float history scores identically to uint8
(0.01574 vs 0.01576), so the quantisation costs nothing here - the 9x9 box the
shading reads through has already averaged it away. Turning the blend off
changes it by 7%, so the blend rate is not the mechanism either. Reprojecting
the held depth by the scroll since its own frame takes the residual from
0.01576 to 0.00028, 56x.

Aligning the HISTORY onto the new result's frame before blending was tried and
is slightly worse (0.00049): every alignment fabricates a strip at the leading
edge where there is no history, and repeating it accumulates that. Reproject at
read time only.

MEASURED AS RESIDUAL AFTER THE KNOWN SCROLL

Comparing consecutive frames directly would report the scroll itself, which is
supposed to be there. Each frame's shading is compared with the PREVIOUS
frame's shading shifted by the pixel the scene actually moved. A pipeline that
tracks the picture leaves nothing; whatever is left is the pipeline's own.
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
from PIL import Image

from retroai.depth import build_from_checkpoint
from retroai import hd2d

H, W = 160, 240


def shading_multiplier(depth: np.ndarray) -> np.ndarray:
    """lambert * far, the shipped constants, via the sliding box the shader uses."""
    wide = hd2d._box(depth.astype("float32"), hd2d.SHADE_RADIUS)
    gx = hd2d._shift(wide, 0, hd2d.GRAD_STEP) - hd2d._shift(wide, 0, -hd2d.GRAD_STEP)
    gy = hd2d._shift(wide, hd2d.GRAD_STEP, 0) - hd2d._shift(wide, -hd2d.GRAD_STEP, 0)
    lambert = np.clip(1.0 + (gx * hd2d.LIGHT_DIR[0] + gy * hd2d.LIGHT_DIR[1])
                      * hd2d.RELIEF, 0.72, 1.35)
    far = 1.0 - hd2d.soft_min((1.0 - wide) * hd2d.OCCLUSION,
                              hd2d.HAZE_CAP, hd2d.HAZE_KNEE)
    return lambert * far


def shift_down(a: np.ndarray, k: int) -> np.ndarray:
    if k == 0:
        return a.copy()
    out = np.empty_like(a)
    out[:k] = a[0]
    out[k:] = a[:-k]
    return out


def run(net, rgb, frames, infer_ms, frame_ms, rate, quantise, reproject,
        align=False, measured=False, window=1):
    """
    Steps the display frame by frame and returns the per-frame residual.

    rate      blend rate applied per INFERENCE RESULT, as on the device
    quantise  round the blend into uint8 each result, as on the device
    reproject shift the held depth by the scroll accumulated since its frame -
              what a motion-compensated read would do
    align     bring the history onto the new result's frame BEFORE blending.
              Without this the blend mixes two fields describing scenes several
              pixels apart, which is its own step every time a result lands.
    measured  estimate the velocity the way the device has to - an INTEGER
              displacement between consecutive submissions, divided by the
              interval - instead of being told the true one. This is the
              difference between what was simulated first and what shipped, and
              it is where the compensation went wrong on the handheld.
    window    how many intervals the velocity is averaged over. 1 is a single
              measurement, which is what shipped.
    """
    depth_cache = {}

    def depth_of(n):
        if n not in depth_cache:
            with torch.no_grad():
                t = torch.from_numpy(shift_down(rgb, n)).permute(2, 0, 1)[None]
                depth_cache[n] = net(t)[0, 0].numpy()
        return depth_cache[n]

    hist = None            # blended depth, in the units the device keeps it in
    hist_frame = 0         # which display frame the held depth describes
    hist_time = 0.0        # and when that frame was captured
    history = []           # (integer scroll position, time) at each submission
    held = None
    next_result_at = 0.0
    submitted = 0
    residuals = []
    prev_mul = None

    for n in range(frames):
        now = n * frame_ms
        # A result lands: blend it in and remember which frame it described.
        if now >= next_result_at:
            fresh = depth_of(submitted)
            if hist is None:
                hist = fresh.copy()
            else:
                past = shift_down(hist, submitted - hist_frame) if align else hist
                hist = past * (1.0 - rate) + fresh * rate
            if quantise:
                hist = np.round(hist * 255.0) / 255.0
            held = hist
            hist_frame = submitted
            hist_time = submitted * frame_ms
            # The estimator sees whole texels only, and the scene has moved
            # `submitted` px since frame 0 - so this is exact at submission
            # instants and says nothing about the moments between them.
            history.append((submitted, submitted * frame_ms))
            submitted = n                      # next inference starts on this frame
            next_result_at = now + infer_ms

        if held is None:
            continue
        depth = held
        if reproject:
            if measured:
                # What the device can actually know: whole-texel displacements
                # between submissions, over a window, extrapolated forward.
                # The scene really moves 1 px per display frame, so a single
                # interval of ~1.2 frames measures 1 or 2 and never 1.2.
                if len(history) >= 2:
                    take = history[-(window + 1):]
                    dpix = take[-1][0] - take[0][0]
                    dt = (take[-1][1] - take[0][1]) or 1e-6
                    v = dpix / dt
                else:
                    v = 0.0
                depth = shift_down(depth, int(round(v * (now - hist_time))))
            else:
                # The scroll that happened since the frame this depth describes.
                depth = shift_down(depth, n - hist_frame)
        mul = shading_multiplier(depth)

        if prev_mul is not None:
            # Compare against the previous frame's shading moved by the pixel
            # the scene actually moved. Only the interior, so the fabricated
            # top strip never enters the number.
            v = slice(24, H - 16)
            residuals.append(np.abs(mul[v] - shift_down(prev_mul, 1)[v]).mean())
        prev_mul = mul
    return np.array(residuals)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--console", default="GBA")
    ap.add_argument("--checkpoint", default="models/retrodepth_base_d1.pt")
    ap.add_argument("--scenes", type=int, default=6)
    ap.add_argument("--frames", type=int, default=40)
    ap.add_argument("--infer-ms", type=float, default=20.0)
    ap.add_argument("--frame-ms", type=float, default=1000.0 / 60.0)
    args = ap.parse_args()

    state = torch.load(args.checkpoint, map_location="cpu")
    net = build_from_checkpoint(state)
    net.load_state_dict(state.get("model", state.get("state_dict", state)))
    net.eval()
    print(f"{args.checkpoint}: down {state.get('down', 2)}")
    print(f"display {args.frame_ms:.1f} ms, inference {args.infer_ms:.1f} ms, "
          f"1 px scrolled per display frame\n")

    raw = os.path.join("data", "raw", args.console)
    names = sorted(f for f in os.listdir(raw) if f.lower().endswith(".png"))
    names = names[:: max(1, len(names) // args.scenes)][: args.scenes]

    cases = {
        "device today (uint8 history, 0.55)":  dict(rate=0.55, quantise=True,  reproject=False),
        "  same, float history":               dict(rate=0.55, quantise=False, reproject=False),
        "  same, no blend at all":             dict(rate=1.00, quantise=False, reproject=False),
        "reprojected (uint8, 0.55)":           dict(rate=0.55, quantise=True,  reproject=True),
        "reprojected (float, 0.55)":           dict(rate=0.55, quantise=False, reproject=True),
        "reprojected + ALIGNED blend":         dict(rate=0.55, quantise=True,  reproject=True, align=True),
        "AS SHIPPED: measured v, 1 interval":  dict(rate=0.55, quantise=True,  reproject=True, measured=True, window=1),
        "  measured v, averaged over 4":       dict(rate=0.55, quantise=True,  reproject=True, measured=True, window=4),
        "  measured v, averaged over 8":       dict(rate=0.55, quantise=True,  reproject=True, measured=True, window=8),
    }
    out = {k: [] for k in cases}

    for name in names:
        rgb = np.asarray(Image.open(os.path.join(raw, name)).convert("RGB"),
                         dtype="float32") / 255.0
        if rgb.shape[:2] != (H, W):
            continue
        for label, kw in cases.items():
            r = run(net, rgb, args.frames, args.infer_ms, args.frame_ms, **kw)
            # Steady state only: the first frames are the shading catching up
            # from a standing start, which is the lag, not the shiver.
            out[label].append(r[len(r) // 2:])

    print(f"{'':38} {'mean':>9} {'worst frame':>12}   frame-to-frame")
    for label in cases:
        r = np.concatenate(out[label])
        print(f"{label:38} {r.mean():9.5f} {r.max():12.5f}")

    # The SHAPE, which is what identified this. A held depth leaves a large
    # residual on every frame; a reprojected one leaves exactly zero on the
    # frames where nothing but the shift happened, and a step on the frames
    # where a new inference result was blended in. Averages hide that.
    print("\nper-frame residual x1000, steady state:")
    for label in cases:
        seq = out[label][0][:16]
        print(f"  {label:36} " + " ".join(f"{v * 1000:4.1f}" for v in seq))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
