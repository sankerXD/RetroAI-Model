#!/usr/bin/env python3
"""
Exports a variant to ncnn, and checks the result before anyone trusts it.

Worth running on an untrained network: the questions it answers - is the graph
well formed, does the weight stream have the length the loader will expect, is
the arithmetic budget survivable - are all independent of what the weights
happen to contain. Finding out after a training run is a waste of a training
run.

    python scripts/export_ncnn.py --variant base --scale 4
    python scripts/export_ncnn.py --variant base --checkpoint models/base.pt
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from retroai.model import build


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="base", choices=["small", "base", "large"])
    ap.add_argument("--scale", type=int, default=4, choices=[2, 3, 4, 6])
    ap.add_argument("--checkpoint", default=None, help="trained weights; random if omitted")
    ap.add_argument("--out-dir", default="models")
    args = ap.parse_args()

    model = build(args.variant, scale=args.scale)
    if args.checkpoint:
        state = torch.load(args.checkpoint, map_location="cpu")
        model.load_state_dict(state.get("model", state))
        print(f"loaded {args.checkpoint}")
    else:
        print("no checkpoint - exporting random weights to validate the graph")

    model.eval()
    print()
    print(model.cost_report())
    print()

    os.makedirs(args.out_dir, exist_ok=True)
    stem = f"retrosr_{args.scale}x_{args.variant}"
    param_path = os.path.join(args.out_dir, stem + ".param")
    bin_path = os.path.join(args.out_dir, stem + ".bin")

    graph = model.export_ncnn(param_path, bin_path)

    # The loader reads a flat stream and cannot tell short from truncated, so
    # a byte-exact match here is the only thing standing between a layout slip
    # and a model that loads and computes noise.
    expected = graph.expected_bin_size()
    actual = os.path.getsize(bin_path)
    if expected != actual:
        print(f"FAIL .bin is {actual} bytes, layout says {expected}")
        return 1

    convs = sum(1 for l in graph.layers if l.type == "Convolution")
    splits = sum(1 for l in graph.layers if l.type == "Split")
    adds = sum(1 for l in graph.layers if l.type == "Eltwise")
    print(f"wrote {param_path}")
    print(f"wrote {bin_path}  ({actual:,} bytes)")
    print(
        f"  {len(graph.layers)} layers / {len(graph.blobs)} blobs "
        f"({convs} conv, {splits} split, {adds} eltwise)"
    )

    # A forward pass proves the PyTorch side agrees about shapes. Matching ncnn
    # numerically needs ncnn itself and belongs in the on-device check.
    with torch.no_grad():
        dummy = torch.rand(1, 3, 160, 240)
        out = model(dummy)
    expected_shape = (1, 3, 160 * args.scale, 240 * args.scale)
    if tuple(out.shape) != expected_shape:
        print(f"FAIL forward gave {tuple(out.shape)}, expected {expected_shape}")
        return 1
    print(f"  forward 240x160 -> {out.shape[3]}x{out.shape[2]}  OK")

    params = sum(p.numel() for p in model.parameters())
    print(f"  {params:,} parameters")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
