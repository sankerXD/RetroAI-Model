#!/usr/bin/env python3
"""Exports a depth variant to ncnn and checks it. Needs no trained weights."""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from retroai.depth import build, build_from_checkpoint


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", default="base", choices=["tiny", "base", "wide"])
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--down", type=int, default=1, choices=[1, 2])
    ap.add_argument("--out-dir", default="models")
    args = ap.parse_args()

    if args.checkpoint:
        # The file decides the architecture, not the flags: exporting a d1
        # checkpoint through a down=2 graph would write a .param describing a
        # network that is not the one whose weights follow it, and the size
        # check below is the only thing that would catch it.
        state = torch.load(args.checkpoint, map_location="cpu")
        model = build_from_checkpoint(state, args.variant, args.down)
        model.load_state_dict(state.get("model", state))
        print(f"checkpoint: variant {state.get('variant', args.variant)}, "
              f"down {state.get('down', args.down)}, "
              f"dilations {model.dilations}")
    else:
        model = build(args.variant, down=args.down)
    model.eval()
    print(model.cost_report())
    print()

    os.makedirs(args.out_dir, exist_ok=True)
    stem = f"retrodepth_{args.variant}"
    param_path = os.path.join(args.out_dir, stem + ".param")
    bin_path = os.path.join(args.out_dir, stem + ".bin")
    graph = model.export_ncnn(param_path, bin_path)

    actual = os.path.getsize(bin_path)
    if actual != graph.expected_bin_size():
        print(f"FAIL .bin is {actual}, layout says {graph.expected_bin_size()}")
        return 1

    with torch.no_grad():
        out = model(torch.rand(1, 3, 160, 240))
    if tuple(out.shape) != (1, 1, 160, 240):
        print(f"FAIL forward gave {tuple(out.shape)}, expected (1, 1, 160, 240)")
        return 1

    print(f"wrote {param_path}")
    print(f"wrote {bin_path}  ({actual:,} bytes)")
    print(f"  {len(graph.layers)} layers / {len(graph.blobs)} blobs")
    print(f"  forward 240x160 RGB -> {out.shape[3]}x{out.shape[2]} depth  OK")
    print(f"  {sum(p.numel() for p in model.parameters()):,} parameters")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
