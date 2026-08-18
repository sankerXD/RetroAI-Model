#!/usr/bin/env python3
"""
Distils the depth teacher into the small network that runs on the handheld.

    python scripts/train_depth.py --console GBA
    python scripts/train_depth.py --console GBA --resume        # after a stop
    python scripts/train_depth.py --console GBA --variant wide

Everything has a working default, and the run survives being interrupted -
this is expected to run on a machine with no way to ask questions, so anything
that would need a decision has one already made.

Watch data/train_depth/sample_*.png rather than the loss. Three panels per
sample - frame, prediction, teacher - and whether the shading will work is
obvious there long before the number means anything.

WHY FULL FRAMES INSTEAD OF RANDOM CROPS

The teacher predicts RELATIVE depth, normalised per image. A crop cannot know
where its own values sit inside the whole frame's range, so training on crops
asks the network to guess a global normalisation from local evidence - an
ill-posed problem that shows up as a model which is right about shape and
wrong about level. Frames are 240x160; a batch of them is nothing.

WHY THE GRADIENT TERM

The shading pass uses the SLOPE of the depth field for its lighting and its
DISCONTINUITIES for occlusion. It never reads an absolute depth. An L1 loss
alone is happy with a smooth, slightly-wrong surface that has the right average
- exactly the failure that would flatten every silhouette the occlusion term
needs. Matching gradients at several scales targets what is actually consumed.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from retroai.depth import build

OUT_DIR = os.path.join("data", "train_depth")


class DepthPairs(Dataset):
    """Frames with their teacher depth, paired by filename."""

    def __init__(self, raw_dir: str, depth_dir: str, names: list[str], augment: bool,
                 vflip: bool = False, vshift: int = 0,
                 mask_dir: str | None = None):
        self.raw_dir = raw_dir
        self.depth_dir = depth_dir
        self.mask_dir = mask_dir
        self.names = names
        self.augment = augment
        self.vflip = vflip
        self.vshift = vshift

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, i: int):
        name = self.names[i]
        rgb = np.asarray(Image.open(os.path.join(self.raw_dir, name)).convert("RGB"),
                         dtype="float32") / 255.0
        depth = np.asarray(Image.open(os.path.join(self.depth_dir, name)).convert("L"),
                           dtype="float32") / 255.0

        # Interface panels are not geometry and the teacher's depth for them is
        # meaningless, so they are excluded from the loss rather than the frame
        # being thrown away - see scripts/prepare_uimask.py.
        mask = None
        if self.mask_dir:
            mp = os.path.join(self.mask_dir, name)
            if os.path.exists(mp):
                mask = np.asarray(Image.open(mp).convert("L"),
                                  dtype="float32") / 255.0

        if mask is None:
            mask = np.ones_like(depth)

        # Depth is flip-equivariant, so mirroring image and target together is
        # always valid.
        if self.augment and np.random.rand() < 0.5:
            rgb = rgb[:, ::-1].copy()
            depth = depth[:, ::-1].copy()
            mask = mask[:, ::-1].copy()

        # Vertical flip was deliberately left out here, on the reasoning that
        # "the relationship between height in frame and distance is exactly what
        # the teacher learned from". That reasoning is what produced the band.
        #
        # Because every training frame agrees that lower is nearer, row index
        # alone predicts depth, and the network takes the shortcut: it learns
        # POSITION rather than reading the picture. The proof is that the
        # trained net reports a top-to-bottom ramp on a flat grey image with no
        # geometry in it at all (+0.15, and +0.30 on pure black). Downstream,
        # that ramp becomes a horizontal band across the bottom of every game,
        # blank loading screens included, and it cannot be removed after the
        # fact because it is not quite constant along the row.
        #
        # Flipping vertically makes position stop predicting depth, so the cue
        # has to come from content - perspective, occlusion, relative size -
        # which is what generalises. The cost is that a real and useful prior
        # gets harder to learn, so this is a flag: train it both ways and look
        # at the triptychs, per TRAINING.md.
        if self.augment and self.vflip and np.random.rand() < 0.5:
            rgb = rgb[::-1].copy()
            depth = depth[::-1].copy()
            mask = mask[::-1].copy()

        # Random vertical translation. The flip above only SYMMETRISES the
        # positional prior - a network can still learn "near at both edges, far
        # in the middle", and the retrained model does exactly that, returning a
        # U on a featureless input. Sliding by a random amount leaves row index
        # with no information at all, which is the actual goal.
        #
        # The strip that slides in carries no valid target, so it is dropped
        # from the loss rather than being padded with a guess.
        if self.augment and self.vshift:
            k = int(np.random.randint(-self.vshift, self.vshift + 1))
            if k != 0:
                rgb = np.roll(rgb, k, axis=0)
                depth = np.roll(depth, k, axis=0)
                mask = np.roll(mask, k, axis=0)
                if k > 0:
                    rgb[:k] = rgb[k]
                    mask[:k] = 0.0
                else:
                    rgb[k:] = rgb[k - 1]
                    mask[k:] = 0.0

        return (torch.from_numpy(rgb).permute(2, 0, 1),
                torch.from_numpy(depth)[None],
                torch.from_numpy(mask)[None])


def _masked_mean(x: torch.Tensor, m: torch.Tensor | None) -> torch.Tensor:
    """Mean of x over the entries m marks valid; plain mean when m is None."""
    if m is None:
        return x.mean()
    total = m.sum()
    if total.item() == 0:
        return x.sum() * 0.0
    return (x * m).sum() / total


def gradient_loss(pred: torch.Tensor, target: torch.Tensor,
                  mask: torch.Tensor | None = None, scales: int = 3) -> torch.Tensor:
    """L1 between the two fields' gradients, at several scales."""
    total = pred.new_zeros(())
    a, b, m = pred, target, mask
    for _ in range(scales):
        # A difference is only supervised when BOTH of its pixels are, so the
        # mask is combined with its own shift rather than sampled once.
        mx = None if m is None else m[..., :, 1:] * m[..., :, :-1]
        my = None if m is None else m[..., 1:, :] * m[..., :-1, :]
        total = total + (
            _masked_mean((a[..., :, 1:] - a[..., :, :-1]
                          - (b[..., :, 1:] - b[..., :, :-1])).abs(), mx)
            + _masked_mean((a[..., 1:, :] - a[..., :-1, :]
                            - (b[..., 1:, :] - b[..., :-1, :])).abs(), my)
        )
        if a.shape[-1] < 16 or a.shape[-2] < 16:
            break
        a = F.avg_pool2d(a, 2)
        b = F.avg_pool2d(b, 2)
        if m is not None:
            # Only pool down cells that are entirely valid - a half-masked cell
            # still carries the panel's edge, which is the thing being avoided.
            m = (F.avg_pool2d(m, 2) >= 1.0).float()
    return total / scales


def save_samples(model, loader, device, epoch: int, count: int = 3) -> None:
    model.eval()
    rows = []
    with torch.no_grad():
        for rgb, depth, _mask in loader:
            pred = model(rgb.to(device)).clamp(0, 1).cpu()
            for i in range(min(count - len(rows), rgb.shape[0])):
                frame = (rgb[i].permute(1, 2, 0).numpy() * 255).astype("uint8")
                p = (pred[i, 0].numpy() * 255).astype("uint8")
                t = (depth[i, 0].numpy() * 255).astype("uint8")
                rows.append(np.concatenate(
                    [frame,
                     np.repeat(p[..., None], 3, 2),
                     np.repeat(t[..., None], 3, 2)], axis=1))
            if len(rows) >= count:
                break
    model.train()
    if not rows:
        return
    sheet = Image.fromarray(np.concatenate(rows, axis=0))
    sheet = sheet.resize((sheet.width * 2, sheet.height * 2), Image.NEAREST)
    os.makedirs(OUT_DIR, exist_ok=True)
    sheet.save(os.path.join(OUT_DIR, f"sample_{epoch:04d}.png"))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--console", default="GBA")
    ap.add_argument("--variant", default="base", choices=["tiny", "base", "wide"])
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--grad-weight", type=float, default=2.0)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--vshift", type=int, default=0, metavar="ROWS",
                    help="randomly slide the frame up/down by up to this many "
                         "rows. Stronger than --vflip: flipping only makes row "
                         "index symmetric, sliding makes it uninformative. "
                         "24 is a reasonable start on a 160-row frame.")
    ap.add_argument("--vflip", action="store_true",
                    help="also flip vertically (stops the net learning depth "
                         "from row index - see DepthPairs.__getitem__)")
    ap.add_argument("--down", type=int, default=1, choices=[1, 2],
                    help="how far below native the body runs. 2 is the shipped "
                         "model and is NOT shift-equivariant: the strided head "
                         "and the PixelShuffle tail together make the depth a "
                         "function of which lattice the content landed on, "
                         "which is the shimmer seen while walking (measured by "
                         "scripts/probe_shift.py). 1 removes both at 4x the "
                         "body arithmetic, and is the default. 2 is kept only "
                         "so the comparison can be re-run - do not ship it.")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--allow-cpu", action="store_true",
                    help="train on CPU anyway (roughly 30x slower)")
    args = ap.parse_args()

    raw_dir = os.path.join("data", "raw", args.console)
    depth_dir = os.path.join("data", "depth", args.console)
    for d in (raw_dir, depth_dir):
        if not os.path.isdir(d):
            print(f"missing {d}")
            print("run scripts/prepare_depth.py first")
            return 1

    names = sorted(set(os.listdir(raw_dir)) & set(os.listdir(depth_dir)))
    names = [n for n in names if n.lower().endswith(".png")]
    if len(names) < 20:
        print(f"only {len(names)} paired frames - not enough to train on")
        return 1

    # A fixed split, so "did it get better" compares like with like across runs.
    rng = np.random.RandomState(0)
    order = rng.permutation(len(names))
    cut = max(8, int(len(names) * 0.05))
    val = [names[i] for i in order[:cut]]
    train = [names[i] for i in order[cut:]]
    print(f"{len(train)} training frames, {len(val)} held out")

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu"))
    else:
        device = torch.device(args.device)
    print(f"device: {device}")

    # Refuses rather than warns. On a machine with a GPU, landing on CPU means
    # torch was installed without CUDA support - and the failure is silent: it
    # trains, it just takes all night to do an hour's work. Better to stop now
    # than to find out in the morning.
    if device.type == "cpu" and not args.allow_cpu:
        print("\nREFUSING TO TRAIN ON CPU - it is roughly 30x slower.")
        if torch.cuda.is_available():
            print("CUDA is available; pass --device cuda")
        else:
            print("torch was built without CUDA. Reinstall it with:")
            print("  pip uninstall -y torch")
            print("  pip install torch --index-url https://download.pytorch.org/whl/cu124")
            print("then check with:")
            print('  python -c "import torch; print(torch.cuda.is_available())"')
        print("\nIf this machine genuinely has no GPU, pass --allow-cpu.")
        return 1

    mask_dir = os.path.join("data", "uimask", args.console)
    if os.path.isdir(mask_dir):
        print(f"masking interface panels out of the loss, from {mask_dir}")
    else:
        print(f"no {mask_dir} - every pixel supervised. Run "
              f"scripts/prepare_uimask.py to exclude dialogue boxes.")
        mask_dir = None

    train_loader = DataLoader(DepthPairs(raw_dir, depth_dir, train, augment=True,
                                        vflip=args.vflip, vshift=args.vshift,
                                        mask_dir=mask_dir),
                              batch_size=args.batch, shuffle=True, drop_last=True)
    val_loader = DataLoader(DepthPairs(raw_dir, depth_dir, val, augment=False,
                                       mask_dir=mask_dir),
                            batch_size=args.batch)

    model = build(args.variant, down=args.down).to(device)
    print(model.cost_report())
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    os.makedirs("models", exist_ok=True)
    # A short run is a smoke test, not a model. Writing it to the real
    # checkpoint path overwrites weights that took a proper run to produce and
    # that models/ being gitignored makes unrecoverable.
    suffix = "_smoke" if args.epochs < 20 else ""
    # down goes in the NAME as well as inside the file. The weights are shaped
    # differently at each setting, so a run at one must never land on the other
    # one's checkpoint - and keeping both on disk is what lets probe_shift.py
    # compare them.
    suffix += "" if args.down == 2 else f"_d{args.down}"
    ckpt_path = os.path.join("models", f"retrodepth_{args.variant}{suffix}.pt")
    start_epoch = 0
    best = float("inf")
    if args.resume and os.path.isfile(ckpt_path):
        state = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        start_epoch = state["epoch"] + 1
        best = state.get("best", best)
        for _ in range(start_epoch):
            sched.step()
        print(f"resumed from epoch {start_epoch} (best val {best:.4f})")

    print(f"\n{'epoch':>6} {'train':>9} {'val':>9} {'lr':>9}   samples in {OUT_DIR}")
    for epoch in range(start_epoch, args.epochs):
        started = time.time()
        model.train()
        running = 0.0
        for rgb, depth, mask in train_loader:
            rgb, depth, mask = rgb.to(device), depth.to(device), mask.to(device)
            pred = model(rgb)
            loss = (_masked_mean((pred - depth).abs(), mask)
                    + args.grad_weight * gradient_loss(pred, depth, mask))
            opt.zero_grad()
            loss.backward()
            opt.step()
            running += loss.item()
        running /= max(1, len(train_loader))

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for rgb, depth, mask in val_loader:
                rgb, depth, mask = rgb.to(device), depth.to(device), mask.to(device)
                pred = model(rgb)
                val_loss += (_masked_mean((pred - depth).abs(), mask)
                             + args.grad_weight * gradient_loss(pred, depth, mask)).item()
        val_loss /= max(1, len(val_loader))
        sched.step()

        print(f"{epoch:6d} {running:9.4f} {val_loss:9.4f} "
              f"{sched.get_last_lr()[0]:9.2e}   {time.time() - started:.0f}s")

        # Saved every epoch, not only on improvement: an interrupted run should
        # never lose more than one epoch of work.
        if val_loss < best:
            best = val_loss
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "epoch": epoch, "best": best, "variant": args.variant,
                    "down": args.down}, ckpt_path)
        if epoch % 10 == 0 or epoch == args.epochs - 1:
            save_samples(model, val_loader, device, epoch)

    print(f"\nbest val {best:.4f}\ncheckpoint {ckpt_path}")
    print(f"export with:\n  python scripts/export_depth.py --variant {args.variant} "
          f"--checkpoint {ckpt_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
