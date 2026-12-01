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
from datetime import datetime
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from retroai import hd2d
from retroai.depth import build

OUT_DIR = os.path.join("data", "train_depth")


class DepthPairs(Dataset):
    """Frames with their teacher depth, paired by filename."""

    def __init__(self, raw_dir: str, depth_dir: str, names: list[str], augment: bool,
                 vflip: bool = False, vshift: int = 0,
                 color_jitter: bool = False,
                 mask_dir: str | None = None):
        self.raw_dir = raw_dir
        self.depth_dir = depth_dir
        self.mask_dir = mask_dir
        self.names = names
        self.augment = augment
        self.vflip = vflip
        self.vshift = vshift
        self.color_jitter = color_jitter
        self.cache: list[tuple[np.ndarray, np.ndarray, np.ndarray | None]] = []
        for name in names:
            rgb_u8 = np.asarray(Image.open(os.path.join(raw_dir, name)).convert("RGB"), dtype="uint8")
            dep_u8 = np.asarray(Image.open(os.path.join(depth_dir, name)).convert("L"), dtype="uint8")
            mask_u8 = None
            if mask_dir:
                mp = os.path.join(mask_dir, name)
                if os.path.exists(mp):
                    mask_u8 = np.asarray(Image.open(mp).convert("L"), dtype="uint8")
            self.cache.append((rgb_u8, dep_u8, mask_u8))

    def __len__(self) -> int:
        return len(self.names)

    def __getitem__(self, i: int):
        rgb_u8, dep_u8, mask_u8 = self.cache[i]
        rgb = rgb_u8.astype("float32") / 255.0
        depth = dep_u8.astype("float32") / 255.0

        # Interface panels are not geometry and the teacher's depth for them is
        # meaningless, so they are excluded from the loss rather than the frame
        # being thrown away - see scripts/prepare_uimask.py.
        if mask_u8 is not None:
            mask = mask_u8.astype("float32") / 255.0
        else:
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

        # Mild photometric jitter on RGB only so the student learns geometry
        # rather than memorising specific game palettes.
        if self.augment and self.color_jitter:
            contrast = float(np.random.uniform(0.88, 1.12))
            brightness = float(np.random.uniform(-0.12, 0.12))
            gains = np.random.uniform(0.92, 1.08, size=(1, 1, 3)).astype("float32")
            mean_l = rgb.mean(axis=(0, 1), keepdims=True)
            rgb = np.clip((rgb - mean_l) * contrast + mean_l + brightness, 0.0, 1.0)
            rgb = np.clip(rgb * gains, 0.0, 1.0)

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


def ssi_l1_loss(pred: torch.Tensor, target: torch.Tensor,
                mask: torch.Tensor | None = None) -> torch.Tensor:
    """Per-sample scale-and-shift invariant L1 over valid pixels."""
    m = torch.ones_like(pred) if mask is None else mask
    with torch.no_grad():
        w = m.sum(dim=(-2, -1), keepdim=True).clamp(min=1.0)
        mx = (pred * m).sum(dim=(-2, -1), keepdim=True) / w
        my = (target * m).sum(dim=(-2, -1), keepdim=True) / w
        dx = (pred - mx) * m
        dy = (target - my) * m
        var_x = (dx * dx).sum(dim=(-2, -1), keepdim=True)
        cov_xy = (dx * dy).sum(dim=(-2, -1), keepdim=True)
        a = torch.where(var_x > 1e-6, cov_xy / var_x.clamp(min=1e-6), torch.ones_like(var_x))
        a = a.clamp(0.2, 5.0)
        b = my - a * mx
    return _masked_mean(((a * pred + b) - target).abs(), mask)


def _shading_multiplier_torch(depth: torch.Tensor) -> torch.Tensor:
    """Differentiable PyTorch equivalent of hd2d.shade() lighting multiplier."""
    r = hd2d.SHADE_RADIUS
    k = 2 * r + 1
    wide = F.avg_pool2d(F.pad(depth, (r, r, r, r), mode="replicate"), k, stride=1)
    s = hd2d.GRAD_STEP
    wp = F.pad(wide, (s, s, s, s), mode="replicate")
    gx = wp[..., s:-s, 2 * s:] - wp[..., s:-s, :-2 * s]
    gy = wp[..., 2 * s:, s:-s] - wp[..., :-2 * s, s:-s]
    lam = (1.0 + (gx * hd2d.LIGHT_DIR[0] + gy * hd2d.LIGHT_DIR[1]) * hd2d.RELIEF).clamp(0.72, 1.35)
    h = (1.0 - wide) * hd2d.OCCLUSION
    knee = hd2d.HAZE_KNEE
    cap = hd2d.HAZE_CAP
    t = (knee - (h - cap).abs()).clamp(min=0.0) / knee
    far = 1.0 - (h.clamp(max=cap) - t * t * knee * 0.25)
    return lam * far


def shading_loss(pred: torch.Tensor, target: torch.Tensor,
                 mask: torch.Tensor | None = None) -> torch.Tensor:
    """L1 between HD-2D lighting multipliers produced by student and teacher."""
    return _masked_mean((_shading_multiplier_torch(pred) - _shading_multiplier_torch(target)).abs(), mask)


def flat_border_loss(model: torch.nn.Module, device: torch.device, h: int, w: int) -> torch.Tensor:
    """Penalise non-flat depth outputs on geometry-free flat inputs (stops border-padding bias)."""
    flat_color = torch.rand(1, 3, 1, 1, device=device).expand(1, 3, h, w)
    bw_val = 0.0 if torch.rand(1).item() < 0.5 else 1.0
    flat_bw = torch.full((1, 3, h, w), bw_val, device=device)
    flat_grey = torch.rand(1, 1, 1, 1, device=device).expand(1, 3, h, w)
    flat_rgb = torch.cat([flat_color, flat_bw, flat_grey], dim=0)
    fp = model(flat_rgb)
    mean_dev = (fp - fp.mean(dim=(-2, -1), keepdim=True)).abs().mean()
    grad_dev = (fp[..., 1:, :] - fp[..., :-1, :]).abs().mean() + (fp[..., :, 1:] - fp[..., :, :-1]).abs().mean()
    return mean_dev + 2.0 * grad_dev


def gradient_loss(pred: torch.Tensor, target: torch.Tensor,
                  mask: torch.Tensor | None = None, scales: int = 4) -> torch.Tensor:
    """L1 between the two fields' gradients, at several scales."""
    total = pred.new_zeros(())
    a, b, m = pred, target, mask
    used = 0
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
        used += 1
        if a.shape[-1] < 16 or a.shape[-2] < 16:
            break
        a = F.avg_pool2d(a, 2)
        b = F.avg_pool2d(b, 2)
        if m is not None:
            # Only pool down cells that are entirely valid - a half-masked cell
            # still carries the panel's edge, which is the thing being avoided.
            m = (F.avg_pool2d(m, 2) >= 1.0).float()
    return total / max(used, 1)


def split_burst_groups(names: list[str], val_frac: float = 0.10,
                       gap_sec: float = 2.0, seed: int = 0) -> tuple[list[str], list[str]]:
    """Split frames by burst groups so consecutive shots never leak across train/val."""
    def parse_ts(name: str) -> datetime | None:
        try:
            stamp = name.rsplit("_", 1)[1].rsplit(".", 1)[0]
            return datetime.strptime(stamp, "%Y%m%d-%H%M%S-%f")
        except Exception:
            return None

    groups: list[list[str]] = []
    prev_ts: datetime | None = None
    for n in sorted(names):
        ts = parse_ts(n)
        if groups and ts is not None and prev_ts is not None and (ts - prev_ts).total_seconds() <= gap_sec:
            groups[-1].append(n)
        else:
            groups.append([n])
        prev_ts = ts

    rng = np.random.RandomState(seed)
    order = rng.permutation(len(groups))
    target_val = max(16, int(round(len(names) * val_frac)))
    val, train = [], []
    for idx in order:
        g = groups[idx]
        if len(val) < target_val and (len(names) - len(val) - len(g)) >= 20:
            val.extend(g)
        else:
            train.extend(g)
    return sorted(train), sorted(val)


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
    ap.add_argument("--epochs", type=int, default=250)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--grad-weight", type=float, default=2.0)
    ap.add_argument("--ssi-weight", type=float, default=0.5)
    ap.add_argument("--shade-weight", type=float, default=1.0)
    ap.add_argument("--flat-weight", type=float, default=0.5)
    ap.add_argument("--dilations", default=None,
                    help="comma-separated per-block dilations, e.g. 1,2,3,4,2")
    ap.add_argument("--no-color-jitter", action="store_true",
                    help="disable mild photometric jitter during training")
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

    # Burst-grouped split so consecutive shots never leak between train and val.
    train, val = split_burst_groups(names)
    print(f"{len(train)} training frames, {len(val)} held out (burst-grouped)")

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
                                        color_jitter=not args.no_color_jitter,
                                        mask_dir=mask_dir),
                              batch_size=args.batch, shuffle=True, drop_last=True)
    val_loader = DataLoader(DepthPairs(raw_dir, depth_dir, val, augment=False,
                                       mask_dir=mask_dir),
                            batch_size=args.batch)

    dilations = ([int(x) for x in args.dilations.split(",")]
                 if args.dilations else None)
    model = build(args.variant, down=args.down, dilations=dilations).to(device)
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
    ckpt_last_path = os.path.join("models", f"retrodepth_{args.variant}{suffix}_last.pt")
    start_epoch = 0
    best = float("inf")
    resume_path = ckpt_last_path if os.path.isfile(ckpt_last_path) else ckpt_path
    if args.resume and os.path.isfile(resume_path):
        state = torch.load(resume_path, map_location=device)
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["opt"])
        start_epoch = state["epoch"] + 1
        best = state.get("best", best)
        for _ in range(start_epoch):
            sched.step()
        print(f"resumed from {resume_path} epoch {start_epoch} (best val {best:.4f})")

    def compute_loss(pred: torch.Tensor, depth: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        loss = _masked_mean((pred - depth).abs(), mask)
        if args.ssi_weight > 0:
            loss = loss + args.ssi_weight * ssi_l1_loss(pred, depth, mask)
        if args.grad_weight > 0:
            loss = loss + args.grad_weight * gradient_loss(pred, depth, mask)
        if args.shade_weight > 0:
            loss = loss + args.shade_weight * shading_loss(pred, depth, mask)
        return loss

    print(f"\n{'epoch':>6} {'train':>9} {'val':>9} {'lr':>9}   samples in {OUT_DIR}")
    for epoch in range(start_epoch, args.epochs):
        started = time.time()
        model.train()
        running = 0.0
        for rgb, depth, mask in train_loader:
            rgb, depth, mask = rgb.to(device), depth.to(device), mask.to(device)
            pred = model(rgb)
            loss = compute_loss(pred, depth, mask)
            if args.flat_weight > 0:
                loss = loss + args.flat_weight * flat_border_loss(
                    model, device, rgb.shape[-2], rgb.shape[-1]
                )
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            running += loss.item()
        running /= max(1, len(train_loader))

        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for rgb, depth, mask in val_loader:
                rgb, depth, mask = rgb.to(device), depth.to(device), mask.to(device)
                pred = model(rgb)
                val_loss += compute_loss(pred, depth, mask).item()
        val_loss /= max(1, len(val_loader))
        sched.step()

        is_best = val_loss < best
        if is_best:
            best = val_loss
        payload = {
            "model": model.state_dict(),
            "opt": opt.state_dict(),
            "epoch": epoch,
            "best": best,
            "variant": args.variant,
            "down": args.down,
            "dilations": list(model.dilations),
        }
        torch.save(payload, ckpt_last_path)
        if is_best:
            torch.save(payload, ckpt_path)

        mark = " * best" if is_best else ""
        print(f"{epoch:6d} {running:9.4f} {val_loss:9.4f} "
              f"{sched.get_last_lr()[0]:9.2e}   {time.time() - started:.0f}s{mark}")

        if epoch % 10 == 0 or epoch == args.epochs - 1:
            save_samples(model, val_loader, device, epoch)

    print(f"\nbest val {best:.4f}\ncheckpoint {ckpt_path}")
    print(f"export with:\n  python scripts/export_depth.py --variant {args.variant} "
          f"--checkpoint {ckpt_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
