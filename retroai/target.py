"""
How a training target is built. One implementation, shared by the preview and
the real thing - if those two ever drift, what gets approved by eye is not what
gets trained against.

THE SHAPE OF THE ANSWER, AND HOW IT WAS ARRIVED AT

Feeding a 240x160 frame straight to an anime super-resolution model destroys
it. Those models are trained on illustrations that were degraded, so their
prior is "this used to be a smooth drawing, restore it" - and against pixel art
that reads sprite outlines as compression damage to be smoothed and 8-pixel
bitmap glyphs as blur to be reconstructed. Faces dissolve, text turns to
nonsense. On a pre-rendered cutscene the same model does beautifully, which is
what makes the failure easy to miss.

Two corrections, both from looking at output rather than reasoning about it:

1. Upscale 2x with nearest BEFORE the teacher, and take the result back down.
   Structures then sit at twice the size relative to the teacher's receptive
   field, and it stops treating whole sprites as noise. This removed the
   distortion but washed out the pixel character on its own.

2. Blend against the nearest-neighbour upscale under an edge mask. Repainting
   is a win on backgrounds, gradients and lighting - there is no author's
   brushwork there to lose - and a loss on anything the artist drew as a hard
   step. The mask is just that distinction, measured.

So the target is neither the teacher's output nor the original: it is the
teacher where repainting helps, and the artist's own pixels everywhere else.
"""

from __future__ import annotations

import numpy as np
import torch
from PIL import Image, ImageFilter

# Smallest luminance step that reads as a line somebody drew rather than a
# gradient step inside the source palette.
EDGE_THRESHOLD = 24.0
# How far protection spreads past an edge. Protecting a pixel but not its
# neighbour just moves the damage one pixel over.
EDGE_SOFTNESS = 2


def to_tensor(image: Image.Image) -> torch.Tensor:
    arr = np.asarray(image.convert("RGB"), dtype="float32") / 255.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)


def to_image(tensor: torch.Tensor) -> Image.Image:
    arr = tensor.squeeze(0).clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    return Image.fromarray((arr * 255.0 + 0.5).astype("uint8"))


def run_teacher(model, image: Image.Image, device) -> Image.Image:
    with torch.no_grad():
        return to_image(model(to_tensor(image).to(device)))


def edge_mask(src: Image.Image, scale: int, softness: int = EDGE_SOFTNESS) -> np.ndarray:
    """
    1 where the artist's pixels must survive, 0 where the teacher may repaint.

    Measured on the LOW-resolution frame, because that is where the decisions
    live - one native pixel against the next.
    """
    grey = np.asarray(src.convert("L"), dtype="float32")
    gx = np.abs(np.diff(grey, axis=1, prepend=grey[:, :1]))
    gy = np.abs(np.diff(grey, axis=0, prepend=grey[:1, :]))
    m = np.clip(np.maximum(gx, gy) / EDGE_THRESHOLD, 0.0, 1.0)

    img = Image.fromarray((m * 255).astype("uint8"))
    img = img.filter(ImageFilter.MaxFilter(3))                    # dilate
    img = img.resize((src.width * scale, src.height * scale), Image.BILINEAR)
    img = img.filter(ImageFilter.GaussianBlur(softness))          # no seams
    return np.asarray(img, dtype="float32")[..., None] / 255.0


def blend(sharp: Image.Image, painted: Image.Image, mask: np.ndarray) -> Image.Image:
    a = np.asarray(sharp, dtype="float32")
    b = np.asarray(painted, dtype="float32")
    return Image.fromarray((a * mask + b * (1.0 - mask) + 0.5).astype("uint8"))


def repaint(model, src: Image.Image, device, scale: int = 4) -> Image.Image:
    """The teacher's contribution alone, via the 2x pre-upscale route."""
    pre = src.resize((src.width * 2, src.height * 2), Image.NEAREST)
    out = run_teacher(model, pre, device)
    return out.resize((src.width * scale, src.height * scale), Image.LANCZOS)


def make_target(model, src: Image.Image, device, scale: int = 4) -> Image.Image:
    """The finished training target: repainted flats, original edges."""
    sharp = src.resize((src.width * scale, src.height * scale), Image.NEAREST)
    painted = repaint(model, src, device, scale)
    return blend(sharp, painted, edge_mask(src, scale))
