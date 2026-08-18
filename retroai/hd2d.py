"""
The HD-2D pass: modernise the light, leave the pixels alone.

This is a faithful CPU port of what actually ships, in
RetroAI-Scaler's `render/gl_renderer.cpp`. Same constants, same order, same
arithmetic - so it can be read, plotted and measured without an Android device,
and so a change can be tried here before it is written in GLSL. If the two ever
disagree, the shader is the truth; keep them in step by hand.

WHY LIGHT AND NOT DETAIL

Generative repainting was tried against this corpus first and measured out. An
anime super-resolution teacher only changes anything where the artist drew a
hard edge - sprite outlines, bitmap glyphs, texture - and that is exactly where
its changes are damage. Masking those areas leaves it painting only the flat
regions, where by definition there was nothing to paint. There is no setting in
between.

HD-2D sidesteps that conflict entirely, because it is what HD-2D actually is:
the sprites stay pixel art, and what gets modernised is the light around them.
Nothing here replaces one of the artist's pixels - it only lights them
differently, so none of it fights the pixel grid.

THE ORDER, AND WHY

    depth (RetroDepth)  ->  per-row high-pass  ->  directional light + haze
    picture             ->  tilt-shift         ->  * light  ->  + bloom

Defocus is applied to the picture before the light, because the light is a
slowly varying multiplier and the order barely changes the result, while
sampling the source directly avoids a second pass. Bloom is gathered before the
light and added after it: scattering happens in the lens, so the scene's own
shading should not dim it.

WHAT IS DELIBERATELY NOT HERE

Colour grading and vignette, both of which appeared in the original sketch.
Bloom and defocus simulate a lens and sit on top of any art direction; grading
re-decides a palette these games already have, and it is the only effect on that
list that fights the artist. A vignette only suits a sombre game.

The depth-based interface test is not here either - "very near and locally
flat", which sounds right and does not work. RetroDepth's output is dominated by
a vertical near/far ramp, so a panel's depth reports roughly where on the screen
it sits and nothing about what it is. Panels are found from their borders
instead; see `panels.py`.
"""

from __future__ import annotations

import numpy as np

# ---- constants, mirroring the shipped shader -------------------------------
LIGHT_DIR = (-0.55, -0.80)   # upper left, the direction HD-2D is always lit from
RELIEF = 6.0                 # directional light strength
OCCLUSION = 0.55             # distance haze depth
HAZE_CAP = 0.22              # ceiling on the haze
HAZE_KNEE = 0.20             # width of the smooth approach to that ceiling
# Box radius of the depth read. This is now EXACTLY what the shader does, not
# an approximation of it: applyShading() used to reach the blurred depth
# through textureLod(..., 3.0), an 8x8 average anchored to the texture grid,
# and the comment here called that "~ mip level 3". The two are not the same
# operation - a box mean translates with its input and an anchored mip does
# not - and that difference was the wave running up the picture while the
# player walked. The shader now computes this same sliding box on the worker
# (boxDepthField in common/depth_profile.h), and tools/check_shading_parity.py
# compares the two implementations pixel by pixel.
SHADE_RADIUS = 4
GRAD_STEP = 6                # native pixels between the gradient's taps

DOF_CENTRE = 0.56            # focus band centre, in normalised y
DOF_BAND = 0.20              # half-height of the fully sharp band
DOF_RADIUS = 6.0             # blur radius at full defocus, in native texels

BLOOM_THRESHOLD = 0.72       # luma above which a pixel starts to bleed
BLOOM_RADIUS = 10.0          # how far it bleeds, in native texels

SHADE_STRENGTH = 0.75        # levels judged on the device
DOF_STRENGTH = 0.50
BLOOM_STRENGTH = 0.25

_K = 0.70710678              # cos 45, for the diagonal taps


def _box(a: np.ndarray, radius: int) -> np.ndarray:
    """Edge-clamped separable box mean."""
    if radius < 1:
        return a
    pad = np.pad(a, radius, mode="edge")
    c = np.cumsum(pad, axis=0)
    c = np.vstack([np.zeros((1, c.shape[1]), a.dtype), c])
    out = (c[2 * radius + 1:] - c[:-(2 * radius + 1)]) / (2 * radius + 1)
    c = np.cumsum(out, axis=1)
    c = np.hstack([np.zeros((c.shape[0], 1), a.dtype), c])
    return (c[:, 2 * radius + 1:] - c[:, :-(2 * radius + 1)]) / (2 * radius + 1)


def _shift(a: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Edge-clamped translation, matching the shader's clamped sampling."""
    h, w = a.shape[:2]
    ys = np.clip(np.arange(h) + dy, 0, h - 1)
    xs = np.clip(np.arange(w) + dx, 0, w - 1)
    return a[ys][:, xs]


def soft_min(a: np.ndarray, b: float, k: float) -> np.ndarray:
    """
    Identical to min(a, b) away from the knee, continuous in SLOPE across it.

    min() is not, and that alone is enough to draw a line. With a hard clamp,
    58% of all pixels sat pinned at the cap: the haze was a flat constant across
    the whole upper frame, carrying no depth at all, and then switched on where
    the depth crossed it. Because the network's vertical bias puts that crossing
    at the same height in every game, the result was one horizontal edge across
    the bottom of every picture.
    """
    h = np.maximum(k - np.abs(a - b), 0.0) / k
    return np.minimum(a, b) - h * h * k * 0.25


def row_profile(depth: np.ndarray, radius: int = SHADE_RADIUS) -> np.ndarray:
    """
    Each row's mean depth, smoothed along y. Subtracted before the gradient.

    A HORIZONTAL BAND IS A FEATURE CONSTANT ACROSS X, so removing each row's own
    mean removes the entire class exactly, while anything varying along the row
    survives untouched.

    The network needs this because its output carries a strong, content-
    independent vertical structure - flat for the top two thirds, then climbing,
    with kinks running four times the typical slope. A wide 2D average was tried
    first and is the wrong tool: it removes a smooth global ramp, not the kinks,
    and measured over the corpus it left the row-to-row brightness slope at
    0.0090 against 0.0080 for doing nothing at all. The row profile takes it to
    0.0031.

    Cost: about 13% of the lighting variation, since real full-width horizontal
    relief goes with it. RELIEF is raised to compensate. The "higher is farther"
    cue is not lost - that is the haze's job, and it reads the absolute depth.
    """
    mean = depth.mean(axis=1)
    if radius > 0:
        pad = np.pad(mean, radius, mode="edge")
        c = np.concatenate([[0.0], np.cumsum(pad)])
        mean = (c[2 * radius + 1:] - c[:-(2 * radius + 1)]) / (2 * radius + 1)
    return mean[:, None]


def shade(rgb: np.ndarray, depth: np.ndarray, overlay: np.ndarray | None = None,
          strength: float = SHADE_STRENGTH) -> np.ndarray:
    """
    Directional light plus distance haze, from the estimated depth.

    The gradient reads the high-passed depth so the network's built-in vertical
    ramp cannot become a band; the haze reads the ABSOLUTE depth, because
    distance is exactly what it wants to know.

    Only these two terms survive from the first version. Ambient occlusion from
    depth discontinuity was correct for real geometry and completely wrong here:
    every glyph and every sprite outline IS a discontinuity in a depth map
    estimated from a 2D composite, so it drew a dark rim around each of them. A
    depth map from a flat picture describes what occludes what, not which way
    surfaces face - it can carry broad relief and distance, and asking it for
    cast shadows produces blotches.
    """
    wide = _box(depth, SHADE_RADIUS)
    detail = wide - row_profile(depth)

    gx = _shift(detail, 0, GRAD_STEP) - _shift(detail, 0, -GRAD_STEP)
    gy = _shift(detail, GRAD_STEP, 0) - _shift(detail, -GRAD_STEP, 0)

    # Centred on 1.0, never below. Lighting redistributes brightness rather than
    # removing it - a base under one multiplies every flat region, which is most
    # of the frame, and reads as a black sheet over the picture.
    lambert = np.clip(1.0 + (gx * LIGHT_DIR[0] + gy * LIGHT_DIR[1]) * RELIEF,
                      0.72, 1.35)
    far = 1.0 - soft_min((1.0 - wide) * OCCLUSION, HAZE_CAP, HAZE_KNEE)

    lit = (lambert * far)[..., None]
    if overlay is not None:
        lit = lit * (1.0 - overlay) + overlay
    return rgb * (1.0 + strength * (lit - 1.0))


def dof_amount(height: int) -> np.ndarray:
    """How defocused each row is: sharp through a band, soft away from it."""
    y = (np.arange(height) + 0.5) / height
    d = np.maximum(np.abs(y - DOF_CENTRE) - DOF_BAND, 0.0)
    t = np.clip(d / 0.5 / max(1.0 - DOF_BAND, 1e-3), 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t))[:, None]


def _two_ring(rgb: np.ndarray, radius: float, centre_weight: float,
              inner_weight: float, inner_scale: float,
              transform=None) -> np.ndarray:
    """
    TWO rings, not one.

    A single ring is a circle of samples, not a disc: past two or three texels
    it stops being a blur and becomes eight ghost copies, and widening it barely
    changes the picture at all - measured, four times the radius moved the
    result 1.15% to 1.83%. An inner ring at half the radius, weighted up, fills
    the disc in.
    """
    f = transform or (lambda x: x)
    r = int(round(radius))
    i = max(1, int(round(radius * inner_scale)))
    ri = max(1, int(round(radius * inner_scale * _K)))
    ro = max(1, int(round(radius * _K)))

    acc = f(rgb) * centre_weight
    total = centre_weight
    for dy, dx in ((0, i), (0, -i), (i, 0), (-i, 0),
                   (ri, ri), (ri, -ri), (-ri, ri), (-ri, -ri)):
        acc = acc + f(_shift(rgb, dy, dx)) * inner_weight
        total += inner_weight
    for dy, dx in ((0, r), (0, -r), (r, 0), (-r, 0),
                   (ro, ro), (ro, -ro), (-ro, ro), (-ro, -ro)):
        acc = acc + f(_shift(rgb, dy, dx))
        total += 1.0
    return acc / total


def tilt_shift(rgb: np.ndarray, overlay: np.ndarray | None = None,
               strength: float = DOF_STRENGTH) -> np.ndarray:
    """
    A sharp band across the middle, softening towards the top and the bottom.

    The single most recognisable HD-2D cue and, unlike everything else in this
    pass, it needs no depth at all - in a scene viewed from above the top of the
    frame really is farther away, so a fixed band stands in for a real depth of
    field.

    It destroys pixel sharpness away from the band on purpose. Everywhere else
    in this project that would be a defect; here it is the effect.
    """
    amount = dof_amount(rgb.shape[0])[..., None] * strength
    if overlay is not None:
        amount = amount * (1.0 - overlay)

    # The radius depends only on the row, so each distinct one is computed once
    # over the whole frame instead of once per row. The shader has no such
    # concern - it evaluates per fragment - but here it is the difference
    # between a second and three minutes.
    per_row = dof_amount(rgb.shape[0])[:, 0] * strength * DOF_RADIUS
    out = rgb.copy()
    for r in sorted({int(round(v)) for v in per_row if v >= 0.5}):
        rows = np.flatnonzero(np.round(per_row).astype(int) == r)
        if rows.size == 0:
            continue
        soft = _two_ring(rgb, float(r), 3.0, 1.5, 0.5)
        a = amount[rows]
        out[rows] = rgb[rows] * (1.0 - a) + soft[rows] * a
    return out


def bloom(rgb: np.ndarray, overlay: np.ndarray | None = None,
          strength: float = BLOOM_STRENGTH) -> np.ndarray:
    """
    Highlight bleed, thresholded and accumulated in LINEAR light.

    That is not a detail. Taking the excess over the threshold in sRGB and then
    decoding the sum with pow(2.2) before adding it destroys the term: an
    increment is not a colour, and a mean excess of 0.06 came out as 0.002 -
    about forty-seven times too small, invisible at every strength.

    Gamma 2.0 rather than 2.2 while doing it. For a quantity about to be blurred
    across sixty output pixels the difference does not survive being looked at.
    """
    threshold = BLOOM_THRESHOLD ** 2
    excess = _two_ring(rgb, BLOOM_RADIUS, 0.0, 1.0, 0.45,
                       transform=lambda c: np.maximum(c * c - threshold, 0.0))
    add = excess * strength
    if overlay is not None:
        add = add * (1.0 - overlay)
    return np.sqrt(np.maximum(rgb * rgb + add, 0.0))


def hd2d(rgb: np.ndarray, depth: np.ndarray, overlay: np.ndarray | None = None,
         shade_strength: float = SHADE_STRENGTH,
         dof_strength: float = DOF_STRENGTH,
         bloom_strength: float = BLOOM_STRENGTH) -> np.ndarray:
    """
    The whole pass, in the order the shader runs it.

    rgb     float32 HxWx3 in 0..1, at native resolution
    depth   float32 HxW   in 0..1, RetroDepth's output for the same frame
    overlay float32 HxW   in 0..1, 1 over interface panels (see panels.py)

    Interface panels are exempt from all three effects. A blurred dialogue box
    reads as broken, a glowing one as wrong - it is drawn on the glass, not lit
    through it - and lighting one was the artefact this pass spent longest
    getting rid of.
    """
    mask = None if overlay is None else overlay[..., None].astype("float32")
    out = tilt_shift(rgb, mask, dof_strength)
    glow = bloom(out, mask, bloom_strength) - out if bloom_strength > 0 else 0.0
    out = shade(out, depth, mask, shade_strength)
    return np.clip(out + glow, 0.0, 1.0)
