"""
The HD-2D pass: modernise the light, leave the pixels alone.

Generative repainting was tried against this corpus first and measured out.
An anime super-resolution teacher only changes anything where the artist drew
a hard edge - sprite outlines, bitmap glyphs, texture - and that is exactly
where its changes are damage: faces dissolve, text turns to nonsense. Masking
those areas leaves it painting only the flat regions, where by definition there
was nothing to paint. Measured against a plain nearest upscale it differs by
15.4/255 inside the protected areas and 1.7/255 outside them. Permit it where
it is safe and it does nothing; permit it where it does something and it
destroys the art. There is no setting in between.

HD-2D sidesteps that conflict entirely, because it is what HD-2D actually is:
the sprites stay pixel art, and what gets modernised is the light and the depth
around them. Nothing here replaces one of the artist's pixels - it only lights
them differently, so none of it fights the pixel grid.

Everything is non-generative and maps onto a fragment shader, which also means
none of the costs the network route carried: no inference latency, no temporal
boiling, no model to ship.
"""

from __future__ import annotations

import numpy as np
from PIL import Image, ImageFilter


def preserve_exposure(before: np.ndarray, after: np.ndarray) -> np.ndarray:
    """
    Keeps the overall brightness where it started.

    Shading should REDISTRIBUTE light, not remove it. Without this the terms
    quietly compound - a lambert term centred below 1, occlusion, and the
    vignette each take a bite - and the picture ends up looking like something
    was laid over it in black. That is exactly what happened with a lambert
    base of 0.5: flat regions, where the gradient is zero, were multiplied by a
    half.
    """
    a, b = before.mean(), after.mean()
    if b < 1e-5:
        return after
    return np.clip(after * (a / b), 0, 1)


def ui_overlay_mask(depth_norm: np.ndarray, near: float = 0.82,
                    flatness: float = 0.02, softness: int = 3) -> np.ndarray:
    """
    1 over interface panels, which should be passed through unlit.

    Detected from the depth map alone: a panel reads as very near AND
    internally flat, and no real surface does both - anything genuinely close
    to the camera has some relief across it. Blurred at the edges so the
    boundary between lit and unlit does not become an outline of its own.
    """
    grad = np.abs(np.gradient(depth_norm)[0]) + np.abs(np.gradient(depth_norm)[1])
    flat = np.asarray(
        Image.fromarray(((grad < flatness) * 255).astype("uint8")).filter(
            ImageFilter.GaussianBlur(2)),
        dtype="float32") / 255.0
    m = ((depth_norm > near) * (flat > 0.6)).astype("float32")
    m = np.asarray(
        Image.fromarray((m * 255).astype("uint8")).filter(
            ImageFilter.GaussianBlur(softness)),
        dtype="float32") / 255.0
    return m[..., None]


def bloom(rgb: np.ndarray, threshold: float = 0.72, radius: int = 24,
          strength: float = 0.55) -> np.ndarray:
    """
    Bright areas bleed into their surroundings.

    Screen blend rather than addition, so highlights approach white instead of
    clipping through it - the difference between "lit" and "blown out".
    """
    lum = rgb.mean(2, keepdims=True)
    bright = np.clip((lum - threshold) / max(1e-5, 1.0 - threshold), 0, 1) * rgb
    blurred = np.asarray(
        Image.fromarray((bright * 255).astype("uint8")).filter(
            ImageFilter.GaussianBlur(radius)
        ),
        dtype="float32",
    ) / 255.0
    return 1.0 - (1.0 - rgb) * (1.0 - blurred * strength)


def tilt_shift(rgb: np.ndarray, focus: float = 0.58, band: float = 0.26,
               max_blur: int = 7) -> np.ndarray:
    """
    Sharp through a horizontal band, progressively soft away from it.

    Built from a few fixed blur levels blended by weight rather than a true
    per-pixel variable blur: far cheaper, and at these radii the seams are
    invisible.
    """
    h = rgb.shape[0]
    y = np.linspace(0, 1, h)[:, None, None]
    dist = np.clip((np.abs(y - focus) - band) / max(1e-5, 1.0 - band), 0, 1)

    src = Image.fromarray((rgb * 255).astype("uint8"))
    levels = [np.asarray(src.filter(ImageFilter.GaussianBlur(r)), dtype="float32") / 255.0
              for r in (0, max_blur // 2, max_blur)]

    out = np.zeros_like(rgb)
    # Weight each level by how close the pixel's blur amount is to it.
    for i, level in enumerate(levels):
        centre = i / (len(levels) - 1)
        w = np.clip(1.0 - np.abs(dist - centre) * (len(levels) - 1), 0, 1)
        out += level * w
    total = np.zeros_like(dist)
    for i in range(len(levels)):
        centre = i / (len(levels) - 1)
        total += np.clip(1.0 - np.abs(dist - centre) * (len(levels) - 1), 0, 1)
    return out / np.maximum(total, 1e-5)


def grade(rgb: np.ndarray, saturation: float = 1.18, contrast: float = 1.12,
          split: float = 0.055) -> np.ndarray:
    """Cool the shadows, warm the highlights, firm up the midtones."""
    lum = rgb.mean(2, keepdims=True)
    out = lum + (rgb - lum) * saturation
    out = np.clip((out - 0.5) * contrast + 0.5, 0, 1)
    # Split tone by luminance: the cheapest thing that reads as "graded".
    warm = np.array([1.0, 0.94, 0.82], dtype="float32")
    cool = np.array([0.82, 0.90, 1.0], dtype="float32")
    t = np.clip(lum * 2.0 - 0.5, 0, 1)
    return np.clip(out * (cool + (warm - cool) * t) ** split, 0, 1)


def shading(rgb: np.ndarray, light=(-0.55, -0.8), relief: float = 0.9,
            occlusion: float = 0.85) -> np.ndarray:
    """
    Contact shadow and directional light, derived from the picture itself.

    This is the part the bloom-and-grading pass could not supply. Those sit ON
    TOP of the image; light has to come OUT of its structure - which side of a
    wall faces the sun, what is tucked under an eave, where one thing meets
    another. That is why the first HD-2D attempt still read as a filter.

    No geometry exists here, so luminance stands in for height: in this art
    the lit tops of things are painted brighter than their shaded sides, which
    makes a blurred luminance field a serviceable relief map. It is an
    approximation and it is wrong in a specific way - a dark object on a pale
    floor reads as a dip rather than a bump - so the blur is deliberately wide.
    Broad relief survives that error; per-pixel relief would amplify it into
    embossed noise across every sprite.

    Occlusion is the half that carries most of the look. Real HD-2D darkens
    every crevice and every join, and edge density is a direct measure of where
    those are - detail clusters exactly where surfaces meet.
    """
    lum = rgb.mean(2)
    src = Image.fromarray((lum * 255).astype("uint8"))

    height = np.asarray(src.filter(ImageFilter.GaussianBlur(7)), dtype="float32") / 255.0
    gy, gx = np.gradient(height)
    lx, ly = light
    lambert = np.clip(1.0 + (gx * lx + gy * ly) * relief * 12.0, 0.45, 1.6)

    # Where detail clusters, surfaces meet - and meetings are where light does
    # not reach. Blurred wide so it reads as soft occlusion, not an outline.
    detail = np.abs(np.gradient(lum)[0]) + np.abs(np.gradient(lum)[1])
    ao_src = Image.fromarray((np.clip(detail * 6.0, 0, 1) * 255).astype("uint8"))
    ao = np.asarray(ao_src.filter(ImageFilter.GaussianBlur(9)), dtype="float32") / 255.0
    ao = 1.0 - np.clip(ao, 0, 1) * occlusion * 0.55

    return preserve_exposure(rgb, np.clip(rgb * (lambert * ao)[..., None], 0, 1))


def vignette(rgb: np.ndarray, strength: float = 0.22) -> np.ndarray:
    h, w = rgb.shape[:2]
    yy = (np.linspace(-1, 1, h)[:, None]) ** 2
    xx = (np.linspace(-1, 1, w)[None, :]) ** 2
    r = np.sqrt(yy + xx) / np.sqrt(2)
    return rgb * (1.0 - strength * (r ** 2))[..., None]


def hd2d(src: Image.Image, scale: int = 4, shade: bool = True) -> Image.Image:
    """Nearest upscale first: the artist's pixels are never resampled."""
    base = np.asarray(
        src.resize((src.width * scale, src.height * scale), Image.NEAREST),
        dtype="float32",
    ) / 255.0
    # Shading FIRST, on the untouched pixels: it reads the picture's structure,
    # and blurring or blooming beforehand would smear the very edges it needs.
    out = shading(base) if shade else base
    out = tilt_shift(out)
    out = bloom(out)
    out = grade(out)
    out = vignette(out)
    return Image.fromarray((np.clip(out, 0, 1) * 255 + 0.5).astype("uint8"))


def depth_shading(rgb: np.ndarray, depth: np.ndarray, light=(-0.55, -0.8),
                  relief: float = 1.0, occlusion: float = 0.9) -> np.ndarray:
    """
    The same lighting, but driven by an estimated depth map instead of by
    luminance.

    The luminance version has one specific failure: it cannot tell dark from
    far. A dark object on a pale floor reads as a dip, so it gets lit as a hole.
    Depth has no such confusion - it says what is in front of what, which is the
    question the shading actually needs answered.

    Occlusion comes from depth DISCONTINUITY rather than from detail density.
    A step in depth is a silhouette: one surface ending in front of another,
    and the crease between them is where light stops reaching. That is a real
    geometric statement, where detail density was only ever a correlate of one.
    """
    d = depth.astype("float32")
    d = (d - d.min()) / max(1e-5, d.max() - d.min())

    smooth = np.asarray(
        Image.fromarray((d * 255).astype("uint8")).filter(ImageFilter.GaussianBlur(4)),
        dtype="float32",
    ) / 255.0
    gy, gx = np.gradient(smooth)
    lx, ly = light
    lambert = np.clip(1.0 + (gx * lx + gy * ly) * relief * 20.0, 0.45, 1.6)

    step = np.abs(np.gradient(d)[0]) + np.abs(np.gradient(d)[1])
    ao_src = Image.fromarray((np.clip(step * 14.0, 0, 1) * 255).astype("uint8"))
    ao = np.asarray(ao_src.filter(ImageFilter.GaussianBlur(7)), dtype="float32") / 255.0
    ao = 1.0 - np.clip(ao, 0, 1) * occlusion * 0.6

    # Dialogue boxes and HUD panels are not scene geometry and must not be lit.
    # The depth map identifies them for free: an interface panel sits at the
    # very front and is perfectly flat, a combination nothing in the scene
    # produces. Lighting them is what made the text look embossed.
    ui = ui_overlay_mask(d)
    factor = (lambert * ao)[..., None]
    factor = factor * (1.0 - ui) + ui

    return preserve_exposure(rgb, np.clip(rgb * factor, 0, 1))
