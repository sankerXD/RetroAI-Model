"""
Find interface panels - dialogue boxes, status windows, menus - by their BORDER.

Used offline to keep the depth teacher from supervising the network on UI. A
dialogue box is not geometry, and Depth Anything marks one as very near, so
every frame with a box at the bottom teaches "the bottom of the screen is
close". Measured over the 833-frame GBA corpus, the teacher's top-to-bottom
depth ramp is +0.644 on frames with a bottom panel against +0.458 on frames
without one.

This is the same rule the app applies at runtime (app/src/main/cpp/render/
ui_panels.cpp) - kept in step by hand, since the two live in separate repos.

Fill-based detection (v1) confused panels with sky and snow, and missed the
textured ones. Depth-based detection is measured out entirely: RetroDepth is
dominated by a vertical near/far ramp, so a panel's depth says only where on
the screen it sits.

What every one of these panels does have is a closed rectangular border: a
straight run of high contrast along a constant row, a matching one below it,
and vertical runs joining their ends. Pixel art scenes have long straight edges
too (horizons, floors, walls) but they do not close into a rectangle.

The screen edges count as borders, so a full-width bar at the bottom needs only
its one top edge to be found.
"""
import numpy as np

EDGE = 0.16        # luma step that counts as a border pixel
MIN_W = 40         # a panel border must run this far
MIN_H = 6          # and enclose at least this many rows
SIDE_COVER = 0.55  # fraction of the height the side borders must span
X_TOL = 3          # how far the two horizontal runs may disagree at the ends
MAX_GAP = 5        # a border interrupted by this many pixels is still one border


def _close(flags, gap):
    """
    Fill short false gaps flanked by true on both sides.

    A panel border is interrupted wherever its colour happens to match what is
    behind it, which on pixel art happens constantly - a few pixels out of a
    240-wide edge. Without this the run splits, neither half lines up with the
    opposite border, and an obvious full-width dialogue box is missed entirely.
    """
    f = list(flags)
    n = len(f)
    i = 0
    while i < n:
        if f[i]:
            i += 1
            continue
        j = i
        while j < n and not f[j]:
            j += 1
        if 0 < i and j < n and j - i <= gap:
            for k in range(i, j):
                f[k] = True
        i = j
    return f


def _runs(flags, min_len):
    """Maximal true runs of at least min_len, as (start, end_inclusive)."""
    flags = _close(flags, MAX_GAP)
    out = []
    n = len(flags)
    i = 0
    while i < n:
        if not flags[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and flags[j + 1]:
            j += 1
        if j - i + 1 >= min_len:
            out.append((i, j))
        i = j + 1
    return out


def panels(rgb, edge=EDGE, min_w=MIN_W, min_h=MIN_H):
    """rgb float32 HxWx3 in 0..1 -> (mask bool HxW, list of boxes)."""
    lum = rgb @ np.array([0.299, 0.587, 0.114], np.float32)
    h, w = lum.shape

    # Boundary y sits between row y-1 and row y, so index 0 is the screen edge.
    dh = np.zeros((h + 1, w), bool)
    dh[1:h, :] = np.abs(lum[1:, :] - lum[:-1, :]) > edge
    dh[0, :] = True
    dh[h, :] = True

    dv = np.zeros((h, w + 1), bool)
    dv[:, 1:w] = np.abs(lum[:, 1:] - lum[:, :-1]) > edge
    dv[:, 0] = True
    dv[:, w] = True

    horiz = [(y, a, b) for y in range(h + 1) for a, b in _runs(dh[y], min_w)]
    vert = {x: _runs(dv[:, x], MIN_H) for x in range(w + 1)}

    def side_ok(x, y0, y1):
        need = (y1 - y0) * SIDE_COVER
        for xx in range(max(0, x - X_TOL), min(w, x + X_TOL) + 1):
            for a, b in vert.get(xx, ()):
                if min(b, y1) - max(a, y0) >= need:
                    return True
        return False

    boxes = []
    for i, (y0, a0, b0) in enumerate(horiz):
        for y1, a1, b1 in horiz[i + 1:]:
            if y1 - y0 < min_h:
                continue
            x0, x1 = max(a0, a1), min(b0, b1)
            if x1 - x0 < min_w:
                continue
            # The two runs must describe the SAME rectangle, not two unrelated
            # straight edges that happen to overlap - a horizon and a floor.
            if abs(a0 - a1) > X_TOL or abs(b0 - b1) > X_TOL:
                continue
            if not side_ok(x0, y0, y1) or not side_ok(x1 + 1, y0, y1):
                continue
            # The four screen edges are always borders, so the whole frame is
            # trivially a rectangle. A panel is part of the picture, never all
            # of it.
            if (x1 - x0 + 1) * (y1 - y0) > 0.50 * w * h:
                continue
            boxes.append((x0, y0, x1, y1 - 1))

    # Keep the outermost: a bordered panel yields its outer and inner frame.
    keep = []
    for b in sorted(boxes, key=lambda r: -((r[2] - r[0]) * (r[3] - r[1]))):
        if not any(b[0] >= k[0] and b[1] >= k[1] and b[2] <= k[2] and b[3] <= k[3]
                   for k in keep):
            keep.append(b)

    mask = np.zeros((h, w), bool)
    for x0, y0, x1, y1 in keep:
        mask[y0:y1 + 1, x0:x1 + 1] = True
    return mask, keep
