"""Edge-aware cleanup of 8-bit sRGB images. The CLI handles color and file I/O."""

from __future__ import annotations

import numpy as np
from PIL import Image


MAX_SIGMA = 16.0
STRIP_PIXELS = 262_144
RADIUS = 5  # Optional isolated color spot detector


def _planes(rgb):
    # Reversible YCoCg in float32. Avoid 8-bit chroma rounding on a no-op.
    r, g, b = rgb.astype(np.float32).transpose(2, 0, 1)
    y = (r + 2 * g + b) * 0.25
    return y, (r - b) * 0.5, g - y


def _noise(rgb):
    """Estimate grain on a bounded grid of contiguous blocks, without resizing."""
    h, w = rgb.shape[:2]
    block = min(16, h, w) // 2 * 2
    if block < 8:
        return (0.0, 0.0, 0.0)

    def indices(n):
        starts = np.linspace(0, n - block, min(24, n // block), dtype=int)
        return (starts[:, None] + np.arange(block)).ravel()

    sample = rgb[np.ix_(indices(h), indices(w))]

    def spread(x):
        # Repeated patterns concentrate in a few singular values. Use the
        # middle of the spectrum with a scale factor tuned on random noise.
        n = block // 2
        tiles = x.reshape(x.shape[0] // n, n, -1, n).transpose(0, 2, 1, 3)
        sv = np.linalg.svd(tiles, compute_uv=False)
        return np.median(sv, axis=-1) * (1.35 / np.sqrt(n))

    def estimate(plane):
        # Sparse outlines on solid backgrounds do not establish a noise floor.
        delta = np.abs(np.diff(plane.reshape(-1, block), axis=1))
        if np.mean((delta > 0) & (delta < 2 * MAX_SIGMA)) < 0.15:
            return 0.0
        a, b = plane[::2, ::2], plane[::2, 1::2]
        c, d = plane[1::2, ::2], plane[1::2, 1::2]
        fine = (a - b - c + d) * 0.5
        low = (a + b + c + d) * 0.25
        noise = np.maximum(spread(fine), spread(low))
        active = noise[noise > 1e-4]
        return float(np.percentile(active, 25)) if active.size else 0.0

    return tuple(estimate(plane) for plane in _planes(sample))


def _smooth(x):
    """Separable 3x3 binomial kernel."""
    p = np.pad(x, 1, mode="edge")
    rows = p[:, :-2] + 2 * p[:, 1:-1] + p[:, 2:]
    return (rows[:-2] + 2 * rows[1:-1] + rows[2:]) * 0.0625


def _filter(x, sigma, amount):
    # A 5x5 local variance controls how much of the residual is likely noise.
    if not sigma:
        return x
    near = _smooth(x)
    mean = _smooth(near)
    variance = np.maximum(_smooth(_smooth(x * x)) - mean * mean, 0)
    noise = sigma * sigma
    weight = np.minimum(1.0, noise / (variance + 0.01))
    result = x + 0.9 * weight * (mean - x)
    if amount:
        # Enhance only supported transitions. Clamp to the range of the
        # original cross neighborhood so a step cannot acquire a bright rim.
        p = np.pad(x, 1, mode="edge")
        neighbors = (x, p[1:-1, :-2], p[1:-1, 2:], p[:-2, 1:-1], p[2:, 1:-1])
        detail = np.clip(near - mean, -8, 8)
        result += amount * (1 - weight) * detail
        np.clip(result, np.minimum.reduce(neighbors), np.maximum.reduce(neighbors), out=result)
    return result


def _despeckle(y, co, cg, core):
    """Replace only isolated chroma in dark, locally even areas."""
    r = RADIUS
    h, w = y.shape
    if min(h, w) <= 2 * r:
        return 0
    chroma = np.maximum(np.abs(co), 1.5 * np.abs(cg))
    center = chroma[r:-r, r:-r]
    mask = (y[r:-r, r:-r] < 80) & (center > 7)
    # Reject common edges before gathering a complete ring for rare candidates.
    for dy, dx in ((0, r), (0, -r), (r, 0), (-r, 0)):
        mask &= center > 4 + chroma[r + dy:h - r + dy, r + dx:w - r + dx]
    row, col = np.nonzero(mask)
    if not row.size:
        return 0
    border = np.ones((2 * r + 1, 2 * r + 1), bool)
    border[1:-1, 1:-1] = False
    dy, dx = np.nonzero(border)
    ring = row[:, None] + dy, col[:, None] + dx
    row, col = row + r, col + r
    isolated = (chroma[ring].max(1) < chroma[row, col] - 3) & (np.ptp(y[ring], axis=1) < 32)
    row, col = row[isolated], col[isolated]
    for plane in (co, cg):
        plane[row, col] = plane[ring][isolated].mean(axis=1)
    return int(np.count_nonzero((row >= core.start) & (row < core.stop)))


def denoise_rgb(image: Image.Image, strength: float = 1.0, sharpen: float = 0.3,
                dark_speckles: bool = False) -> tuple[Image.Image, dict]:
    """Filter normalized RGB in overlapping strips, returning pixels and diagnostics."""
    if image.mode != "RGB":
        raise ValueError("Denoising requires normalized RGB.")
    if not 0 <= strength <= 2 or not 0 <= sharpen <= 1:
        raise ValueError("strength must be in [0, 2] and sharpen in [0, 1].")
    report = {"strength": strength, "sharpen": sharpen, "numpy_version": np.__version__,
              "dark_speckles": dark_speckles, "despeckled_pixels": 0}
    if strength == 0:
        return image, {**report, "skipped": "disabled", "estimated_sigma_ycocg": None}
    rgb = np.asarray(image)
    levels = _noise(rgb)
    report["estimated_sigma_ycocg"] = [round(s, 3) for s in levels]
    sy, so, sg = (min(s, MAX_SIGMA) * strength for s in levels)
    low_noise = sy < 0.7 and max(so, sg) < 0.4
    if low_noise and not dark_speckles:
        return image, {**report, "skipped": "low_noise"}

    # The spot detector reads filtered neighbors, so the two radii add.
    halo = 2 + (RADIUS if dark_speckles else 0)
    out = np.empty_like(rgb)
    h, w = rgb.shape[:2]
    rows = max(1, STRIP_PIXELS // w)
    for start in range(0, h, rows):
        end = min(start + rows, h)
        top = max(0, start - halo)
        core = slice(start - top, end - top)
        y, co, cg = _planes(rgb[top:end + halo])
        if not low_noise:
            y = _filter(y, sy * 1.15, sharpen)
            co = _filter(co, so * 1.5, 0)
            cg = _filter(cg, sg * 1.5, 0)
        if dark_speckles:
            report["despeckled_pixels"] += _despeckle(y, co, cg, core)
        for i, channel in enumerate((y - cg + co, y + cg, y - cg - co)):
            out[start:end, :, i] = np.rint(np.clip(channel[core], 0, 255))
    skipped = "low_noise" if low_noise and not report["despeckled_pixels"] else None
    return Image.fromarray(out), {**report, "skipped": skipped}
