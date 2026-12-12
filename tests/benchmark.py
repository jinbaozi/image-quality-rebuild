"""Run from the project root with python -m tests.benchmark [image.png ...]."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np
from PIL import Image

from scripts import ref_tools


def fixture(width, height):
    """A gradient, color step, thin lines and woven texture, plus seeded RGB noise."""
    y, x = np.ogrid[:height, :width]
    scene = np.empty((height, width, 3), dtype=np.uint8)
    scene[:] = (40 + x * 60 // width + y * 40 // height)[:, :, None]
    scene[:, width // 2:] = (210, 160, 100)
    scene[height // 2:, 10:width // 2:9] = 220
    weave = np.cos(x[:, width // 2:] * 1.3 + y[height // 2:] * 0.7)
    scene[height // 2:, width // 2:] = (128 + 28 * weave)[:, :, None]
    rng = np.random.default_rng(42)
    noisy = rng.standard_normal(scene.shape, dtype=np.float32) * 6 + scene
    return scene, np.rint(noisy).clip(0, 255).astype(np.uint8)


def psnr(reference, other):
    mse = np.mean((reference.astype(np.float32) - other) ** 2, dtype=np.float64)
    return float(10 * np.log10(255 ** 2 / mse)) if mse else float("inf")


def diagnostics(before, after):
    """Use identical coordinates from the input for both measurements."""
    def features(rgb):
        r, g, b = rgb.astype(np.float32).transpose(2, 0, 1)
        y = (r + 2 * g + b) / 4
        mid = y[1:-1, 1:-1]
        left, right = y[1:-1, :-2], y[1:-1, 2:]
        up, down = y[:-2, 1:-1], y[2:, 1:-1]
        return mid, 4 * mid - left - right - up - down, np.hypot(left - right, up - down)

    def blocks(x):
        h, w = (n // 12 * 12 for n in x.shape)
        return x[:h, :w].reshape(h // 12, 12, w // 12, 12).transpose(0, 2, 1, 3)

    if min(before.shape[:2]) < 14:
        return {}
    y, lap, grad = features(before)
    _, new_lap, new_grad = features(after)
    contrast = blocks(y).std(axis=(2, 3))
    flat = contrast <= np.percentile(contrast, 25)
    edges = grad >= max(10, np.percentile(grad, 95))
    noise = blocks(lap)[flat].std()
    return {
        "flat_hf_drop_pct": round(float(100 * (1 - blocks(new_lap)[flat].std() / noise)), 2)
        if noise else None,
        "edge_gradient_pct": round(float(100 * new_grad[edges].sum() / grad[edges].sum()), 2)
        if edges.any() else None,
    }


def measure(source, repeats, clean=None):
    timings = []
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(repeats):
            out = Path(tmp) / f"{i}.png"
            start = perf_counter()
            proc = subprocess.run([sys.executable, ref_tools.__file__, "denoise",
                                   "--input", source, "--output", out],
                                  check=True, capture_output=True, text=True)
            timings.append((perf_counter() - start) * 1000)
        record = json.loads(proc.stdout)
        with Image.open(out) as result:
            after = np.asarray(result)
    before = np.asarray(ref_tools.load_rgb(source, hash_source=False)[0])
    stats = {"size": record["output_size"], "skipped": record["skipped"],
             "median_cli_ms": round(median(timings)), **diagnostics(before, after)}
    if clean is not None:
        stats.update(psnr_in_db=round(psnr(clean, before), 2), psnr_out_db=round(psnr(clean, after), 2))
    return stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="*", type=Path)
    parser.add_argument("--repeat", type=int, default=3)
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    for path in args.images:
        print(json.dumps(measure(path, args.repeat)), flush=True)
    if not args.images:
        with tempfile.TemporaryDirectory() as temp:
            for size in [(1024, 1536), (3840, 2160)]:
                reference, noisy = fixture(*size)
                path = Path(temp) / "noisy.png"
                Image.fromarray(noisy).save(path, compress_level=1)
                print(json.dumps(measure(path, args.repeat, reference)), flush=True)
