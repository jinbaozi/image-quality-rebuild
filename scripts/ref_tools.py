#!/usr/bin/env python3
"""Deterministic reference tools. No network, API calls, or AI generation.

Subcommands: inspect, blur, binarize, plan, check, export, upscale.
Outputs are never overwritten. See README.md for examples.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
import math
from pathlib import Path
import sys
from typing import Any

from PIL import Image, ImageChops, ImageCms, ImageColor, ImageFilter, ImageOps
from PIL import __version__ as PILLOW_VERSION

VERSION = "1.1.0"
SRGB = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))
SRGB_BYTES = SRGB.tobytes()


def timestamp() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sidecar(path: Path) -> Path:
    return path.with_suffix(path.suffix + ".json")


def ensure_new(paths: list[Path]) -> None:
    resolved = [p.resolve() for p in paths]
    if len(set(resolved)) != len(resolved):
        raise ValueError("Output paths must be distinct.")
    for path in paths:
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite: {path}")


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


def save_png(path: Path, image: Image.Image) -> None:
    if path.suffix.lower() != ".png":
        raise ValueError("Lossless output must have a .png extension.")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        image.save(stream, format="PNG", icc_profile=SRGB_BYTES)


def inspect_image(path: Path) -> dict[str, Any]:
    with Image.open(path) as image:
        image.load()
        oriented = ImageOps.exif_transpose(image)
        return {
            "file": path.name, "sha256": sha256(path),
            "encoded_size": list(image.size), "oriented_size": list(oriented.size),
            "mode": image.mode, "format": image.format,
            "frames": getattr(image, "n_frames", 1),
            "has_icc": bool(image.info.get("icc_profile")),
            "exif_orientation": image.getexif().get(274, 1),
            "has_alpha_channel": "A" in image.getbands() or "transparency" in image.info,
            "bytes": path.stat().st_size,
        }


def load_rgb(path: Path, matte: str | None = None) -> tuple[Image.Image, dict[str, Any]]:
    """Normalize orientation and color; never overwrite the source."""
    with Image.open(path) as raw:
        if getattr(raw, "n_frames", 1) != 1:
            raise ValueError("Animated/multiframe input is not supported.")
        if raw.mode not in {"1", "L", "LA", "P", "RGB", "RGBA", "CMYK", "LAB"}:
            raise ValueError(f"Unsupported mode {raw.mode}; convert HDR/high-bit-depth explicitly.")
        raw.load()
        encoded_size = raw.size
        orientation = raw.getexif().get(274, 1)
        icc = raw.info.get("icc_profile")
        im = ImageOps.exif_transpose(raw).copy()

    alpha = None
    if "A" in im.getbands() or "transparency" in im.info:
        rgba = im.convert("RGBA")
        alpha = rgba.getchannel("A")
        im = rgba.convert("RGB")
        if alpha.getextrema()[0] < 255 and matte is None:
            raise ValueError("Transparent input requires an explicit --matte, e.g. '#ffffff'.")
    elif im.mode in {"1", "P"}:
        im = im.convert("RGB")

    if icc:
        try:
            profile = ImageCms.ImageCmsProfile(io.BytesIO(icc))
            im = ImageCms.profileToProfile(im, profile, SRGB, outputMode="RGB")
            color_action = "icc_to_srgb"
        except Exception as exc:
            raise ValueError(f"ICC conversion failed; no silent profile discard: {exc}") from exc
    else:
        if im.mode in {"CMYK", "LAB"}:
            raise ValueError(f"{im.mode} without ICC is ambiguous; supply a color-managed RGB source.")
        im = im.convert("RGB")
        color_action = "assumed_srgb_no_icc"

    if alpha is not None and alpha.getextrema()[0] < 255:
        background = Image.new("RGB", im.size, ImageColor.getrgb(matte))
        im = Image.composite(im, background, alpha)

    # Strip EXIF and other private metadata; embed only a fresh sRGB profile on export.
    im.info.clear()
    return im, {
        "file": path.name, "source_sha256": sha256(path),
        "encoded_size": list(encoded_size), "normalized_size": list(im.size),
        "orientation_before": orientation, "color_action": color_action,
        "matte": matte, "pillow_version": PILLOW_VERSION,
    }


def aspect_error(actual: tuple[int, int], reference: tuple[int, int]) -> float:
    if min(*actual, *reference) <= 0:
        raise ValueError("Dimensions must be positive.")
    return abs((actual[0] / actual[1]) / (reference[0] / reference[1]) - 1.0)


def effective_sigma(size: tuple[int, int], sigma: float,
                    mode: str, reference_long_edge: int) -> float:
    if not math.isfinite(sigma) or sigma <= 0:
        raise ValueError("sigma must be finite and > 0.")
    if mode not in {"absolute", "relative"}:
        raise ValueError("radius mode must be absolute or relative.")
    if reference_long_edge <= 0:
        raise ValueError("reference-long-edge must be positive.")
    return sigma if mode == "absolute" else sigma * max(size) / reference_long_edge


def blur_image(source: Path, output: Path, sigma: float = 9.0,
               mode: str = "absolute", reference_long_edge: int = 1536,
               source_copy: Path | None = None, matte: str | None = None) -> dict[str, Any]:
    outputs = [output, sidecar(output)] + ([source_copy] if source_copy else [])
    ensure_new(outputs)
    if any(p.suffix.lower() != ".png" for p in [output] + ([source_copy] if source_copy else [])):
        raise ValueError("Blur and normalized source must be PNG.")
    im, meta = load_rgb(source, matte)
    sigma_used = effective_sigma(im.size, sigma, mode, reference_long_edge)
    result = im.filter(ImageFilter.GaussianBlur(radius=sigma_used))
    record = {
        "operation": "gaussian_blur", "tool_version": VERSION, "created_at": timestamp(),
        "source": meta, "sigma_base_px": sigma, "radius_mode": mode,
        "reference_long_edge_px": reference_long_edge, "sigma_effective_px": sigma_used,
        "output_size": list(result.size), "color_edits": False, "resize_performed": False,
        "implementation": "Pillow.ImageFilter.GaussianBlur",
    }
    if source_copy:
        save_png(source_copy, im)
    save_png(output, result)
    record["output_sha256"] = sha256(output)
    write_json(sidecar(output), record)
    return record


def binarize(source: Path, reference: Path, output: Path,
             threshold: int = 200, tolerance: float = 0.005,
             matte: str | None = None) -> dict[str, Any]:
    ensure_new([output, sidecar(output)])
    if not math.isfinite(tolerance) or not 0 <= tolerance <= 0.05:
        raise ValueError("Aspect tolerance must be between 0 and 0.05.")
    if not 1 <= threshold <= 254:
        raise ValueError("threshold must be between 1 and 254.")
    im, meta = load_rgb(source, matte)
    ref, _ = load_rgb(reference, matte)
    error = aspect_error(im.size, ref.size)
    if error > tolerance:
        raise ValueError(f"Aspect mismatch ({error:.3%}); regenerate, do not stretch/crop.")
    result = im.convert("L").point(lambda value: 0 if value < threshold else 255).convert("RGB")
    colors = result.getcolors(3)
    if colors is None or {color for _, color in colors} != {(0, 0, 0), (255, 255, 255)}:
        raise ValueError("Binary image is blank or not strictly black and white.")
    record = {
        "operation": "binarize_existing_lineart", "created_at": timestamp(),
        "source": meta, "reference_size": list(ref.size), "output_size": list(result.size),
        "threshold": threshold, "aspect_error": error, "resize_performed": False,
        "note": "This does not generate lineart or verify semantic geometry.",
    }
    save_png(output, result)
    record["output_sha256"] = sha256(output)
    write_json(sidecar(output), record)
    return record


def positive_int(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return value


def plan_dimensions(size: tuple[int, int], caps: dict[str, Any],
                    tolerance: float = 0.005) -> dict[str, Any]:
    """Select maximum valid native size, preferring exact aspect-ratio candidates.

    Capabilities are provided by the caller from a verified tool/API contract.
    This function does not discover a provider or perform image generation.
    """
    positive_int(size[0], "source_width")
    positive_int(size[1], "source_height")
    if not math.isfinite(tolerance) or not 0 <= tolerance <= 0.05:
        raise ValueError("Aspect tolerance must be between 0 and 0.05.")
    if caps.get("verified") is not True or not all(caps.get(k) for k in
            ("provider", "model", "endpoint", "checked_at", "evidence")):
        raise ValueError("Capabilities are not verified; fill provenance and effective tool limits.")
    base = {
        "policy": "max_native_supported", "target_aspect_dimensions": list(size),
        "capability_evidence": {k: caps.get(k) for k in
            ("provider", "model", "endpoint", "checked_at", "evidence")},
        "generated": False, "actual_native_size": None, "cap_at_4k": False,
    }
    if caps.get("supports_explicit_size") is not True:
        return {**base, "status": "unknown_maximum", "requested_size": None,
                "reason": "The current tool does not expose verified explicit size control."}

    for key in ("size_multiple", "max_edge", "max_width", "max_height", "max_pixels", "min_pixels"):
        if caps.get(key) is not None:
            positive_int(caps[key], key)
    step = positive_int(caps.get("size_multiple") or 1, "size_multiple")
    max_edge = caps.get("max_edge")
    max_width = caps.get("max_width") or max_edge
    max_height = caps.get("max_height") or max_edge
    max_pixels = caps.get("max_pixels")
    min_pixels = caps.get("min_pixels") or 1
    max_aspect = caps.get("max_aspect_ratio")
    for name, value in (("max_edge", max_edge), ("max_width", max_width),
                        ("max_height", max_height), ("max_pixels", max_pixels),
                        ("min_pixels", min_pixels)):
        if value is not None:
            positive_int(value, name)
    if max_aspect is not None and (not math.isfinite(max_aspect) or max_aspect < 1):
        raise ValueError("max_aspect_ratio must be finite and >= 1.")

    def valid(w: int, h: int) -> bool:
        return (
            w > 0 and h > 0 and w % step == 0 and h % step == 0
            and (max_width is None or w <= max_width)
            and (max_height is None or h <= max_height)
            and (max_edge is None or max(w, h) <= max_edge)
            and (max_pixels is None or w * h <= max_pixels)
            and w * h >= min_pixels
            and (max_aspect is None or max(w, h) / min(w, h) <= max_aspect)
            and aspect_error((w, h), size) <= tolerance + 1e-12
        )

    candidates: set[tuple[int, int]] = set()
    if caps.get("flexible_size"):
        if max_width is None or max_height is None or max_pixels is None:
            raise ValueError("Flexible sizes require verified edge/axis bounds and max_pixels.")
        if max_height // step > 200000:
            raise ValueError("Capability range exceeds this planner's safety limit.")
        ratio = size[0] / size[1]
        for h in range(step, max_height + 1, step):
            upper = min(max_width, max_pixels // h, math.floor(ratio * h * (1 + tolerance) + 1e-9))
            if max_edge:
                upper = min(upper, max_edge)
            if max_aspect:
                upper = min(upper, math.floor(max_aspect * h))
            w = (upper // step) * step
            if valid(w, h):
                candidates.add((w, h))
            # Include exact-aspect candidates even if the widest valid candidate is approximate.
            if (h * size[0]) % size[1] == 0:
                exact_w = h * size[0] // size[1]
                if valid(exact_w, h):
                    candidates.add((exact_w, h))
    else:
        for pair in caps.get("sizes", []):
            if not isinstance(pair, (list, tuple)) or len(pair) != 2:
                raise ValueError("sizes must contain [width, height] pairs.")
            w, h = positive_int(pair[0], "width"), positive_int(pair[1], "height")
            if valid(w, h):
                candidates.add((w, h))
    if not candidates:
        return {**base, "status": "blocked_aspect_ratio", "requested_size": None,
                "reason": "No verified native size preserves this aspect ratio within limits."}
    exact = [s for s in candidates if s[0] * size[1] == s[1] * size[0]]
    chosen = max(exact or list(candidates),
                 key=lambda s: (s[0] * s[1], -aspect_error(s, size)))
    return {
        **base, "status": "ready", "requested_size": list(chosen),
        "requested_pixels": chosen[0] * chosen[1],
        "aspect_error": aspect_error(chosen, size), "exact_aspect": bool(exact),
        "selection": "max_area_exact_aspect" if exact else "max_area_within_tolerance",
        "native_4k_long_edge_capability": max(chosen) >= 3840,
        "native_4k_verified_from_output": False,
        "if_below_4k": "keep_native; optional labeled upscale within authorization",
    }


def check_files(source: Path, lineart: Path, blur: Path, sigma: float = 9.0,
                mode: str = "absolute", reference_long_edge: int = 1536,
                tolerance: float = 0.005, final: Path | None = None,
                matte: str | None = None) -> dict[str, Any]:
    if not math.isfinite(tolerance) or not 0 <= tolerance <= 0.05:
        raise ValueError("Aspect tolerance must be between 0 and 0.05.")
    src, _ = load_rgb(source, matte)
    line, _ = load_rgb(lineart, matte)
    col, _ = load_rgb(blur, matte)
    colors = line.getcolors(3)
    checks = {
        "lineart_aspect_matches": aspect_error(line.size, src.size) <= tolerance,
        "lineart_strict_black_white": colors is not None and
            {c for _, c in colors} == {(0, 0, 0), (255, 255, 255)},
        "blur_has_source_dimensions": col.size == src.size,
    }
    used = effective_sigma(src.size, sigma, mode, reference_long_edge)
    if col.size == src.size:
        expected = src.filter(ImageFilter.GaussianBlur(used))
        max_error = max(hi for lo, hi in ImageChops.difference(expected, col).getextrema())
        checks["blur_matches_declared_algorithm"] = max_error == 0
    else:
        max_error = None
        checks["blur_matches_declared_algorithm"] = False
    final_size = None
    if final:
        result, _ = load_rgb(final, matte)
        final_size = list(result.size)
        checks["final_aspect_matches"] = aspect_error(result.size, src.size) <= tolerance
    return {
        "status": "file_checks_passed" if all(checks.values()) else "file_checks_failed",
        "checks": checks, "source_size": list(src.size), "lineart_size": list(line.size),
        "blur_size": list(col.size), "final_size": final_size,
        "sigma_effective_px": used, "blur_max_channel_error": max_error,
        "visual_review": "not_performed", "delivery_approved": False,
        "note": "File checks do not establish identity, geometry, realism or improved visual quality.",
        "pillow_version": PILLOW_VERSION,
    }


def export_files(source: Path, outdir: Path, name: str,
                 matte: str | None = None) -> dict[str, Any]:
    if not name or Path(name).name != name or name in {".", ".."}:
        raise ValueError("name must be a simple filename stem.")
    png, jpg = outdir / f"{name}.png", outdir / f"{name}.jpg"
    report = outdir / f"{name}.json"
    ensure_new([png, jpg, report])
    im, meta = load_rgb(source, matte)
    save_png(png, im)
    with jpg.open("xb") as stream:
        im.save(stream, format="JPEG", quality=95, subsampling=0, icc_profile=SRGB_BYTES)
    record = {
        "operation": "export_without_resize", "source": meta,
        "output_size": list(im.size), "resize_performed": False,
        "generation_origin": "caller_must_supply_and_verify",
        "png_sha256": sha256(png), "jpg_sha256": sha256(jpg),
        "exif_removed": True, "jpeg_quality": 95, "jpeg_subsampling": "4:4:4",
    }
    write_json(report, record)
    return record


def upscale(source: Path, output: Path, long_edge: int,
            matte: str | None = None) -> dict[str, Any]:
    ensure_new([output, sidecar(output)])
    im, meta = load_rgb(source, matte)
    positive_int(long_edge, "long_edge")
    if long_edge <= max(im.size):
        raise ValueError("Source already meets/exceeds target; keep native, do not downsample here.")
    scale = long_edge / max(im.size)
    target = (round(im.width * scale), round(im.height * scale))
    if target[0] * target[1] > 100_000_000:
        raise ValueError("Output exceeds the 100MP safety bound of this utility.")
    result = im.resize(target, Image.Resampling.LANCZOS)
    record = {
        "operation": "upscale_lanczos", "source": meta, "source_size": list(im.size),
        "output_size": list(target), "method": "Pillow.Image.Resampling.LANCZOS",
        "native_generation": False, "generative_super_resolution": False,
        "new_true_detail_claimed": False, "created_at": timestamp(),
    }
    save_png(output, result)
    record["output_sha256"] = sha256(output)
    write_json(sidecar(output), record)
    return record


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    def add_input(p):
        p.add_argument("--input", type=Path, required=True)
        p.add_argument("--matte", default=None)

    def add_blur_params(p):
        p.add_argument("--sigma", type=float, default=9.0)
        p.add_argument("--radius-mode", choices=["absolute", "relative"], default="absolute")
        p.add_argument("--reference-long-edge", type=int, default=1536)

    p = sub.add_parser("inspect"); add_input(p)
    p.add_argument("--report", type=Path)
    p = sub.add_parser("blur"); add_input(p); add_blur_params(p)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--source-copy", type=Path)
    p = sub.add_parser("binarize"); add_input(p)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--threshold", type=int, default=200)
    p.add_argument("--aspect-tolerance", type=float, default=0.005)
    p = sub.add_parser("plan")
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--capabilities", type=Path, required=True)
    p.add_argument("--report", type=Path)
    p.add_argument("--aspect", help="Explicit task ratio, e.g. 9:16; recorded as an override.")
    p.add_argument("--aspect-tolerance", type=float, default=0.005)
    p = sub.add_parser("check"); add_blur_params(p)
    for key in ("source", "lineart", "blur"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--final", type=Path)
    p.add_argument("--report", type=Path)
    p.add_argument("--aspect-tolerance", type=float, default=0.005)
    p.add_argument("--matte", default=None)
    p = sub.add_parser("export"); add_input(p)
    p.add_argument("--outdir", type=Path, required=True)
    p.add_argument("--name", default="final_native")
    p = sub.add_parser("upscale"); add_input(p)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--long-edge", type=int, default=3840)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        if getattr(args, "report", None):
            ensure_new([args.report])
        if args.command == "inspect":
            result = inspect_image(args.input)
        elif args.command == "blur":
            result = blur_image(args.input, args.output, args.sigma, args.radius_mode,
                                args.reference_long_edge, args.source_copy, args.matte)
        elif args.command == "binarize":
            result = binarize(args.input, args.reference, args.output, args.threshold,
                              args.aspect_tolerance, args.matte)
        elif args.command == "plan":
            actual = tuple(inspect_image(args.source)["oriented_size"])
            target = actual
            if args.aspect:
                parts = args.aspect.split(":")
                if len(parts) != 2 or not all(x.isdigit() and int(x) > 0 for x in parts):
                    raise ValueError("--aspect must be positive width:height, e.g. 9:16.")
                target = tuple(map(int, parts))
            caps = json.loads(args.capabilities.read_text(encoding="utf-8"))
            result = plan_dimensions(target, caps, args.aspect_tolerance)
            result["source_size"] = list(actual)
            result["explicit_aspect_override"] = args.aspect
        elif args.command == "check":
            result = check_files(args.source, args.lineart, args.blur, args.sigma,
                                 args.radius_mode, args.reference_long_edge,
                                 args.aspect_tolerance, args.final, args.matte)
        elif args.command == "export":
            result = export_files(args.input, args.outdir, args.name, args.matte)
        else:
            result = upscale(args.input, args.output, args.long_edge, args.matte)
        if getattr(args, "report", None):
            write_json(args.report, result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 2 if result.get("status") in {
            "file_checks_failed", "blocked_aspect_ratio", "unknown_maximum"
        } else 0
    except (OSError, ValueError, TypeError, Image.DecompressionBombError) as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
