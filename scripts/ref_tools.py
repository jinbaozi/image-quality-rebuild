#!/usr/bin/env python3
"""Deterministic reference tools. No network, API calls, or AI generation.

Use denoise for a finished image, blur only for a color reference.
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

VERSION = "1.2.0"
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


def require_png(path: Path) -> None:
    if path.suffix.lower() != ".png":
        raise ValueError("Lossless output must have a .png extension.")


def save_png(path: Path, image: Image.Image, compress_level: int = 1) -> None:
    require_png(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        image.save(stream, format="PNG", compress_level=compress_level, icc_profile=SRGB_BYTES)


def save_result(output: Path, image: Image.Image, source: dict[str, Any],
                operation: str, compress_level: int = 1, **details: Any) -> dict[str, Any]:
    save_png(output, image, compress_level)
    record = {
        "operation": operation, "tool_version": VERSION, "created_at": timestamp(),
        "source": source, "output_size": list(image.size), "output_sha256": sha256(output),
        "png_compress_level": compress_level,
        **details,
    }
    write_json(sidecar(output), record)
    return record


def inspect_image(path: Path, matte: str | None = None) -> dict[str, Any]:
    """Read the encoded file. Legacy --matte has no effect on inspection."""
    with Image.open(path) as image:
        image.load()
        orientation = image.getexif().get(274, 1)
        return {
            "file": path.name, "sha256": sha256(path),
            "encoded_size": list(image.size),
            "oriented_size": list(image.size[::-1] if orientation in (5, 6, 7, 8) else image.size),
            "mode": image.mode, "format": image.format,
            "frames": getattr(image, "n_frames", 1),
            "has_icc": bool(image.info.get("icc_profile")),
            "exif_orientation": orientation,
            "has_alpha_channel": image.mode in {"LA", "RGBA", "PA"} or "transparency" in image.info,
            "bytes": path.stat().st_size,
        }


def load_rgb(path: Path, matte: str | None = None, *,
             hash_source: bool = True) -> tuple[Image.Image, dict[str, Any]]:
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
        im = ImageOps.exif_transpose(raw)

    alpha = None
    if im.mode in {"LA", "RGBA"} or "transparency" in im.info:
        rgba = im.convert("RGBA")
        alpha = rgba.getchannel("A")
        im = rgba.convert("RGB")
        if alpha.getextrema()[0] == 255:
            alpha = None
        elif matte is None:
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
        if im.mode != "RGB":
            im = im.convert("RGB")
        color_action = "assumed_srgb_no_icc"

    if alpha is not None:
        background = Image.new("RGB", im.size, ImageColor.getrgb(matte))
        im = Image.composite(im, background, alpha)

    # Strip EXIF and other private metadata; embed only a fresh sRGB profile on export.
    im.info.clear()
    return im, {
        "file": path.name, "source_sha256": sha256(path) if hash_source else None,
        "encoded_size": list(encoded_size), "normalized_size": list(im.size),
        "orientation_before": orientation, "color_action": color_action,
        "matte": matte, "pillow_version": PILLOW_VERSION,
    }


def transform_input(source: Path, output: Path, matte: str | None,
                    source_copy: Path | None = None) -> tuple[Image.Image, dict[str, Any]]:
    outputs = [output, source_copy] if source_copy else [output]
    ensure_new([*outputs, sidecar(output)])
    for path in outputs:
        require_png(path)
    return load_rgb(source, matte)


def validate_tolerance(tolerance: float) -> None:
    if not math.isfinite(tolerance) or not 0 <= tolerance <= 0.05:
        raise ValueError("Aspect tolerance must be between 0 and 0.05.")


def is_lineart(image: Image.Image) -> bool:
    colors = image.getcolors(2)
    return colors is not None and {c for _, c in colors} == {(0, 0, 0), (255, 255, 255)}


def denoise_image(source: Path, output: Path, strength: float = 1.0,
                  sharpen: float = 0.3, matte: str | None = None,
                  dark_speckles: bool = False) -> dict[str, Any]:
    # Keep NumPy startup out of the other commands.
    if not __package__:
        from denoise import denoise_rgb
    else:
        from .denoise import denoise_rgb

    image, meta = transform_input(source, output, matte)
    result, report = denoise_rgb(image, strength, sharpen, dark_speckles)
    return save_result(output, result, meta, "adaptive_denoise", **report,
                       resize_performed=False, native_generation=False,
                       visual_review="not_performed", delivery_approved=False)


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
    im, meta = transform_input(source, output, matte, source_copy)
    sigma_used = effective_sigma(im.size, sigma, mode, reference_long_edge)
    result = im.filter(ImageFilter.GaussianBlur(radius=sigma_used))
    if source_copy:
        save_png(source_copy, im)
    return save_result(output, result, meta, "gaussian_blur", compress_level=4,
                       sigma_base_px=sigma, radius_mode=mode,
                       reference_long_edge_px=reference_long_edge,
                       sigma_effective_px=sigma_used, color_edits=False,
                       resize_performed=False, implementation="Pillow.ImageFilter.GaussianBlur")


def binarize(source: Path, reference: Path, output: Path,
             threshold: int = 200, tolerance: float = 0.005,
             matte: str | None = None) -> dict[str, Any]:
    validate_tolerance(tolerance)
    if not 1 <= threshold <= 254:
        raise ValueError("threshold must be between 1 and 254.")
    im, meta = transform_input(source, output, matte)
    ref_size = load_rgb(reference, matte, hash_source=False)[0].size
    error = aspect_error(im.size, ref_size)
    if error > tolerance:
        raise ValueError(f"Aspect mismatch ({error:.3%}); regenerate, do not stretch/crop.")
    result = im.convert("L").point(lambda value: 0 if value < threshold else 255).convert("RGB")
    if not is_lineart(result):
        raise ValueError("Binary image is blank or not strictly black and white.")
    return save_result(output, result, meta, "binarize_existing_lineart", compress_level=4,
                       reference_size=list(ref_size), threshold=threshold, aspect_error=error,
                       resize_performed=False,
                       note="This does not generate lineart or verify semantic geometry.")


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
    validate_tolerance(tolerance)
    evidence = {k: caps.get(k) for k in ("provider", "model", "endpoint", "checked_at", "evidence")}
    if caps.get("verified") is not True or not all(evidence.values()):
        raise ValueError("Capabilities are not verified; fill provenance and effective tool limits.")
    base = {
        "policy": "max_native_supported", "target_aspect_dimensions": list(size),
        "capability_evidence": evidence,
        "generated": False, "actual_native_size": None, "cap_at_4k": False,
    }
    if caps.get("supports_explicit_size") is not True:
        return {**base, "status": "unknown_maximum", "requested_size": None,
                "reason": "The current tool does not expose verified explicit size control."}

    for key in ("size_multiple", "max_edge", "max_width", "max_height", "max_pixels", "min_pixels"):
        if caps.get(key) is not None:
            positive_int(caps[key], key)
    step = caps.get("size_multiple") or 1
    max_edge = caps.get("max_edge")
    max_width = caps.get("max_width") or max_edge
    max_height = caps.get("max_height") or max_edge
    max_pixels = caps.get("max_pixels")
    min_pixels = caps.get("min_pixels") or 1
    max_aspect = caps.get("max_aspect_ratio")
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
    validate_tolerance(tolerance)
    src, _ = load_rgb(source, matte, hash_source=False)
    line, _ = load_rgb(lineart, matte, hash_source=False)
    line_size = line.size
    checks = {
        "lineart_aspect_matches": aspect_error(line_size, src.size) <= tolerance,
        "lineart_strict_black_white": is_lineart(line),
    }
    del line
    col, _ = load_rgb(blur, matte, hash_source=False)
    checks["blur_has_source_dimensions"] = col.size == src.size
    used = effective_sigma(src.size, sigma, mode, reference_long_edge)
    max_error = None
    if checks["blur_has_source_dimensions"]:
        expected = src.filter(ImageFilter.GaussianBlur(used))
        max_error = max(hi for lo, hi in ImageChops.difference(expected, col).getextrema())
        del expected
    checks["blur_matches_declared_algorithm"] = max_error == 0
    final_size = None
    if final:
        result, _ = load_rgb(final, matte, hash_source=False)
        final_size = list(result.size)
        checks["final_aspect_matches"] = aspect_error(result.size, src.size) <= tolerance
    return {
        "status": "file_checks_passed" if all(checks.values()) else "file_checks_failed",
        "checks": checks, "source_size": list(src.size), "lineart_size": list(line_size),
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
    im, meta = transform_input(source, output, matte)
    positive_int(long_edge, "long_edge")
    if long_edge <= max(im.size):
        raise ValueError("Source already meets/exceeds target; keep native, do not downsample here.")
    scale = long_edge / max(im.size)
    target = (round(im.width * scale), round(im.height * scale))
    if target[0] * target[1] > 100_000_000:
        raise ValueError("Output exceeds the 100MP safety bound of this utility.")
    result = im.resize(target, Image.Resampling.LANCZOS)
    return save_result(output, result, meta, "upscale_lanczos", source_size=list(im.size),
                       method="Pillow.Image.Resampling.LANCZOS", native_generation=False,
                       generative_super_resolution=False, new_true_detail_claimed=False)


def plan_source(source: Path, capabilities: Path, aspect: str | None,
                tolerance: float) -> dict[str, Any]:
    actual = tuple(inspect_image(source)["oriented_size"])
    target = actual
    if aspect:
        parts = aspect.split(":")
        if len(parts) != 2 or not all(x.isdigit() and int(x) > 0 for x in parts):
            raise ValueError("--aspect must be positive width:height, e.g. 9:16.")
        target = tuple(map(int, parts))
    caps = json.loads(capabilities.read_text(encoding="utf-8"))
    result = plan_dimensions(target, caps, tolerance)
    return {**result, "source_size": list(actual), "explicit_aspect_override": aspect}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(required=True)

    def command(name, handler, help_text):
        p = sub.add_parser(name, help=help_text)
        p.set_defaults(handler=handler)
        return p

    def transform(name, handler, help_text):
        p = command(name, handler, help_text)
        p.add_argument("--input", dest="source", type=Path, required=True)
        p.add_argument("--output", type=Path, required=True)
        p.add_argument("--matte")
        return p

    def blur_params(p):
        p.add_argument("--sigma", type=float, default=9.0)
        p.add_argument("--radius-mode", dest="mode", choices=["absolute", "relative"], default="absolute")
        p.add_argument("--reference-long-edge", type=int, default=1536)

    def aspect_param(p):
        p.add_argument("--aspect-tolerance", dest="tolerance", type=float, default=0.005)

    p = command("inspect", inspect_image, "Inspect a source image.")
    p.add_argument("--input", dest="path", type=Path, required=True)
    p.add_argument("--matte", help=argparse.SUPPRESS)
    p.add_argument("--report", type=Path)
    p = transform("denoise", denoise_image, "Reduce grain on a finished image without resizing.")
    p.add_argument("--strength", type=float, default=1.0, help="Noise scale 0–2. Zero bypasses all filtering.")
    p.add_argument("--sharpen", type=float, default=0.3, help="Edge contrast 0–1, luma only.")
    p.add_argument("--dark-speckles", action="store_true",
                   help="Suppress isolated color spots on dark backgrounds. Avoid colored point lights.")
    p = transform("blur", blur_image, "Make a low-frequency color reference.")
    blur_params(p)
    p.add_argument("--source-copy", type=Path)
    p = transform("binarize", binarize, "Threshold existing line art.")
    aspect_param(p)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--threshold", type=int, default=200)
    p = command("plan", plan_source, "Plan native dimensions.")
    aspect_param(p)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--capabilities", type=Path, required=True)
    p.add_argument("--report", type=Path)
    p.add_argument("--aspect", help="Explicit task ratio, e.g. 9:16. Recorded as an override.")
    p = command("check", check_files, "Check reference files.")
    blur_params(p)
    aspect_param(p)
    for key in ("source", "lineart", "blur"):
        p.add_argument("--" + key, type=Path, required=True)
    p.add_argument("--final", type=Path)
    p.add_argument("--report", type=Path)
    p.add_argument("--matte")
    p = command("export", export_files, "Export PNG and JPEG at original dimensions.")
    p.add_argument("--input", dest="source", type=Path, required=True)
    p.add_argument("--outdir", type=Path, required=True)
    p.add_argument("--matte")
    p.add_argument("--name", default="final_native")
    p = transform("upscale", upscale, "Enlarge with Lanczos interpolation.")
    p.add_argument("--long-edge", type=int, default=3840)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = vars(build_parser().parse_args(argv))
    handler = args.pop("handler")
    report = args.pop("report", None)
    try:
        if report:
            ensure_new([report])
        result = handler(**args)
        if report:
            write_json(report, result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 2 if result.get("status") in {
            "file_checks_failed", "blocked_aspect_ratio", "unknown_maximum"
        } else 0
    except (OSError, ValueError, TypeError, ImportError, Image.DecompressionBombError) as exc:
        print(json.dumps({"status": "error", "error": str(exc)}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
