"""Quantitative regression cases. No network, API key or private fixtures."""

import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image, ImageDraw

from scripts import denoise, ref_tools as rt
from tests.benchmark import diagnostics, fixture, psnr


def filtered(rgb, **options):
    image, _ = denoise.denoise_rgb(Image.fromarray(rgb), **options)
    return np.asarray(image)


class QualityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.clean, cls.noisy = fixture(256, 300)
        cls.output = filtered(cls.noisy)

    def test_reference_error_and_color(self):
        self.assertGreater(psnr(self.clean, self.output) - psnr(self.clean, self.noisy), 5)
        shift = (self.output.astype(float) - self.clean).mean(axis=(0, 1))
        self.assertLess(abs(shift).max(), 0.5)

    def test_flat_regions_and_strong_edges(self):
        d = diagnostics(self.noisy, self.output)
        self.assertGreater(d["flat_hf_drop_pct"], 60)
        self.assertTrue(95 < d["edge_gradient_pct"] < 106)

    def test_thread_and_weave_contrast(self):
        self.assertGreater(self.output[155:, 10:128:9].mean(), 210)
        weave = np.s_[155:, 130:]
        ratio = self.output[weave].std() / self.clean[weave].std()
        self.assertTrue(0.95 < ratio < 1.10)

    def test_regular_textures_are_not_random_noise(self):
        y, x = np.ogrid[:128, :128]
        for pattern in (35 * ((x + y) % 6 < 2), np.sin(x * 2 + y * 0.8) * np.cos(y * 1.4) * 10):
            rgb = np.repeat(np.rint(128 + pattern).astype(np.uint8)[:, :, None], 3, axis=2)
            np.testing.assert_array_equal(filtered(rgb), rgb)

    def test_only_chroma_noise_keeps_luminance(self):
        noise = np.random.default_rng(18).integers(-12, 13, (160, 160))
        rgb = np.stack([120 + noise, 120 + 0 * noise, 120 - noise], axis=2).astype(np.uint8)
        result = filtered(rgb)
        self.assertLess(result.std(), 0.5 * rgb.std())
        np.testing.assert_array_equal(result.astype(int).sum(axis=2), np.full(noise.shape, 360))

    def test_correlated_grain(self):
        n = np.random.default_rng(1).normal(128, 6, (128, 128, 1))
        rgb = np.repeat(n.astype(np.uint8), 3, 2).repeat(2, 0).repeat(2, 1)
        self.assertLess(filtered(rgb).std(), 0.8 * rgb.std())

    def test_local_noise_with_solid_background(self):
        rgb = self.noisy.copy()
        rgb[:, 110:] = 255
        out = filtered(rgb)
        self.assertLess(out[5:60, 10:30].std(), rgb[5:60, 10:30].std())
        np.testing.assert_array_equal(out[:, 113:], rgb[:, 113:])

    def test_clean_line_art_and_tiny_inputs(self):
        for size in ((128, 128), (1, 18), (5, 7)):
            im = Image.new("RGB", size, "white")
            ImageDraw.Draw(im).line((0, 0, size[0], size[1]), "black")
            out, meta = denoise.denoise_rgb(im)
            self.assertEqual(meta["skipped"], "low_noise")
            np.testing.assert_array_equal(out, im)

    def test_dark_speckles_opt_in_preserves_lines_and_bright_points(self):
        rgb = np.full((96, 80, 3), 32, dtype=np.uint8)
        rgb[20:23, 30:33] = [24, 12, 80]  # Equal luma to the background.
        rgb[:, 50] = [24, 12, 80]
        rgb[45, 60] = [240, 220, 140]
        np.testing.assert_array_equal(filtered(rgb), rgb)
        cleaned, info = denoise.denoise_rgb(Image.fromarray(rgb), dark_speckles=True)
        self.assertEqual(info["despeckled_pixels"], 9)
        rgb[20:23, 30:33] = 32
        np.testing.assert_array_equal(cleaned, rgb)

    def test_dark_spots_on_strip_boundary(self):
        rng = np.random.default_rng(123)
        rgb = rng.integers(28, 37, (100, 45, 3), dtype=np.uint8)
        rgb[20:23, 20:23] = [20, 12, 128]
        im = Image.fromarray(rgb)
        out, report = denoise.denoise_rgb(im, dark_speckles=True)
        with patch.object(denoise, "STRIP_PIXELS", 7 * im.width):
            strips, meta = denoise.denoise_rgb(im, dark_speckles=True)
        self.assertGreaterEqual(report["despeckled_pixels"], 9)
        self.assertEqual(meta, report)
        np.testing.assert_array_equal(strips, out)

    def test_strip_seams_match_whole_frame(self):
        with patch.object(denoise, "STRIP_PIXELS", 7 * self.noisy.shape[1]):
            np.testing.assert_array_equal(filtered(self.noisy), self.output)

    def test_zero_and_adjustable_controls(self):
        np.testing.assert_array_equal(filtered(self.noisy, strength=0), self.noisy)
        self.assertFalse(np.array_equal(filtered(self.noisy, sharpen=0), self.output))
        self.assertFalse(np.array_equal(filtered(self.noisy, strength=0.6), self.output))

    def test_invalid_controls(self):
        for option, limit in (("strength", 2), ("sharpen", 1)):
            for value in (float("nan"), float("inf"), -0.1, limit + 0.01):
                with self.subTest(option=option, value=value), self.assertRaises(ValueError):
                    filtered(self.noisy, **{option: value})


class DenoiseFilesTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.src, self.out = (Path(folder.name) / name for name in ("input.png", "out.png"))
        Image.fromarray(fixture(92, 141)[1]).save(self.src)

    def test_cli_and_provenance(self):
        digest = rt.sha256(self.src)
        proc = subprocess.run([sys.executable, rt.__file__, "denoise", "--input", self.src,
                               "--output", self.out], capture_output=True, text=True, timeout=20, check=True)
        meta = json.loads(proc.stdout)
        self.assertEqual(meta, json.loads(rt.sidecar(self.out).read_text(encoding="utf-8")))
        self.assertEqual(meta["source"]["source_sha256"], digest)
        self.assertEqual(rt.sha256(self.src), digest)
        self.assertEqual(meta["output_sha256"], rt.sha256(self.out))
        self.assertEqual(meta["output_size"], [92, 141])
        self.assertFalse(meta["delivery_approved"] or meta["native_generation"])
        self.assertIsNone(meta["skipped"])
        with Image.open(self.src) as src, Image.open(self.out) as out:
            self.assertIn("icc_profile", out.info)
            np.testing.assert_array_equal(out, filtered(np.asarray(src)))

    def test_no_overwrite_including_report(self):
        with self.assertRaises(FileExistsError):
            rt.denoise_image(self.src, self.src)
        rt.sidecar(self.out).touch()
        with self.assertRaises(FileExistsError):
            rt.denoise_image(self.src, self.out)
        self.assertFalse(self.out.exists())

    def test_invalid_output_and_parameters_leave_no_files(self):
        with self.assertRaises(ValueError):
            rt.denoise_image(self.src, self.out.with_suffix(".jpg"))
        with self.assertRaises(ValueError):
            rt.denoise_image(self.src, self.out, strength=-1)
        self.assertFalse(self.out.exists())
        self.assertFalse(rt.sidecar(self.out).exists())

    def test_orientation_and_metadata(self):
        exif = Image.Exif()
        exif[274], exif[315] = 6, "Remove"
        Image.new("RGB", (17, 25), "green").save(self.src, exif=exif)
        info = rt.denoise_image(self.src, self.out)
        self.assertEqual(info["output_size"], [25, 17])
        self.assertEqual(info["output_size"], rt.inspect_image(self.src)["oriented_size"])
        with Image.open(self.out) as image:
            self.assertFalse(image.getexif())

    def test_matte_is_explicit(self):
        Image.new("RGBA", (30, 30), (0, 0, 0, 0)).save(self.src)
        with self.assertRaisesRegex(ValueError, "matte"):
            rt.denoise_image(self.src, self.out)
        rt.denoise_image(self.src, self.out, matte="#123456")
        with Image.open(self.out) as image:
            self.assertEqual(image.getpixel((1, 1)), (18, 52, 86))
