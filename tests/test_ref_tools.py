from __future__ import annotations
from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from PIL import Image, ImageChops, ImageDraw, ImageFilter

from scripts import ref_tools as rt

ROOT = Path(__file__).resolve().parents[1]


def fake_caps(**updates):
    """Synthetic capabilities for unit tests, not a real model's limits."""
    data = {
        "provider": "TEST_ONLY", "model": "synthetic-flexible",
        "endpoint": "unit_test", "checked_at": "test",
        "evidence": "synthetic fixture; never use as provider documentation",
        "verified": True, "supports_explicit_size": True,
        "flexible_size": True, "sizes": [],
        "max_edge": 3840, "max_pixels": 8294400,
        "min_pixels": 655360, "size_multiple": 16, "max_aspect_ratio": 3,
    }
    data.update(updates)
    return data


class ReferenceToolsTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.p = Path(self.temp.name)
        self.source = self.p / "source.png"
        im = Image.new("RGB", (90, 160), "#a48679")
        draw = ImageDraw.Draw(im)
        draw.rectangle((15, 30, 70, 140), fill="#cf788c")
        draw.ellipse((25, 8, 65, 50), fill="#eed4c7")
        im.save(self.source)
        self.line = self.p / "line_raw.png"
        li = Image.new("RGB", (180, 320), "white")
        ImageDraw.Draw(li).rectangle((30, 60, 140, 280), outline=(30,30,30), width=2)
        li.save(self.line)

    def tearDown(self):
        self.temp.cleanup()

    def test_blur_exact(self):
        out = self.p / "blur.png"
        rec = rt.blur_image(self.source, out, 9)
        with Image.open(self.source) as src, Image.open(out) as actual:
            self.assertIsNone(ImageChops.difference(
                src.filter(ImageFilter.GaussianBlur(9)), actual).getbbox())
        self.assertEqual(rec["sigma_effective_px"], 9)
        self.assertEqual(rec["output_size"], [90,160])

    def test_blur_source_copy(self):
        out, copy = self.p/"blur.png", self.p/"normalized.png"
        rt.blur_image(self.source, out, source_copy=copy)
        self.assertEqual(rt.inspect_image(copy)["oriented_size"], [90,160])

    def test_relative_sigma(self):
        self.assertEqual(rt.effective_sigma((2160,3840),9,"relative",1536),22.5)
        self.assertEqual(rt.effective_sigma((2160,3840),9,"absolute",1536),9)

    def test_invalid_sigma(self):
        for bad in (0,-1,float("nan"),float("inf")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                rt.effective_sigma((90,160),bad,"absolute",1536)

    def test_no_overwrite(self):
        original = self.source.read_bytes()
        with self.assertRaises(FileExistsError):
            rt.blur_image(self.source,self.source)
        self.assertEqual(self.source.read_bytes(),original)

    def test_no_output_extension_disguise(self):
        with self.assertRaises(ValueError):
            rt.blur_image(self.source,self.p/"blur.jpg")

    def test_lineart_different_pixels_same_ratio(self):
        out=self.p/"line_bw.png"
        rt.binarize(self.line,self.source,out)
        with Image.open(out) as im:
            self.assertEqual(im.size,(180,320))
            self.assertEqual({c for n,c in im.getcolors(3)},{(0,0,0),(255,255,255)})

    def test_wrong_lineart_ratio_blocked(self):
        bad=self.p/"wrong.png"
        Image.new("RGB",(100,150),"white").save(bad)
        with self.assertRaisesRegex(ValueError,"Aspect mismatch"):
            rt.binarize(bad,self.source,self.p/"badout.png")

    def test_blank_lineart_blocked(self):
        bad=self.p/"blank.png"
        Image.new("RGB",(90,160),"white").save(bad)
        with self.assertRaisesRegex(ValueError,"blank"):
            rt.binarize(bad,self.source,self.p/"badout.png")

    def test_invalid_tolerance(self):
        with self.assertRaises(ValueError):
            rt.binarize(self.line,self.source,self.p/"out.png",tolerance=float("nan"))

    def test_file_checks_not_visual_approval(self):
        col, line=self.p/"blur.png",self.p/"line_bw.png"
        rt.blur_image(self.source,col)
        rt.binarize(self.line,self.source,line)
        rep=rt.check_files(self.source,line,col)
        self.assertEqual(rep["status"],"file_checks_passed")
        self.assertEqual(rep["visual_review"],"not_performed")
        self.assertFalse(rep["delivery_approved"])

    def test_wrong_sigma_detected(self):
        col, line=self.p/"blur.png",self.p/"line_bw.png"
        rt.blur_image(self.source,col,sigma=3)
        rt.binarize(self.line,self.source,line)
        rep=rt.check_files(self.source,line,col,sigma=9)
        self.assertFalse(rep["checks"]["blur_matches_declared_algorithm"])

    def test_plan_portrait_4k(self):
        plan=rt.plan_dimensions((864,1536),fake_caps())
        self.assertEqual(plan["requested_size"],[2160,3840])
        self.assertTrue(plan["native_4k_long_edge_capability"])
        self.assertFalse(plan["native_4k_verified_from_output"])

    def test_plan_landscape_4k(self):
        self.assertEqual(rt.plan_dimensions((160,90),fake_caps())["requested_size"],[3840,2160])

    def test_plan_not_capped_at_4k(self):
        caps=fake_caps(max_edge=7680,max_pixels=33177600)
        plan=rt.plan_dimensions((9,16),caps)
        self.assertEqual(plan["requested_size"],[4320,7680])

    def test_plan_square_honors_pixel_budget(self):
        self.assertEqual(rt.plan_dimensions((1,1),fake_caps())["requested_size"],[2880,2880])

    def test_plan_enumerated_sizes(self):
        caps=fake_caps(flexible_size=False,
            sizes=[[720,1280],[1080,1920],[1440,2560]],size_multiple=1)
        self.assertEqual(rt.plan_dimensions((9,16),caps)["requested_size"],[1440,2560])

    def test_plan_wrong_ratio_blocked(self):
        caps=fake_caps(flexible_size=False,sizes=[[1024,1536]])
        self.assertEqual(rt.plan_dimensions((9,16),caps)["status"],"blocked_aspect_ratio")

    def test_plan_unknown_tool_control(self):
        caps=fake_caps(supports_explicit_size=False)
        self.assertEqual(rt.plan_dimensions((9,16),caps)["status"],"unknown_maximum")

    def test_unverified_caps_blocked(self):
        for verified in (False,"true",None):
            with self.subTest(verified=verified),self.assertRaises(ValueError):
                rt.plan_dimensions((9,16),fake_caps(verified=verified))

    def test_incomplete_flexible_caps_blocked(self):
        with self.assertRaises(ValueError):
            rt.plan_dimensions((9,16),fake_caps(max_pixels=None))

    def test_invalid_capability_grid(self):
        with self.assertRaises(ValueError):
            rt.plan_dimensions((9,16),fake_caps(size_multiple=0))

    def test_export_preserves_dimensions(self):
        rec=rt.export_files(self.source,self.p/"delivery","final_native")
        self.assertEqual(rec["output_size"],[90,160])
        self.assertFalse(rec["resize_performed"])
        self.assertEqual(rt.inspect_image(self.p/"delivery/final_native.jpg")["oriented_size"],[90,160])

    def test_export_name_path_rejected(self):
        with self.assertRaises(ValueError):
            rt.export_files(self.source,self.p/"delivery","../leak")

    def test_upscale_is_labelled_interpolation(self):
        out=self.p/"upscaled.png"
        rec=rt.upscale(self.source,out,320)
        self.assertEqual(rec["output_size"],[180,320])
        self.assertFalse(rec["native_generation"])
        self.assertFalse(rec["new_true_detail_claimed"])

    def test_upscale_no_downsample(self):
        with self.assertRaises(ValueError):
            rt.upscale(self.source,self.p/"small.png",80)

    def test_transparency_requires_matte(self):
        rgba=self.p/"alpha.png"
        Image.new("RGBA",(9,16),(255,0,0,100)).save(rgba)
        with self.assertRaisesRegex(ValueError,"matte"):
            rt.load_rgb(rgba)
        im,meta=rt.load_rgb(rgba,matte="#ffffff")
        self.assertEqual(im.mode,"RGB")
        self.assertEqual(meta["matte"],"#ffffff")

    def test_exif_orientation(self):
        src=self.p/"rotated.jpg"
        exif=Image.Exif(); exif[274]=6
        Image.new("RGB",(30,20),"red").save(src,exif=exif)
        im,meta=rt.load_rgb(src)
        self.assertEqual(im.size,(20,30))
        self.assertEqual(meta["orientation_before"],6)

    def test_animation_rejected(self):
        gif=self.p/"animated.gif"
        frames=[Image.new("RGB",(10,10),c) for c in ["red","blue"]]
        frames[0].save(gif,save_all=True,append_images=frames[1:],duration=100,loop=0)
        with self.assertRaisesRegex(ValueError,"multiframe"):
            rt.load_rgb(gif)

    def test_command_pipeline(self):
        def run(*args):
            buf = io.StringIO()
            with redirect_stdout(buf):
                self.assertEqual(rt.main(list(map(str, args))), 0)
            return json.loads(buf.getvalue())

        caps, report = self.p / "caps.json", self.p / "plan.json"
        caps.write_text(json.dumps(fake_caps()), encoding="utf-8")
        plan = run("plan", "--source", self.source, "--capabilities", caps,
                   "--aspect", "16:9", "--report", report)
        self.assertEqual(plan, json.loads(report.read_text(encoding="utf-8")))
        self.assertEqual(plan["requested_size"], [3840, 2160])
        col, bw = self.p / "color.png", self.p / "bw.png"
        opts = ("--sigma", 8, "--reference-long-edge", 320, "--radius-mode", "relative")
        blur = run("blur", "--input", self.source, "--output", col, *opts)
        self.assertEqual(blur["sigma_effective_px"], 4)
        run("binarize", "--input", self.line, "--reference", self.source, "--output", bw)
        run("export", "--input", self.source, "--outdir", self.p, "--name", "native")
        final = self.p / "native.png"
        run("check", "--source", self.source, "--lineart", bw, "--blur", col,
            "--final", final, "--aspect-tolerance", 0, *opts)
        self.assertEqual(run("inspect", "--input", final)["oriented_size"], [90, 160])
        with Image.open(self.source) as src, Image.open(final) as copy:
            self.assertEqual(copy.tobytes(), src.tobytes())
        enlarged = run("upscale", "--input", final, "--output", self.p / "large.png",
                       "--long-edge", 320)
        self.assertEqual(enlarged["output_size"], [180, 320])

    def test_cli_help(self):
        proc=subprocess.run([sys.executable,str(ROOT/"scripts/ref_tools.py"),"--help"],
                            text=True,capture_output=True,timeout=20)
        self.assertEqual(proc.returncode,0)
        self.assertIn("binarize",proc.stdout)

    def test_cli_error_is_nonzero(self):
        proc=subprocess.run([sys.executable,str(ROOT/"scripts/ref_tools.py"),"blur",
            "--input",str(self.source),"--output",str(self.p/"fail.png"),"--sigma","-1"],
            text=True,capture_output=True,timeout=20)
        self.assertEqual(proc.returncode,2)
        self.assertEqual(json.loads(proc.stderr.strip().splitlines()[-1])["status"],"error")


if __name__=="__main__":
    unittest.main()
