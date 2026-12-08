"""run_gvhmr_pipeline.py --disable-depth-flag / run_c123.py --disable-depth-flag: convex_l2 không có cờ nổ depth
(fusion.convex_l2.depth_outlier_weight = 1.0) cho mọi biến thể, qua bản sao configs/pipeline.yml chỉ khác đúng khoá đó,
kết quả ở root và thư mục riêng. Chạy được không cần dữ liệu thật.

  venv311/bin/python -m unittest discover -s tests -p "test_disable_depth_flag.py"
"""
import contextlib
import importlib.util
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import run_c123  # noqa: E402
import run_gvhmr_pipeline as pipe  # noqa: E402
from config_loader import load_config  # noqa: E402

PIPELINE = ROOT / "configs" / "pipeline.yml"


def combined_segments():
    """Tệp segments giả của test_segments_c123 (zz1_test: 2 camera, zz2_other: 1 camera)."""
    spec = importlib.util.spec_from_file_location("_seg_tests", ROOT / "tests" / "test_segments_c123.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.COMBINED


class DerivedConfigTests(unittest.TestCase):
    def test_only_the_depth_key_differs(self):
        with tempfile.TemporaryDirectory() as t:
            dst, old = pipe.config_without_depth_flag(PIPELINE, Path(t) / "sub" / pipe.NODEPTH_CONFIG)
            self.assertTrue(dst.is_file())
            base, got = load_config(PIPELINE), load_config(dst)
            self.assertEqual(old, base["fusion"]["convex_l2"]["depth_outlier_weight"])
            self.assertNotEqual(old, 1.0)
            self.assertEqual(got["fusion"]["convex_l2"]["depth_outlier_weight"], 1.0)
            base["fusion"]["convex_l2"]["depth_outlier_weight"] = 1.0
            self.assertEqual(json.dumps(got, sort_keys=True, default=str), json.dumps(base, sort_keys=True, default=str))
            # văn bản: thêm đúng một dòng đầu, đổi đúng một dòng
            a, b = PIPELINE.read_text(encoding="utf-8").splitlines(), dst.read_text(encoding="utf-8").splitlines()
            self.assertTrue(b[0].startswith("# SINH TỰ ĐỘNG"))
            diff = [(x, y) for x, y in zip(a, b[1:]) if x != y]
            self.assertEqual(len(a), len(b) - 1)
            self.assertEqual(len(diff), 1)
            self.assertIn("depth_outlier_weight:", diff[0][1])
            self.assertIn("1.0", diff[0][1])
            # gọi lại: nội dung như cũ thì không ghi lại
            mt = os.stat(dst).st_mtime_ns
            pipe.config_without_depth_flag(PIPELINE, dst)
            self.assertEqual(os.stat(dst).st_mtime_ns, mt)

    def test_write_false_leaves_nothing(self):
        with tempfile.TemporaryDirectory() as t:
            dst = Path(t) / "x" / pipe.NODEPTH_CONFIG
            self.assertEqual(pipe.config_without_depth_flag(PIPELINE, dst, write=False)[0], dst)
            self.assertFalse(dst.exists())
            self.assertFalse(dst.parent.exists())

    def test_ambiguous_or_misplaced_key_stops(self):
        text = PIPELINE.read_text(encoding="utf-8")
        line = next(ln for ln in text.splitlines() if ln.strip().startswith("depth_outlier_weight:"))
        with tempfile.TemporaryDirectory() as t:
            two = Path(t) / "two.yml"
            two.write_text(text + "\ndepth_outlier_weight: 0.5\n", encoding="utf-8")
            with self.assertRaises(SystemExit):
                pipe.config_without_depth_flag(two, Path(t) / "o1.yml")
            moved = Path(t) / "moved.yml"   # khoá không nằm ở fusion.convex_l2: bản sao khác hơn một khoá
            moved.write_text(text.replace(line + "\n", "") + "\ndepth_outlier_weight: 0.05\n", encoding="utf-8")
            with self.assertRaises(SystemExit):
                pipe.config_without_depth_flag(moved, Path(t) / "o2.yml")
            self.assertFalse((Path(t) / "o2.yml").exists())


class NamesAndVariantsTests(unittest.TestCase):
    def test_nodepth_name(self):
        self.assertEqual(pipe.nodepth_name("{seq}_convex_ext"), "{seq}_convex_nodepth_ext")
        self.assertEqual(pipe.nodepth_name("{seq}_abl_ext"), "{seq}_abl_nodepth_ext")
        self.assertEqual(pipe.nodepth_name("{seq}_convex_nodepth_ext"), "{seq}_convex_nodepth_ext")
        self.assertEqual(pipe.nodepth_name("{seq}_x"), "{seq}_x_nodepth")

    def test_turns_depth_flag_off(self):
        self.assertTrue(pipe.turns_depth_flag_off("convex_l2@depth_outlier_weight=1.0"))
        self.assertTrue(pipe.turns_depth_flag_off("convex_l2@depth_outlier_weight=1"))
        self.assertFalse(pipe.turns_depth_flag_off("convex_l2@depth_outlier_weight=0.05"))
        self.assertFalse(pipe.turns_depth_flag_off("convex_l2"))
        self.assertFalse(pipe.turns_depth_flag_off("convex_l2@use_prior=false"))
        self.assertFalse(pipe.turns_depth_flag_off("naive"))
        # đúng một biến thể ablation bị bỏ
        self.assertEqual([m for m in pipe.ABLATION_METHODS if pipe.turns_depth_flag_off(m)],
                         ["convex_l2@depth_outlier_weight=1.0"])

    def test_c123_sources_match_pipeline_dirs(self):
        for src, nd in zip(run_c123.DEFAULT_SOURCES[:-1], run_c123.NODEPTH_SOURCES[:-1]):
            self.assertEqual(nd, f"{pipe.NODEPTH_ROOT}/{pipe.nodepth_name(src.rsplit('/', 1)[1])}")
        self.assertEqual(run_c123.NODEPTH_SOURCES[-1], run_c123.DEFAULT_SOURCES[-1])   # MUC giữ nguyên
        self.assertEqual(pipe.DEFAULT_ROOT, run_c123.DEFAULT_SOURCES[0].rsplit("/", 1)[0])

    def test_worker_cmd_and_smoke_dir(self):
        a = SimpleNamespace(methods=["convex_l2"], fusion_config=Path("/r/pipeline_nodepth.yml"), smoke=True,
                            extra=[], out_name="{seq}_convex_nodepth_ext")
        cmd = pipe.worker_cmd(a, "configs/s.yml", "m.json", "o", 0, 2)
        self.assertEqual(cmd[cmd.index("--config") + 1], "/r/pipeline_nodepth.yml")
        self.assertEqual(pipe.run_stages(a, "s", Path("/r"))[0][1], Path("/r/s_smoke_nodepth"))
        a.fusion_config = None
        self.assertNotIn("--config", pipe.worker_cmd(a, "configs/s.yml", "m.json", "o", 0, 2))
        self.assertEqual(pipe.run_stages(a, "s", Path("/r"))[0][1], Path("/r/s_smoke"))


class MainTests(unittest.TestCase):
    def run_main(self, *extra, root=None):
        with tempfile.TemporaryDirectory() as t:
            src = Path(t) / "combined.yml"
            src.write_text(combined_segments(), encoding="utf-8")
            buf = io.StringIO()
            args = ["--segments", str(src), "--seq", "zz1*", "--dry-run", *extra]
            with contextlib.redirect_stdout(buf):
                pipe.main(args + ["--root", root or str(Path(t) / "out_nodepth")])
            return buf.getvalue(), list(Path(t).rglob("*"))

    def test_dry_run_plan(self):
        out, files = self.run_main("--disable-depth-flag", "--no-report")
        self.assertEqual([f.name for f in files], ["combined.yml"])   # --dry-run: không ghi config, không thư mục
        self.assertIn("depth_outlier_weight 0.05 -> 1.0", out)
        self.assertIn("bỏ convex_l2@depth_outlier_weight=1.0", out)
        self.assertIn("zz1_test_convex_nodepth_ext (4 phương pháp)", out)
        n_abl = len(pipe.ABLATION_METHODS) - 1
        self.assertIn(f"zz1_test_abl_nodepth_ext ({n_abl} phương pháp)", out)
        self.assertIn(f"zz1_test_sens_nodepth_ext ({len(pipe.SENSITIVITY_METHODS)} phương pháp)", out)
        self.assertNotIn("_abl_ext", out)
        self.assertNotIn("depth_outlier_weight=1.0 ", out.split("bỏ convex_l2@depth_outlier_weight=1.0")[1])
        self.assertIn("run_c123.py --disable-depth-flag", out)
        self.assertFalse((ROOT / "configs" / "zz1_test.yml").exists())

    def test_refuses_shared_root_and_muc(self):
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.run_main("--disable-depth-flag", "--no-report", root=pipe.DEFAULT_ROOT)
        with self.assertRaises(SystemExit), contextlib.redirect_stderr(io.StringIO()):
            self.run_main("--disable-depth-flag", "--no-report", "--methods", "muc")

    def test_default_root(self):
        nd = ROOT / pipe.NODEPTH_ROOT
        existed = nd.exists()
        with tempfile.TemporaryDirectory() as t:
            src = Path(t) / "combined.yml"
            src.write_text(combined_segments(), encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                pipe.main(["--segments", str(src), "--seq", "zz1*", "--dry-run", "--no-report",
                           "--disable-depth-flag"])
        self.assertIn(f"{pipe.NODEPTH_ROOT}/zz1_test_convex_nodepth_ext", buf.getvalue())
        self.assertIn(f"{pipe.NODEPTH_ROOT}/{pipe.NODEPTH_CONFIG} (--dry-run: chưa ghi)", buf.getvalue())
        self.assertEqual(nd.exists(), existed)

    def test_run_c123_defaults(self):
        with self.assertRaises(SystemExit) as cm:   # không có sequence nào: thông báo nêu nguồn gốc
            run_c123.main(["--disable-depth-flag", "--seq", "zz_none*", "--dry-run"])
        self.assertIn(run_c123.NODEPTH_SOURCES[0], str(cm.exception))
        seen = []

        def merge(seq, sources, out_dir, tol, dry):
            seen.append((sources, out_dir))
            return None, ["- bỏ"]

        buf = io.StringIO()
        with mock.patch.object(run_c123, "template_seqs", lambda tpl: ["zz"]), \
                mock.patch.object(run_c123, "merge_seq", merge), contextlib.redirect_stdout(buf), \
                contextlib.redirect_stderr(buf), self.assertRaises(SystemExit):
            run_c123.main(["--disable-depth-flag", "--dry-run"])
        self.assertEqual(seen[0][0], run_c123.NODEPTH_SOURCES)
        self.assertEqual(seen[0][1], run_c123.absolute(run_c123.NODEPTH_OUT))
        seen.clear()
        with mock.patch.object(run_c123, "template_seqs", lambda tpl: ["zz"]), \
                mock.patch.object(run_c123, "merge_seq", merge), contextlib.redirect_stdout(buf), \
                contextlib.redirect_stderr(buf), self.assertRaises(SystemExit):
            run_c123.main(["--dry-run"])
        self.assertEqual(seen[0][0], run_c123.DEFAULT_SOURCES)
        self.assertEqual(seen[0][1], run_c123.absolute(run_c123.DEFAULT_OUT))

if __name__ == "__main__":
    unittest.main()
