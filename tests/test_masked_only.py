"""--masked-only (run_method_comparison.py run, run_gvhmr_pipeline.py): mỗi cặp chỉ chấm masked, bỏ lần chấm unmasked;
không resume thư mục đã chạy với lựa chọn khác. Chạy được không cần dữ liệu thật.

  venv311/bin/python -m unittest discover -s tests -p "test_masked_only.py"
"""
import contextlib
import importlib.util
import io
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import run_gvhmr_pipeline as pipe  # noqa: E402
import run_method_comparison as rmc  # noqa: E402


def combined_segments():
    """Tệp segments giả của test_segments_c123 (zz1_test: 2 camera, zz2_other: 1 camera)."""
    spec = importlib.util.spec_from_file_location("_seg_tests", ROOT / "tests" / "test_segments_c123.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.COMBINED


class ScoringTests(unittest.TestCase):
    def test_score_masks(self):
        m = {"path": ["m.json"], "margin_mm": 10.0}
        self.assertEqual(rmc.score_masks(m), [("masked", m), ("unmasked", None)])   # mặc định: như trước
        self.assertEqual(rmc.score_masks(m, masked_only=True), [("masked", m)])
        self.assertEqual(rmc.score_masks(None), [("unmasked", None)])               # không --mask: chỉ unmasked

    def test_masked_only_needs_mask(self):
        a = SimpleNamespace(masked_only=True, mask=None)
        with self.assertRaises(SystemExit) as e:
            rmc.cmd_run(a)
        self.assertIn("--masked-only needs --mask", str(e.exception))

    def test_resume_refuses_other_choice(self):
        rmc.check_mask_mode({}, False, "o")                       # thư mục cũ (không có khoá) = chấm cả hai
        rmc.check_mask_mode({"masked_only": True}, True, "o")
        for prev, now in (({}, True), ({"masked_only": False}, True), ({"masked_only": True}, False)):
            with self.assertRaises(SystemExit):
                rmc.check_mask_mode(prev, now, "o")

    def test_cli_flag(self):
        with tempfile.TemporaryDirectory() as t:
            argv = ["run_method_comparison.py", "run", "--brute", str(Path(t) / "none.yml"), "--masked-only"]
            old = sys.argv
            try:
                sys.argv = argv
                with self.assertRaises(SystemExit) as e:   # dừng ngay ở kiểm tra --mask, trước khi đọc --brute
                    rmc.main()
            finally:
                sys.argv = old
            self.assertIn("needs --mask", str(e.exception))


class PipelineTests(unittest.TestCase):
    def test_worker_cmd(self):
        a = SimpleNamespace(methods=["convex_l2"], fusion_config=None, masked_only=True)
        self.assertIn("--masked-only", pipe.worker_cmd(a, "configs/s.yml", "m.json", "o", 0, 2))
        a.masked_only = False
        self.assertNotIn("--masked-only", pipe.worker_cmd(a, "configs/s.yml", "m.json", "o", 0, 2))
        del a.masked_only   # namespace cũ (test khác, run_muc_compare) không có khoá
        self.assertNotIn("--masked-only", pipe.worker_cmd(a, "configs/s.yml", "m.json", "o", 0, 2))

    def test_conflict(self):
        self.assertIsNone(pipe.masked_only_conflict({}, False, "o"))
        self.assertIsNone(pipe.masked_only_conflict(None, False, "o"))
        self.assertIsNone(pipe.masked_only_conflict({"masked_only": True}, True, "o"))
        self.assertIn("--masked-only", pipe.masked_only_conflict({}, True, "o"))
        self.assertIn("chỉ chấm masked", pipe.masked_only_conflict({"masked_only": True}, False, "o"))

    def test_dry_run_plan_says_what_is_scored(self):
        with tempfile.TemporaryDirectory() as t:
            src = Path(t) / "combined.yml"
            src.write_text(combined_segments(), encoding="utf-8")
            for extra, want in ((["--masked-only"], "chấm: chỉ masked (--masked-only)"),
                                ([], "chấm: masked (chính) + unmasked")):
                buf = io.StringIO()
                with contextlib.redirect_stdout(buf):
                    pipe.main(["--segments", str(src), "--seq", "zz1*", "--dry-run", "--no-report",
                               "--root", str(Path(t) / "out"), *extra])
                self.assertIn(want, buf.getvalue())

    def test_smoke_resume_conflict_stops_before_workers(self):
        """run_stage: thư mục đã có cặp xong với pipeline.json chấm cả hai, lần này --masked-only -> DỪNG, không chạy."""
        import json
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "s_convex_ext"
            out.mkdir()
            (out / "results_w0.csv").write_text("person,master,slave,status\naria01,cam01,cam02,ok\n")
            (out / "pipeline.json").write_text(json.dumps({"n_workers": 1, "methods": ["convex_l2"]}))
            a = SimpleNamespace(methods=["convex_l2"], masked_only=True, workers=1, dry_run=False, smoke=False, runs_dir="",
                                no_run=False)
            logs, summary = [], []
            orig_log, orig_unit = pipe.log, pipe.smoke_unit
            pipe.log = lambda *m: logs.append(" ".join(map(str, m)))
            pipe.smoke_unit = lambda cfg: (None, 2, None)
            try:
                st = pipe.run_stage(a, "s", "c.yml", "m.json", out, Path(t), 1, 8.0, [], summary)
            finally:
                pipe.log, pipe.smoke_unit = orig_log, orig_unit
            self.assertEqual(st, "fail", logs)
            self.assertTrue(any("DỪNG" in ln and "--masked-only" in ln for ln in logs), logs)
            self.assertEqual(summary[-1][1], "khác --masked-only")

if __name__ == "__main__":
    unittest.main()
