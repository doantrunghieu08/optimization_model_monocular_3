"""Ổ đầy (OSError Errno 122 trên network volume RunPod) và --backup của run_gvhmr_pipeline.py: nhận ra lỗi ổ đầy
(không nhầm với Drive hết lượt tải), đặt / chuyển thư mục của sequence sang <backup>/OPT bằng symlink, chạy lại một
lần rồi dừng hẳn thay vì thử lại vô hạn. Không cần dữ liệu thật.

  venv311/bin/python -m unittest discover -s tests -p "test_disk_backup.py"
"""
import contextlib
import io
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

QUOTA = "OSError: [Errno 122] Disk quota exceeded"


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


class DiskFullDetection(unittest.TestCase):
    def test_disk_full_is_not_a_download_error(self):
        for s in (QUOTA, "[Errno 28] No space left on device", "error: OSError: [Errno 122] Disk quota exceeded: 'x'"):
            self.assertTrue(pipe.DISK_FULL.search(s), s)
        for s in ("The download quota for this file has been exceeded", "Too many users have viewed or downloaded",
                  "Cannot retrieve the public link of the file", "ConnectionError: timed out"):
            self.assertFalse(pipe.DISK_FULL.search(s), s)
        self.assertTrue(pipe.is_disk_full(OSError(122, "Disk quota exceeded")))
        self.assertTrue(pipe.is_disk_full(OSError(28, "No space left on device")))
        self.assertFalse(pipe.is_disk_full(OSError(2, "No such file or directory")))
        self.assertFalse(pipe.is_disk_full(ValueError("bad pkl")))

    def test_done_units_does_not_count_disk_full_errors(self):
        with tempfile.TemporaryDirectory() as t:
            (Path(t) / "results_w0.csv").write_text(
                "person,master,slave,status\n"
                "aria01,cam01,cam02,ok\n"
                f'aria01,cam01,cam03,"error: {QUOTA}"\n'
                "aria01,cam02,cam03,error: ValueError: no frames\n", encoding="utf-8")
            st = pipe.done_units(t)
        self.assertEqual(set(st), {("aria01", "cam01", "cam02"), ("aria01", "cam02", "cam03")})

    def test_disk_full_msg_reads_worker_tail_and_only_new_errors(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t)
            (out / "w3.log").write_text("x\n" * 50000 + "Traceback ...\n" + QUOTA + "\n", encoding="utf-8")
            self.assertIn("worker 3", pipe.disk_full_msg(out, [3], 0))
            old = f"{{'person': 'aria01'}}\n{QUOTA}\n"   # ổ đầy của lần chạy trước: không tính
            (out / "errors.log").write_text(old, encoding="utf-8")
            n = len(old.encode())
            self.assertIsNone(pipe.disk_full_msg(out, [], n))
            with open(out / "errors.log", "a", encoding="utf-8") as f:
                f.write("{'person': 'aria02'}\nTraceback\nOSError: [Errno 28] No space left on device\n")
            self.assertIn("errors.log", pipe.disk_full_msg(out, [], n))
            # worker chết không để lại lời nhắn (ổ đầy thì log cũng không ghi được): ghi thử 1 MB
            (out / "w5.log").write_text("", encoding="utf-8")
            with mock.patch.object(pipe, "probe_full", return_value=True):
                self.assertIn("ghi thử 1 MB", pipe.disk_full_msg(out, [5], out.joinpath("errors.log").stat().st_size))
            with mock.patch.object(pipe, "probe_full", return_value=False):
                self.assertIsNone(pipe.disk_full_msg(out, [5], out.joinpath("errors.log").stat().st_size))

    def test_probe_full(self):
        with tempfile.TemporaryDirectory() as t:
            self.assertFalse(pipe.probe_full(t))
            self.assertEqual(os.listdir(t), [])   # tệp thử đã xoá
            with mock.patch("builtins.open", side_effect=OSError(122, "Disk quota exceeded")):
                self.assertTrue(pipe.probe_full(t))
            with mock.patch("builtins.open", side_effect=PermissionError(13, "Permission denied")):
                self.assertFalse(pipe.probe_full(t))

    def test_log_falls_back_to_backup_file(self):
        with tempfile.TemporaryDirectory() as t:
            fb = Path(t) / "OPT" / "logs" / "pipeline.log"
            with mock.patch.object(pipe, "LOG_FALLBACK", fb), \
                    mock.patch("builtins.print", side_effect=OSError(122, "Disk quota exceeded")):
                pipe.log("ổ đầy rồi")   # không được làm sập lượt chạy
            self.assertIn("ổ đầy rồi", fb.read_text(encoding="utf-8"))


class BackupPlacement(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        t = Path(self.tmp.name)
        self.repo, self.vol = t / "repo", t / "workspace-4"
        self.repo.mkdir()
        self.vol.mkdir()
        self.patch = mock.patch.object(pipe, "ROOT", self.repo)
        self.patch.start()
        self.a = SimpleNamespace(backup_root=self.vol / "OPT", backup_on=True, relocate=set(), min_free_gb=0,
                                 data_dir=None, dry_run=False, methods=["muc"],
                                 muc_pred_dir=self.repo / "output_muc" / "predictions")

    def tearDown(self):
        self.patch.stop()
        self.tmp.cleanup()

    def test_new_dir_is_created_on_backup_and_linked(self):
        p = self.repo / "inputs" / "drive" / "001_grappling2"
        with quiet():
            msg = pipe.place_on_backup(self.a, p)
        t = self.vol / "OPT" / "inputs" / "drive" / "001_grappling2"
        self.assertIn(str(t), msg)
        self.assertTrue(p.is_symlink())
        self.assertEqual(p.resolve(), t.resolve())
        (p / "cam01.pkl").write_bytes(b"x")              # ghi qua chỗ cũ -> nằm bên backup
        self.assertTrue((t / "cam01.pkl").is_file())
        self.assertIsNone(pipe.place_on_backup(self.a, p))  # đã là symlink: không làm gì
        self.assertIsNone(pipe.place_on_backup(self.a, Path("/elsewhere/x")))   # ngoài repo

    def test_existing_dir_moves_only_when_asked(self):
        out = self.repo / "output_muc" / "method_comparison" / "001_grappling2_muc_ext"
        (out / "sub").mkdir(parents=True)
        (out / "results_w0.csv").write_text("a\n")
        (out / "sub" / "v.npz").write_bytes(b"1")
        (out / "video.mp4abc.part").write_bytes(b"half")   # gdown tải dở
        local = self.repo.parent / "root_runs" / "001"
        local.mkdir(parents=True)
        (out / "runs").symlink_to(local, target_is_directory=True)
        self.assertIsNone(pipe.place_on_backup(self.a, out, move=False))   # đang chạy ở ổ chính: giữ nguyên
        self.assertFalse(out.is_symlink())
        t = self.vol / "OPT" / out.relative_to(self.repo)
        t.mkdir(parents=True)
        (t / "results_w0.csv").write_text("old\n")   # sót từ lần trước: cất sang bên, không ghi đè
        with quiet():
            msg = pipe.place_on_backup(self.a, out, move=True)
        self.assertIn("chuyển", msg)
        self.assertIn("xoá 1 tệp tải dở", msg)
        self.assertTrue(out.is_symlink())
        self.assertEqual((out / "results_w0.csv").read_text(), "a\n")
        self.assertEqual([f.read_text() for f in t.glob("results_w0.csv.bak-*")], ["old\n"])
        self.assertEqual((out / "sub" / "v.npz").read_bytes(), b"1")
        self.assertFalse(list(t.glob("*.part")))
        self.assertTrue((t / "runs").is_symlink())             # symlink runs/ sang ổ local giữ nguyên
        self.assertEqual((t / "runs").resolve(), local.resolve())

    def test_dry_run_creates_nothing(self):
        self.a.dry_run = True
        p = self.repo / "inputs" / "drive" / "zz"
        self.assertIn("(--dry-run) tạo", pipe.place_on_backup(self.a, p))
        self.assertFalse(p.exists() or p.is_symlink())
        self.assertFalse((self.vol / "OPT").exists())

    def test_use_backup_places_every_dir_of_the_sequence(self):
        cfg = self.repo / "configs" / "zz.yml"
        cfg.parent.mkdir()
        gt = self.repo / "inputs" / "drive_gvhmr" / "zz" / "processed_data" / "poses3d"
        cfg.write_text(f'segments:\n  - ground_truth_dir_local: "{gt}"\n', encoding="utf-8")
        root = self.repo / "output_muc" / "method_comparison"
        stages = [(None, root / "zz_muc_ext", None)]
        self.a.backup_on = False
        self.a.min_free_gb = 1e12     # statvfs: ổ chính "còn ít hơn" -> bật backup từ đây
        with quiet():
            pipe.use_backup(self.a, "zz", "configs/zz.yml", stages, root / "logs_pipeline" / "zz")
        self.assertTrue(self.a.backup_on)
        for p in (self.repo / "inputs" / "drive" / "zz", self.repo / "inputs" / "drive_gvhmr" / "zz",
                  root / "zz_muc_ext", root / "logs_pipeline" / "zz", self.repo / "output_muc" / "predictions" / "zz"):
            self.assertTrue(p.is_symlink(), p)
            self.assertEqual(p.resolve(), (self.vol / "OPT" / p.relative_to(self.repo)).resolve())
        # dữ liệu đã có sẵn trên ổ chính (pkl đã tải): thư mục dữ liệu giữ nguyên, nhưng thư mục video MUC của từng
        # camera sang backup, kể cả video còn sót
        real = self.repo / "inputs" / "drive" / "xx"
        (real / "exo" / "cam01" / "images").mkdir(parents=True)
        (real / "exo" / "cam01" / "images" / "old.mp4").write_bytes(b"v")
        (real / "exo" / "cam01" / "gvhmr.pkl").write_bytes(b"p")
        cfg2 = self.repo / "configs" / "xx.yml"
        cfg2.write_text(f'segments:\n  - ground_truth_dir_local: "{real}/processed_data/poses3d"\n    cameras:\n'
                        "      - {id: cam01}\n      - {id: cam02}\n", encoding="utf-8")
        with quiet():
            pipe.use_backup(self.a, "xx", "configs/xx.yml", [(None, root / "xx_muc_ext", None)], root / "l" / "xx")
        self.assertFalse(real.is_symlink())
        self.assertEqual((real / "exo" / "cam01" / "gvhmr.pkl").read_bytes(), b"p")
        for cam in ("cam01", "cam02"):
            img = real / "exo" / cam / "images"
            self.assertTrue(img.is_symlink(), img)
            self.assertEqual(img.resolve(), (self.vol / "OPT" / img.relative_to(self.repo)).resolve())
        self.assertEqual((self.vol / "OPT" / "inputs/drive/xx/exo/cam01/images/old.mp4").read_bytes(), b"v")
        # ổ chính còn chỗ và chưa bật: không đụng gì
        self.a.backup_on, self.a.min_free_gb = False, 0
        with quiet():
            pipe.use_backup(self.a, "yy", "configs/zz.yml", [(None, root / "yy_muc_ext", None)], root / "l" / "yy")
        self.assertFalse((root / "yy_muc_ext").exists())

    def test_run_c123_explains_dangling_backup_link(self):
        d = self.repo / "output_gvhmr" / "method_comparison"
        d.mkdir(parents=True)
        (d / "zz_convex_ext").symlink_to(self.vol / "gone", target_is_directory=True)
        with mock.patch.object(run_c123, "ROOT", self.repo):
            res, why = run_c123.merge_seq("zz", [str(d / "{seq}_convex_ext")], self.repo / "all", 1e-3, True)
        self.assertIsNone(res)
        self.assertIn("volume --backup chưa gắn", why[0])


class MainLoop(unittest.TestCase):
    """run_one giả: kiểm tra main() chuyển sang backup rồi chạy lại MỘT lần, sau đó dừng hẳn (không lặp vô hạn)."""

    def run_main(self, script, extra):
        calls = []

        def fake(a, spec, root, n_auto, mem, ran, summary):
            calls.append((spec, spec in a.relocate, a.backup_on))
            r = script[spec].pop(0)
            if isinstance(r, Exception):
                raise r
            return r

        buf = io.StringIO()
        with tempfile.TemporaryDirectory() as t, mock.patch.object(pipe, "run_one", side_effect=fake), \
                mock.patch.object(pipe, "LOG_FALLBACK", None), contextlib.redirect_stdout(buf), \
                contextlib.redirect_stderr(io.StringIO()):
            argv = ["--seq", *script, "--no-report", "--root", str(Path(t) / "out")]
            argv += [x.replace("{tmp}", t) for x in extra]
            try:
                pipe.main(argv)
                code = 0
            except SystemExit as ex:
                code = ex.code
        return calls, buf.getvalue(), code

    def test_relocate_once_then_stop(self):
        script = {"A": ["diskfull", "ran"], "B": ["diskfull", "diskfull"], "C": ["ran"]}
        calls, out, code = self.run_main(script, ["--backup", "{tmp}", "--min-free-gb", "0"])
        self.assertEqual(calls, [("A", False, False), ("A", True, True),   # chuyển A sang backup, chạy lại
                                 ("B", False, True), ("B", True, True)])   # B vẫn đầy -> dừng, C không chạy
        self.assertIn("chuyển thư mục của A sang", out)
        self.assertIn("vẫn đầy sau khi đã chuyển sang backup", out)
        self.assertIn("chưa chạy vì ổ đầy: C", out)
        self.assertEqual(code, 1)

    def test_without_backup_stops_at_first_disk_full(self):
        script = {"A": [OSError(122, "Disk quota exceeded")], "B": ["ran"]}
        calls, out, code = self.run_main(script, [])
        self.assertEqual([c[0] for c in calls], ["A"])
        self.assertIn("ổ đầy ở A", out)
        self.assertIn("không có --backup", out)
        self.assertIn("chưa chạy vì ổ đầy: B", out)
        self.assertEqual(code, 1)

    def test_backup_always_and_bad_backup_dir(self):
        calls, out, _ = self.run_main({"A": ["ran"]}, ["--backup", "{tmp}", "--backup-always"])
        self.assertEqual(calls, [("A", False, True)])
        self.assertIn("bật ngay, --backup-always", out)
        with self.assertRaises(SystemExit) as cm, quiet():
            pipe.main(["--seq", "A", "--no-report", "--backup", "/no/such/volume"])
        self.assertIn("không có thư mục này", str(cm.exception.code))
        with self.assertRaises(SystemExit) as cm, quiet():
            pipe.main(["--seq", "A", "--no-report", "--backup", str(ROOT / "configs")])
        self.assertIn("NGOÀI repo", str(cm.exception.code))


class DriveDownloadCleanup(unittest.TestCase):
    def test_partial_download_is_removed_on_failure(self):
        from preprocessing_data import label_persons as lp
        with tempfile.TemporaryDirectory() as t:
            keep = Path(t) / "other.mp4xyz.part"   # tải dở của lần khác: không đụng
            keep.write_bytes(b"k")

            def broken(id, output, quiet):
                Path(output, "harmony4D_cam01.mp4abc.part").write_bytes(b"half")
                raise OSError(122, "Disk quota exceeded")

            with mock.patch("gdown.download", side_effect=broken), quiet():
                with self.assertRaises(OSError):
                    lp.download_drive_file("x" * 33, t, "cam01 video")
            self.assertEqual(sorted(p.name for p in Path(t).iterdir()), ["other.mp4xyz.part"])


if __name__ == "__main__":
    unittest.main()
