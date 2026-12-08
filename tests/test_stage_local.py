"""Network volume chậm: run_gvhmr_pipeline.py chép dữ liệu sequence sang ổ local (stage_inputs) và worker đọc từ đó
(run_method_comparison.py --path-map, --runs-root); worker chạy với TQDM_DISABLE=1. Không cần dữ liệu thật.

  venv311/bin/python -m unittest discover -s tests -p "test_stage_local.py"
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

import run_gvhmr_pipeline as pipe  # noqa: E402
import run_method_comparison as rmc  # noqa: E402


def quiet():
    return contextlib.redirect_stdout(io.StringIO())


def make_seq(base, name="001_x"):
    """Thư mục dữ liệu giả <base>/<name> (pkl, 2D, GT, COLMAP, video) + config trỏ vào đó."""
    d = base / name
    files = {"exo/cam01/w/wham_cam01.pkl": b"p1", "exo/cam01/w/keypoints_2d_p0.npz": b"k",
             "exo/cam01/images/cam01.mp4": b"v" * 50, "exo/cam01/raw.MP4": b"v", "processed_data/poses3d/00001.npy": b"g",
             "processed_data/poses3d/00002.npy": b"g", "colmap/workplace/images.txt": b"c"}
    for rel_, data in files.items():
        (d / rel_).parent.mkdir(parents=True, exist_ok=True)
        (d / rel_).write_bytes(data)
    cfg = base / f"{name}.yml"
    cfg.write_text(f'segments:\n  - name: {name}_aria01\n    ground_truth_dir_local: "{d}/processed_data/poses3d"\n'
                   f'    cameras:\n      - id: cam01\n        pkl_local: "{d}/exo/cam01/w/wham_cam01.pkl"\n',
                   encoding="utf-8")
    return d, str(cfg)


class RemapPathsTests(unittest.TestCase):
    def test_only_existing_local_copies_are_used(self):
        with tempfile.TemporaryDirectory() as t:
            new = Path(t) / "new"
            (new / "a").mkdir(parents=True)
            (new / "a" / "x.pkl").write_text("1")
            maps = [("/vol/seq", str(new))]
            cfg = {"segments": [{"pkl_local": "/vol/seq/a/x.pkl", "video_local": "/vol/seq/a/v.mp4",
                                 "gt": "/vol/seq", "other": "/vol/seq2/a/x.pkl", "pkl": "1AbCdriveid"}],
                   "n": 3, "lst": ["/vol/seq/a/x.pkl"]}
            got = rmc.remap_paths(cfg, maps)
            seg = got["segments"][0]
            self.assertEqual(seg["pkl_local"], str(new / "a" / "x.pkl"))
            self.assertEqual(seg["video_local"], "/vol/seq/a/v.mp4")   # không có bản local: giữ đường dẫn cũ
            self.assertEqual(seg["gt"], str(new))
            self.assertEqual(seg["other"], "/vol/seq2/a/x.pkl")        # /vol/seq2 không nằm dưới /vol/seq
            self.assertEqual(seg["pkl"], "1AbCdriveid")
            self.assertEqual(got["lst"], [str(new / "a" / "x.pkl")])
            self.assertEqual(got["n"], 3)

    def test_parse_path_maps(self):
        with tempfile.TemporaryDirectory() as t:
            self.assertEqual(rmc.parse_path_maps([f"/vol/seq/={t}/"]), [("/vol/seq", t)])
            self.assertEqual(rmc.parse_path_maps(None), [])
            for bad in ("/vol/seq", f"={t}", "/vol/seq=/khong/co/thu/muc/nay"):
                with self.assertRaises(SystemExit):
                    rmc.parse_path_maps([bad])


class StageInputsTests(unittest.TestCase):
    def ns(self, t, **kw):
        return SimpleNamespace(no_stage=False, runs_dir=str(Path(t) / "local" / "runs"), dry_run=False, staged={}, **kw)

    def test_copies_inputs_skips_videos_and_is_incremental(self):
        with tempfile.TemporaryDirectory() as t:
            src, cfg = make_seq(Path(t) / "vol")
            a = self.ns(t)
            with quiet():
                maps = pipe.stage_inputs(a, "001_x", cfg)
            dst = Path(t) / "local" / "stage" / "001_x"
            self.assertEqual(maps[0], f"{src}={dst}")
            got = sorted(str(p.relative_to(dst)) for p in dst.rglob("*") if p.is_file())
            self.assertEqual(got, ["colmap/workplace/images.txt", "exo/cam01/w/keypoints_2d_p0.npz",
                                   "exo/cam01/w/wham_cam01.pkl", "processed_data/poses3d/00001.npy",
                                   "processed_data/poses3d/00002.npy"])
            self.assertIs(pipe.stage_inputs(a, "001_x", cfg), maps)   # cùng lượt: dùng lại
            # lượt mới: chỉ chép tệp thiếu / đổi
            (src / "processed_data/poses3d/00002.npy").write_bytes(b"gg")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                pipe.stage_inputs(self.ns(t), "001_x", cfg)
            self.assertIn(" 1 tệp", buf.getvalue())
            self.assertEqual((dst / "processed_data/poses3d/00002.npy").read_bytes(), b"gg")
            # sequence khác: bản chép cũ bị xoá (ổ container nhỏ)
            _, cfg2 = make_seq(Path(t) / "vol", "002_y")
            with quiet():
                pipe.stage_inputs(self.ns(t), "002_y", cfg2)
            self.assertFalse(dst.exists())
            self.assertTrue((Path(t) / "local" / "stage" / "002_y").is_dir())

    def test_off_or_no_room_reads_the_volume(self):
        with tempfile.TemporaryDirectory() as t:
            _, cfg = make_seq(Path(t) / "vol")
            for kw in ({"no_stage": True}, {"dry_run": True}, {"runs_dir": ""}):
                a = self.ns(t)
                vars(a).update(kw)
                self.assertEqual(pipe.stage_inputs(a, "001_x", cfg), [])
            a = self.ns(t)
            with quiet(), mock.patch.object(pipe.shutil, "disk_usage", return_value=SimpleNamespace(free=10)):
                self.assertEqual(pipe.stage_inputs(a, "001_x", cfg), [])
            self.assertFalse((Path(t) / "local" / "stage" / "001_x").exists())

    def test_worker_cmd_and_env(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "out"
            out.mkdir()
            (Path(t) / "loc").mkdir()
            (out / "runs").symlink_to(Path(t) / "loc", target_is_directory=True)
            a = SimpleNamespace(methods=["convex_l2"], staged={"c.yml": ["/vol/s=/loc/s"]}, threads=1, ext=True)
            cmd = pipe.worker_cmd(a, "c.yml", "m.json", out, 0, 2)
            self.assertEqual(cmd[cmd.index("--path-map") + 1], "/vol/s=/loc/s")
            self.assertEqual(cmd[cmd.index("--runs-root") + 1], str(Path(t) / "loc"))
            a.staged = {}
            cmd = pipe.worker_cmd(a, "c.yml", "m.json", out, 0, 2)
            self.assertNotIn("--path-map", cmd)
            self.assertNotIn("--runs-root", cmd)   # chưa chép: giữ nguyên như trước
            with mock.patch.dict(os.environ, {"PYTHONUNBUFFERED": "1"}):
                env = pipe.worker_env(a)
            self.assertEqual(env["TQDM_DISABLE"], "1")
            self.assertNotIn("PYTHONUNBUFFERED", env)


class RunMetaTests(unittest.TestCase):
    """Mọi worker cùng ghi run_meta.json lúc khởi động: không worker nào được đọc thấy tệp rỗng (w0 chết vì
    JSONDecodeError trên RunPod 2026-12-08)."""

    def test_atomic_write_skips_unchanged(self):
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "run_meta.json"
            rmc.write_run_meta(p, {"a": 1}, 3)
            self.assertEqual(rmc.read_run_meta(p), {"a": 1})
            self.assertEqual([f.name for f in Path(t).iterdir()], ["run_meta.json"])   # không để lại tệp tạm
            mt = os.stat(p).st_mtime_ns
            rmc.write_run_meta(p, {"a": 1}, 4)
            self.assertEqual(os.stat(p).st_mtime_ns, mt)   # giống hệt: không ghi lại
            rmc.write_run_meta(p, {"a": 2}, 4)
            self.assertEqual(rmc.read_run_meta(p), {"a": 2})

    def test_readers_never_see_a_truncated_file(self):
        import threading
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "run_meta.json"
            rmc.write_run_meta(p, {"k": 0, "pad": "x" * 5000}, 0)
            stop, bad = threading.Event(), []

            def writer(w):
                i = 0
                while not stop.is_set():
                    i += 1
                    rmc.write_run_meta(p, {"k": i % 2, "pad": "x" * 5000}, w)

            ths = [threading.Thread(target=writer, args=(w,)) for w in range(4)]
            for th in ths:
                th.start()
            try:
                for _ in range(500):
                    try:
                        rmc.json.loads(p.read_text(encoding="utf-8"))   # đọc một lần, không thử lại
                    except ValueError as e:
                        bad.append(e)
            finally:
                stop.set()
                for th in ths:
                    th.join()
            self.assertEqual(bad, [])

    def test_results_csv_survives_a_kill_while_writing(self):
        with tempfile.TemporaryDirectory() as t:
            out = Path(t) / "results_w0.csv"
            rows = [{"segment": "s", "method": "naive", "status": "ok", "pa": 1.5}]
            rmc.save_rows(rows, out)
            before = out.read_bytes()

            def killed(self_df, path, **kw):   # worker bị giết khi đang ghi: tệp dở, không xong
                Path(path).write_text("segment,meth", encoding="utf-8")
                raise KeyboardInterrupt

            with mock.patch.object(rmc.pd.DataFrame, "to_csv", killed), self.assertRaises(KeyboardInterrupt):
                rmc.save_rows(rows + [{"segment": "s", "method": "adaptive_naive", "status": "ok", "pa": 2.0}], out)
            self.assertEqual(out.read_bytes(), before)   # bản trước còn nguyên
            self.assertEqual(rmc.pd.read_csv(out).to_dict("records"), rows)
            rmc.save_rows(rows * 2, out)   # lượt sau ghi đè tệp tạm sót lại
            self.assertEqual(len(rmc.pd.read_csv(out)), 2)
            self.assertFalse(list(Path(t).glob("results_w*.csv.tmp")))

    def test_read_retries_then_stops(self):
        import threading
        with tempfile.TemporaryDirectory() as t:
            p = Path(t) / "run_meta.json"
            p.write_text("", encoding="utf-8")   # người ghi kiểu cũ: vừa truncate, chưa ghi xong
            threading.Timer(0.2, lambda: p.write_text('{"x": 1}', encoding="utf-8")).start()
            self.assertEqual(rmc.read_run_meta(p, tries=50, wait=0.02), {"x": 1})
            p.write_text("", encoding="utf-8")
            with self.assertRaises(SystemExit):
                rmc.read_run_meta(p, tries=3, wait=0.01)


if __name__ == "__main__":
    unittest.main()
