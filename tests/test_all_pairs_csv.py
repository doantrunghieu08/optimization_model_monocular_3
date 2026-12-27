"""all_pairs_csv.join_csvs: one CSV per method and Master, readable by colab_fusion_metrics.ipynb."""
import json
import shutil
import sys
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest import mock
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import extra_metrics as em  # noqa: E402
import all_pairs_csv as ap  # noqa: E402
from drive_hook import HookError  # noqa: E402
from all_pairs_csv import join_csvs  # noqa: E402


def frames(master, slave, method, errors):
    return pd.DataFrame([{"sequence": "s", "master": master, "slave": slave, "mask": "masked", "method": method,
                          "person": "aria01", "slave_track": "p0", "frame": i, **{m: e for m in em.METRICS},
                          **{f"{m}:left_knee": e for m in em.JOINT_METRICS}} for i, e in enumerate(errors)])


class JoinTests(unittest.TestCase):
    def test_slaves_of_a_master_share_one_file_and_all_is_the_mean_of_its_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            dirs = []
            for a, b, err in (("cam01", "cam02", [10.0, 20.0]), ("cam01", "cam03", [60.0])):
                d = Path(tmp, f"{a}_{b}")
                full = pd.concat([frames(a, b, m, err) for m in (em.MONO, "muc")] + [frames(b, a, "muc", err)])
                em.write_pair_csvs(full, em.csv_folder(d))
                dirs.append(d)
            files = join_csvs(dirs + [Path(tmp, "pair_without_tracks")], Path(tmp, "csv"))
            self.assertEqual([f.name for f in files], [f"{n}_all_masked.csv" for n in (
                "mono_s_cam01", "muc_s_cam01", "muc_s_cam02", "muc_s_cam03")])
            t = pd.read_csv(files[1], dtype={"frame": str})
            rows, total = t[t.person != "ALL"], t[t.person == "ALL"]
            self.assertEqual((len(rows), len(total), int(total.frames.iloc[0])), (3, 1, 3))
            self.assertAlmostEqual(total.MPJPE.iloc[0], 30.0)   # over frames, not the mean of the pairs' means
            self.assertAlmostEqual(total["MPJPE:left_knee"].iloc[0], 30.0)
            self.assertEqual(set(rows.slave), {"cam02", "cam03"})


class SummaryTests(unittest.TestCase):
    """A unit where Kineo failed keeps its other methods, but the means only use units every method has."""
    def pair(self, root, name, kineo):
        d = Path(root, name)
        d.mkdir(parents=True)
        base = {"sequence": "s", "person": "aria01", "master": "cam01", "slave": name, "frames": 10}
        rows, res = [], []
        for method, err in ((em.MONO, 50.0), ("convex_l2", 40.0), ("kineo", kineo)):
            if err is None:
                res.append({**base, "method": method, "status": "error: FileNotFoundError: no Kineo result"})
                continue
            rows += [{**base, "person": p, "method": method, "mask": "masked", **{m: err for m in em.METRICS},
                      "coverage%": 0.0} for p in ("aria01", "ALL")]
            if method != em.MONO:
                res.append({**base, "method": method, "mask": "masked", "status": "ok"})
        pd.DataFrame(rows).to_csv(d / "extra_metrics.csv", index=False)
        pd.DataFrame(res).to_csv(d / "results_w0.csv", index=False)
        return d

    def test_lost_units(self):
        with tempfile.TemporaryDirectory() as tmp:
            dirs = [self.pair(tmp, "cam02", 65.0), self.pair(tmp, "cam03", 45.0), self.pair(tmp, "cam04", None)]
            u = ap.unit_rows(dirs + [Path(tmp, "nothing_scored")])
            self.assertEqual(len(u), 9)
            self.assertEqual(u.error.notna().sum(), 1)
            t = ap.total_table(u).query("sequence == 'ALL'").set_index("method")
            self.assertEqual(list(t.units), [2, 2, 2])
            self.assertEqual(t.lost.to_dict(), {em.MONO: 0, "convex_l2": 0, "kineo": 1})
            self.assertAlmostEqual(t.MPJPE["kineo"], 55.0)
            self.assertAlmostEqual(t["MPJPE worse than mono %"]["kineo"], 50.0)
            self.assertAlmostEqual(t["MPJPE >10 mm worse %"]["kineo"], 50.0)

    def test_total_over_sequences_and_when_kineo_never_worked(self):
        with tempfile.TemporaryDirectory() as tmp:
            for seq, k in (("001_a", 45.0), ("002_b", None)):
                d = Path(tmp, seq)
                ap.unit_rows([self.pair(d, "cam02", k)]).assign(sequence=seq).to_csv(d / ap.UNITS, index=False)
            for _ in range(2):   # its own output folder is not read as a sequence
                ap.main(["total", tmp])
                t = pd.read_csv(Path(tmp, "tong_hop", "tong_hop.csv"))
                self.assertEqual(list(t.sequence.unique()), ["001_a", "002_b", "ALL"])
                self.assertEqual(int(t[(t.sequence == "ALL") & (t.method == "kineo")].lost.iloc[0]), 1)

    def test_a_pair_without_kineo_is_tried_again(self):
        with tempfile.TemporaryDirectory() as tmp:
            for lost, done in ((0, True), (1, False)):
                Path(tmp, ap.DONE).write_text(json.dumps({"settings": "x", "ok": 2, "none": 0, "lost": lost}))
                self.assertEqual(ap.is_done({"out": tmp, "settings": "x"}), done)


class FolderTests(unittest.TestCase):
    """--folders: a scored pair whose upload failed is only sent again; its CSV folder is gone once all is on Drive."""
    def job(self, tmp, **done):
        out = Path(tmp, "s_cam01_cam02_abl")
        folder = em.csv_folder(out)
        folder.mkdir(parents=True)
        (folder / "a.csv").write_text("x")
        (out / ap.DONE).write_text(json.dumps({"settings": "x", "ok": 4, "none": 0, "lost": 0, "sent": False, **done}))
        return {"name": "p", "out": str(out), "logs": str(Path(tmp, "logs")), "settings": "x", "hook": "h",
                "hook_folder": None, "summary": False, "argv": []}, folder

    def test_only_the_upload_is_repeated(self):
        with tempfile.TemporaryDirectory() as tmp:
            job, folder = self.job(tmp)
            with mock.patch.object(em, "run") as run:
                with mock.patch.object(em, "send_csvs", side_effect=HookError("quota")) as send:
                    self.assertIn("quota", ap.run_pair(job)["error"])
                self.assertEqual(send.call_count, 1)   # refused by the web app: no use trying again now
                self.assertFalse(ap.is_done(job))
                tries = [RuntimeError("network"), None]

                def sends(*_):
                    e = tries.pop(0)
                    if e:
                        raise e
                    shutil.rmtree(folder)
                with mock.patch.object(em, "send_csvs", side_effect=sends), mock.patch.object(ap.time, "sleep"):
                    self.assertEqual(ap.run_pair(job)["error"], "")
                run.assert_not_called()
            self.assertEqual(tries, [])
            self.assertTrue(ap.is_done(job))

    def sweep(self, tmp, error):
        """main --folders on 8 camera pairs that all end with this error. -> pairs tried, the message it stops with"""
        tried = []

        def run_pair(job):
            tried.append(job["name"])
            return {"ok": 4, "none": 0, "lost": 0, "error": error, "seconds": 0}

        class Pool(ThreadPoolExecutor):
            def __init__(self, n, mp_context):
                super().__init__(1)
        cfg, mask, pipeline = (Path(tmp, n) for n in ("s.yml", "mask.json", "pipeline.yml"))
        for f in (cfg, mask, pipeline):
            f.write_text("{}")
        units = [{"A": {"id": "cam01"}, "B": {"id": f"cam{i:02d}"}, "segment": "s_aria01", "person": "aria01"} for i in range(2, 10)]
        with mock.patch.object(ap, "sequence_files", return_value=[("s", cfg, mask)]), \
                mock.patch.object(ap, "units_with_data", return_value=units), mock.patch.object(ap, "run_pair", run_pair), \
                mock.patch.object(ap, "is_done", return_value=False), mock.patch.object(ap, "ProcessPoolExecutor", Pool), \
                mock.patch.object(ap, "as_completed", list), mock.patch("drive_hook.DriveHook"), \
                mock.patch.dict(ap.os.environ), mock.patch("builtins.print"), self.assertRaises(SystemExit) as stop:
            ap.main(["--seq", "s", "--methods", "convex_l2", "--folders", "abl", "--drive-hook", "h", "--keep-depth-flag",
                     "--config", str(pipeline), "--out", str(Path(tmp, "out"))])
        return tried, str(stop.exception), Path(tmp, "out", ap.UNITS).exists()

    def test_a_refusing_web_app_does_not_stop_the_scoring(self):
        with tempfile.TemporaryDirectory() as tmp:
            tried, message, table = self.sweep(tmp, "HookError: too many times for one day: urlfetch.")
            self.assertEqual((len(tried), table), (8, True))
            self.assertIn("8 camera pair(s) are scored but the web app refused", message)
        with tempfile.TemporaryDirectory() as tmp:
            _, message, table = self.sweep(tmp, "ValueError: broken install")
            self.assertIn("first 5 camera pairs all failed", message)
            self.assertFalse(table)

    def test_everything_sent_but_not_noted(self):
        with tempfile.TemporaryDirectory() as tmp:
            job, folder = self.job(tmp)
            shutil.rmtree(folder)
            with mock.patch.object(em, "send_csvs") as send:
                self.assertEqual(ap.run_pair(job)["error"], "")
            send.assert_not_called()
            self.assertTrue(ap.is_done(job))

    def test_a_pair_of_the_old_command_counts_only_with_12_joints(self):
        with tempfile.TemporaryDirectory() as tmp:
            job, folder = self.job(tmp)
            out = Path(job["out"])
            shutil.rmtree(folder)
            (out / ap.DONE).unlink()
            job.update(methods=["convex_l2"], units=1, argv=["--brute", "b.yml", "--methods", "convex_l2"])
            pd.DataFrame([{"method": "convex_l2"}]).to_csv(out / "extra_metrics.csv", index=False)
            pd.DataFrame([{"sequence": "s", "person": "aria01", "master": "cam01", "slave": "cam02", "method": "convex_l2",
                           "status": "ok"}]).to_csv(out / "results_w0.csv", index=False)
            (out / "run_meta.json").write_text(json.dumps({"methods": ["convex_l2"], "config_sha": "c"}))
            for right, joints, sha, want in ((9, 12, "c", True), (9, 17, "c", False), (9, 12, "other", False)):
                pd.DataFrame([{"3DPCK@150": round(100 * right / joints, 4)}]).to_csv(out / "extra_metrics_frames.csv", index=False)
                now = {"config_sha": sha}
                with mock.patch("pair_sweep.meta_of_args", return_value=now):
                    self.assertEqual(ap.is_done(job), want)


if __name__ == "__main__":
    unittest.main()
