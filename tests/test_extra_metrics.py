"""extra_metrics.py: per-joint metrics, one CSV per method and camera pair, Drive upload, ablation arguments."""
import csv
import json
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

import extra_metrics as em
from drive_hook import DriveHook, HookError, folder_id, upload_dir
from evaluation_pipeline.executor import _compute_pa_mpjpe


class FakeWebApp:
    """Ops ping/folder/session of the wham_sheet web app plus the Drive upload endpoint, in memory. known: folder IDs it
    can open besides its own root; knows_parent=False: a deployment from before parent_id, which ignores it."""
    ROOT = "ROOT_FOLDER_ID_0123456789"

    def __init__(self, key="k", fail_puts=0, known=(), knows_parent=True):
        self.files, self.folders, self.calls, self.roots, self.fail_puts = {}, {}, [], [], fail_puts
        app = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def reply(self, code, obj):
                body = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                q = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                app.calls.append(q["op"])
                if q["key"] != key:
                    return self.reply(200, {"ok": False, "error": "sai key"})
                root = (knows_parent and q.get("parent_id")) or app.ROOT
                opens = root == app.ROOT or root in known
                if q["op"] == "ping":
                    return self.reply(200, {"ok": True, "output_folder": f"dest https://drive/folders/{root}" if opens
                                            else "LỖI: No item with the given ID"})
                if q["op"] == "folder":
                    app.roots.append(root)
                    fid = app.folders.setdefault(q["name"], f"F{len(app.folders)}")
                    return self.reply(200, {"ok": True, "folder_id": fid, "url": f"https://drive/{fid}"})
                name = (q["folder_id"], q["name"])
                old = app.files.get(name)
                if old is not None and len(old) == q["size"]:
                    return self.reply(200, {"ok": True, "exists": True, "file_id": "old"})
                app.pending = name
                self.reply(200, {"ok": True, "upload_url": f"{app.url}/up"})

            def do_PUT(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                if app.fail_puts:
                    app.fail_puts -= 1
                    return self.reply(500, {})
                app.files[app.pending] = body
                self.reply(200, {"id": f"id{len(app.files)}"})

        self.server = HTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def hook_file(self, d, key="k"):
        p = Path(d) / "hook.txt"
        p.write_text(f"# secret\nurl={self.url}\nkey={key}\n")
        return p

    def close(self):
        self.server.shutdown()
        self.server.server_close()


NAMES = em.COCO17
MASKS = ("masked", "unmasked")


def write_run(out, methods=("convex_l2", "convex_l2@use_prior=false"), persons=("aria01", "aria02"), frames=4, seed=0):
    """A finished run of one camera pair in both directions: results_w0.csv and per_frame/ as run writes them."""
    rng = np.random.default_rng(seed)
    out = Path(out)
    rows = []
    for person in persons:
        for master, slave in (("cam19", "cam20"), ("cam20", "cam19")):
            truth = rng.normal(size=(frames, 17, 3)) * 300
            mono = truth + rng.normal(size=truth.shape) * 90
            for method in methods:
                pred = {"posed": mono, "fused": truth + rng.normal(size=truth.shape) * 60}
                for mask in MASKS:
                    d = out / "per_frame" / f"seq_a1_{person}_{master}_{slave}_{em.safe_name(method)}_{mask}"
                    d.mkdir(parents=True)
                    mean, pa_rows = {}, []
                    with open(d / "ALIGNED_cam1.csv", "w", newline="") as f:
                        w = csv.writer(f)
                        w.writerow(["Frame", "module", "joint", "px", "py", "pz", "tx", "ty", "tz"])
                        for mod, P in pred.items():
                            errs = []
                            for fr in range(frames):
                                errs.append(np.linalg.norm(P[fr] - truth[fr], axis=1).mean())
                                for j, n in enumerate(NAMES):
                                    w.writerow([fr + 10, mod, n, *np.round(P[fr, j], 4), *np.round(truth[fr, j], 4)])
                            mean[mod] = np.mean(errs)
                    for fr in range(frames):
                        pa_rows.append([fr + 10] + [_compute_pa_mpjpe(dict(zip(NAMES, P[fr] / 1000)),
                                                                      dict(zip(NAMES, truth[fr] / 1000)), NAMES)[0]
                                                    for P in pred.values()])
                    pd.DataFrame(pa_rows, columns=["Frame", "posed_priority1_mm", "fused_priority1_mm"]).to_csv(
                        d / "PA-MPJPE_cam1.csv", index=False)
                    rows.append({"segment": "seq", "sequence": "001_mma5", "split": "a1", "person": person,
                                 "master": master, "slave": slave, "method": method, "mask": mask, "status": "ok",
                                 "frames": frames, "gt_frames": frames + 1, "mpjpe": mean["fused"],
                                 "mpjpe_mono": mean["posed"]})
    pd.DataFrame(rows).to_csv(out / "results_w0.csv", index=False)


class FrameMetricsTests(unittest.TestCase):
    def test_per_joint_and_per_limb(self):
        T = np.zeros((17, 3))
        T[:, 0] = np.arange(17) * 100.0
        P = T.copy()
        P[7] += [0, 200, 0]   # left_elbow off by 200 mm: its two limbs are wrong (half a limb is 50 / 100 mm)
        m = em.frame_metrics(P, T, NAMES)
        self.assertAlmostEqual(m["joints"]["left_elbow"]["MPJPE"], 200)
        self.assertEqual(m["joints"]["left_elbow"]["3DPCK@150"], 0)
        self.assertEqual(m["joints"]["left_elbow"]["AUC"], 0)
        self.assertEqual(m["joints"]["left_wrist"]["3DPCK@150"], 100)
        self.assertAlmostEqual(m["pck150"], 100 * 16 / 17)
        self.assertEqual(m["limbs"]["left_upper_arm"], 0)
        self.assertEqual(m["limbs"]["left_forearm"], 0)
        self.assertEqual(m["limbs"]["right_shin"], 100)
        self.assertAlmostEqual(m["pcp"], 100 * 6 / 8)

    def test_pa_per_joint_averages_to_the_repo_value(self):
        rng = np.random.default_rng(1)
        T = rng.normal(size=(17, 3)) * 300
        P = T + rng.normal(size=T.shape) * 50
        repo = _compute_pa_mpjpe(dict(zip(NAMES, P / 1000)), dict(zip(NAMES, T / 1000)), NAMES)[0]
        self.assertAlmostEqual(np.mean(list(em.pa_per_joint(P, T, NAMES).values())), repo, places=6)


class PairCsvTests(unittest.TestCase):
    def test_one_csv_per_method_and_pair_with_the_total_last(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "run a"
            write_run(out)
            with mock.patch("builtins.print"):
                em.score(out)
            folder = out / "metrics_run_a"
            files = sorted(p.name for p in folder.glob("*.csv"))
            self.assertEqual(len(files), 12)   # mono, convex_l2, variant x 2 directions x 2 masks
            self.assertIn("convex_l2_use_prior_false_001_mma5_cam19_cam20_masked.csv", files)
            self.assertIn("mono_001_mma5_cam20_cam19_unmasked.csv", files)
            t = pd.read_csv(folder / "convex_l2_001_mma5_cam19_cam20_masked.csv")
            body, last = t.iloc[:-1], t.iloc[-1]
            self.assertEqual(body.person.tolist(), ["aria01"] * 4 + ["aria02"] * 4)
            self.assertEqual((last.person, last.frame, last.frames), ("ALL", "ALL", 8))
            for c in ("MPJPE", "PA-MPJPE", "N-MPJPE", "3DPCK@150", "AUC", "PCP", "AUC:nose", "PCP:left_shin"):
                self.assertAlmostEqual(last[c], body[c].mean(), places=3)
            joints = [f"MPJPE:{j}" for j in NAMES]
            np.testing.assert_allclose(body[joints].mean(axis=1), body.MPJPE, atol=1e-3)
            np.testing.assert_allclose(body[[f"PA-MPJPE:{j}" for j in NAMES]].mean(axis=1), body["PA-MPJPE"], atol=1e-3)
            summary = pd.read_csv(out / "extra_metrics.csv")
            r = summary[(summary.person == "ALL") & (summary.master == "cam19") & (summary["mask"] == "masked")
                        & (summary.method == "convex_l2")].iloc[0]
            for c in em.METRICS:
                self.assertAlmostEqual(r[c], last[c], places=3)


class DriveTests(unittest.TestCase):
    def setUp(self):
        self.app = FakeWebApp()
        self.addCleanup(self.app.close)
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.d = Path(self.dir.name)

    def csvs(self, text="x"):
        f = self.d / "metrics_r"
        f.mkdir(exist_ok=True)
        (f / "a.csv").write_text(text)
        (f / "b.csv").write_text(text * 2)
        return f

    def test_uploads_then_deletes(self):
        f = self.csvs()
        where = upload_dir(DriveHook(self.app.hook_file(self.d)), f, "metrics_r", log=lambda *a: None)
        self.assertEqual(where, "https://drive/F0")
        self.assertEqual({k[1]: v for k, v in self.app.files.items()}, {"a.csv": b"x", "b.csv": b"xx"})
        self.assertFalse(f.exists())

    def test_resends_only_changed_files_and_keeps_with_keep(self):
        hook = DriveHook(self.app.hook_file(self.d))
        upload_dir(hook, self.csvs(), "metrics_r", log=lambda *a: None)
        f = self.csvs()
        (f / "b.csv").write_text("changed")
        upload_dir(hook, f, "metrics_r", keep=True, log=lambda *a: None)
        self.assertEqual(self.app.files[("F0", "b.csv")], b"changed")
        self.assertTrue((f / "a.csv").exists())

    def test_failure_keeps_what_was_not_sent(self):
        self.app.fail_puts = 99
        f = self.csvs()
        with mock.patch("drive_hook.time.sleep"), self.assertRaisesRegex(RuntimeError, "a.csv"):
            upload_dir(DriveHook(self.app.hook_file(self.d)), f, "metrics_r", log=lambda *a: None)
        self.assertTrue((f / "a.csv").exists() and (f / "b.csv").exists())
        self.app.fail_puts = 1   # one failed PUT is retried
        with mock.patch("drive_hook.time.sleep"):
            upload_dir(DriveHook(self.app.hook_file(self.d)), f, "metrics_r", log=lambda *a: None)
        self.assertFalse(f.exists())

    def test_web_app_error_is_not_retried(self):
        with self.assertRaisesRegex(HookError, "sai key"):
            upload_dir(DriveHook(self.app.hook_file(self.d, key="bad")), self.csvs(), "m", log=lambda *a: None)
        self.assertEqual(self.app.calls, ["folder"])
        with self.assertRaises(SystemExit):
            DriveHook(self.csvs() / "a.csv")   # no url= / key=

    def test_score_uploads_and_deletes_only_the_csv_folder(self):
        out = self.d / "run1"
        write_run(out, methods=("convex_l2",))
        with mock.patch("builtins.print"):
            em.score(out, drive_hook=self.app.hook_file(self.d))
        self.assertEqual(len(self.app.files), 8)
        self.assertEqual(set(k[0] for k in self.app.files), {self.app.folders["metrics_run1"]})
        self.assertFalse((out / "metrics_run1").exists())
        self.assertTrue((out / "extra_metrics.csv").exists() and any((out / "per_frame").iterdir()))


class DestinationFolderTests(unittest.TestCase):
    ID = "1AbCdEfGhIjKlMnOpQrStUvWxYz"

    def app(self, **kw):
        app = FakeWebApp(**kw)
        self.addCleanup(app.close)
        return app

    def test_id_or_link(self):
        for text in (self.ID, f"https://drive.google.com/drive/folders/{self.ID}?usp=sharing",
                     f"https://drive.google.com/drive/u/1/folders/{self.ID}", f"https://drive.google.com/open?id={self.ID}"):
            self.assertEqual(folder_id(text), self.ID)
        for text in ("metrics", "https://example.com/x"):
            with self.assertRaises(SystemExit):
                folder_id(text)

    def test_score_puts_the_csv_folder_in_the_given_folder(self):
        app = self.app(known=(self.ID,))
        with tempfile.TemporaryDirectory() as d, mock.patch("builtins.print"):
            write_run(Path(d) / "r", methods=("convex_l2",))
            em.score(*em._score_args([f"{d}/r", "--drive-hook", str(app.hook_file(d)), "--drive-folder-id", self.ID], "score"))
        self.assertEqual((app.roots, list(app.folders), len(app.files)), ([self.ID], ["metrics_r"], 8))

    def test_nothing_is_created_when_the_folder_cannot_be_used(self):
        with tempfile.TemporaryDirectory() as d:
            for app, why in ((self.app(), "không mở được"), (self.app(knows_parent=False), "bản cũ")):
                with self.assertRaisesRegex(SystemExit, why), mock.patch.object(em, "run") as run:
                    em.run_cli(["--brute", "b.yml", "--out", f"{d}/o", "--drive-hook", str(app.hook_file(d)),
                                "--drive-folder-id", self.ID])
                run.assert_not_called()   # stops before the fusion
                self.assertEqual(app.calls, ["ping"])
            old = self.app(knows_parent=False)   # without --drive-folder-id an old deployment still works
            self.assertIn(old.ROOT, DriveHook(old.hook_file(d)).check())
            with self.assertRaisesRegex(SystemExit, "needs --drive-hook"):
                em.run_cli(["--brute", "b.yml", "--out", f"{d}/o", "--drive-folder-id", self.ID])


class RunArgumentTests(unittest.TestCase):
    def test_ablation_methods(self):
        got = em.add_methods(["convex_l2", "kineo"], ablation=True)
        self.assertEqual(got[:3], ["convex_l2", "kineo", "convex_l2@static_orientation=false"])
        self.assertIn("convex_l2@depth_outlier_weight=1.0", got)
        self.assertEqual(len(got), 2 + 8)
        # with the depth flag off (as in the paper): the 7 ablation rows and the 4 sensitivity rows of its table
        paper = em.add_methods(["convex_l2"], ablation=True, sensitivity=True, depth_flag_off=True)
        self.assertEqual(set(paper[1:]), {"convex_l2@" + v for v in (
            "use_prior=false", "conf_2d_power=0", "occluded_joint_weight=1.0", "static_orientation=false",
            "fk_project=false", "lambda_accel=0", "smooth_root=false",
            "lambda_accel=0.25", "lambda_accel=4", "lambda_ori_accel=1", "lambda_ori_accel=16")})
        off = em.add_methods([], ablation=True, sensitivity=True, depth_flag_off=True)
        self.assertEqual(off[0], "convex_l2")
        self.assertNotIn("convex_l2@depth_outlier_weight=1.0", off)
        self.assertIn("convex_l2@lambda_ori_accel=16", off)

    def test_run_passes_methods_and_scores_after(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(em, "run") as run, \
                mock.patch.object(em, "score") as score, mock.patch("builtins.print"):
            em.run_cli(["--brute", "b.yml", "--methods", "convex_l2", "--ablation", "--score", "--mask", "m.json",
                        "--split", "a1=aria01:cam19,cam20", "--out", f"{d}/o"])
            argv = run.call_args[0][0]
            i = argv.index("--methods")
            self.assertEqual(argv[i + 1:i + 3], ["convex_l2", "convex_l2@static_orientation=false"])
            self.assertIn("--keep-per-frame", argv)
            self.assertEqual(argv[argv.index("--mask") + 1], "m.json")
            self.assertEqual(argv[argv.index("--config") + 1], "configs/pipeline.yml")
            score.assert_called_once_with(f"{d}/o", None, None, None, False)

    def test_finished_units_without_the_new_methods_stop_the_run(self):
        with tempfile.TemporaryDirectory() as d:
            write_run(d, methods=("convex_l2",))
            em.check_finished_units(d, ["convex_l2"])
            with self.assertRaisesRegex(SystemExit, "4 finished unit.*use_prior=false.*--fresh"):
                em.check_finished_units(d, ["convex_l2", "convex_l2@use_prior=false"])


if __name__ == "__main__":
    unittest.main()
