"""extra_metrics.py: per-joint metrics, one CSV per method and camera pair, Drive upload, ablation arguments, and
pair_sweep.py: the pairs already on Drive are not run again."""
import csv
import json
import tempfile
import threading
import unittest
import zipfile
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

import numpy as np
import pandas as pd

import extra_metrics as em
import pair_sweep as ps
import run_method_comparison as rmc
from drive_hook import DriveHook, HookError, folder_id, upload_dir
from evaluation_pipeline.executor import _compute_pa_mpjpe


class FakeWebApp:
    """Ops ping/folder/session/done of the wham_sheet web app plus the Drive upload endpoint, in memory. known: folder
    IDs it can open besides its own root; knows_parent=False: a deployment from before parent_id, which ignores it;
    knows_done=False: one from before the done files. trashed: folder IDs deleted on Drive."""
    ROOT = "ROOT_FOLDER_ID_0123456789"

    def __init__(self, key="k", fail_puts=0, known=(), knows_parent=True, knows_done=True):
        self.files, self.folders, self.calls, self.roots, self.fail_puts = {}, {}, [], [], fail_puts
        self.done, self.trashed, self.pending = {}, set(), []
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
                if q["op"] == "done":
                    if not knows_done:
                        return self.reply(200, {"ok": False, "error": "op không hỗ trợ: done"})
                    lines = app.done.setdefault((root, q["name"]), [])
                    if "add" in q:
                        lines.append(q["add"])
                        return self.reply(200, {"ok": True})
                    return self.reply(200, {"ok": True, "lines": [
                        ln for ln in lines if json.loads(ln).get("folder") not in app.trashed]})
                name = (q["folder_id"], q["name"])
                old = app.files.get(name)
                if old is not None and len(old) == q["size"]:
                    return self.reply(200, {"ok": True, "exists": True, "file_id": "old"})
                app.pending.append(name)
                self.reply(200, {"ok": True, "upload_url": f"{app.url}/{len(app.pending) - 1}"})

            def do_PUT(self):
                body = self.rfile.read(int(self.headers["Content-Length"]))
                if app.fail_puts:
                    app.fail_puts -= 1
                    return self.reply(500, {})
                app.files[app.pending[int(self.path[1:])]] = body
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
META = {"config_sha": "abc", "ext": False, "mask": None, "mask_margin_mm": 10.0, "masked_only": False,
        "unmasked_only": False, "use_pair_modes": False, "commit": "c"}


def write_run(out, methods=("convex_l2", "convex_l2@use_prior=false"), persons=("aria01", "aria02"), frames=4, seed=0,
              face_shift=0.0):
    """A finished run of one camera pair in both directions: results_w0.csv and per_frame/ as run writes them."""
    rng = np.random.default_rng(seed)
    out = Path(out)
    rows = []
    for person in persons:
        for master, slave in (("cam19", "cam20"), ("cam20", "cam19")):
            truth = rng.normal(size=(frames, 17, 3)) * 300
            mono = truth + rng.normal(size=truth.shape) * 90
            for method in methods:
                pred = {"posed": mono.copy(), "fused": truth + rng.normal(size=truth.shape) * 60}
                for P in pred.values():
                    P[:, :5, 0] += face_shift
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
    (out / "run_meta.json").write_text(json.dumps({**META, "methods": list(methods)}))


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
            for c in ("MPJPE", "PA-MPJPE", "N-MPJPE", "3DPCK@150", "AUC", "PCP", "AUC:left_knee", "PCP:left_shin"):
                self.assertAlmostEqual(last[c], body[c].mean(), places=3)
            face = ("nose", "left_eye", "right_eye", "left_ear", "right_ear")
            self.assertEqual([c for c in t if c.split(":")[-1] in face], [])
            self.assertEqual([c for c in t if c.startswith("MPJPE:")], [f"MPJPE:{j}" for j in em.BODY12])
            joints = [f"MPJPE:{j}" for j in em.BODY12]
            np.testing.assert_allclose(body[joints].mean(axis=1), body.MPJPE, atol=1e-3)
            np.testing.assert_allclose(body[[f"PA-MPJPE:{j}" for j in em.BODY12]].mean(axis=1), body["PA-MPJPE"], atol=1e-3)
            summary = pd.read_csv(out / "extra_metrics.csv")
            r = summary[(summary.person == "ALL") & (summary.master == "cam19") & (summary["mask"] == "masked")
                        & (summary.method == "convex_l2")].iloc[0]
            for c in em.METRICS:
                self.assertAlmostEqual(r[c], last[c], places=3)


class NoFrameTests(unittest.TestCase):
    def test_a_person_without_a_frame_left_by_the_mask(self):
        """The evaluator writes status ok and no number; the other person of the pair is still scored."""
        with tempfile.TemporaryDirectory() as d, mock.patch("builtins.print"):
            out = Path(d) / "r"
            write_run(out, methods=("convex_l2",))
            t = pd.read_csv(out / "results_w0.csv")
            gone = (t.person == "aria02") & (t.master == "cam19") & (t["mask"] == "masked")
            self.assertEqual(gone.sum(), 1)
            t.loc[gone, "frames"] = 0
            t.loc[gone, ["mpjpe", "mpjpe_mono"]] = np.nan
            folder, = (out / "per_frame").glob("*_aria02_cam19_*_masked")
            for f in folder.glob("*.csv"):
                pd.read_csv(f).iloc[:0].to_csv(f, index=False)
            with self.assertRaises(AssertionError):   # results_w*.csv has a number, the frames are gone: still an error
                em.score(out)
            t.to_csv(out / "results_w0.csv", index=False)
            em.score(out)
            s = pd.read_csv(out / "extra_metrics.csv")
            s = s[(s.master == "cam19") & (s["mask"] == "masked")]
            self.assertEqual(set(s.person), {"aria01", "ALL"})
            self.assertEqual(set(s.frames), {4})


class FaceJointsTests(unittest.TestCase):
    def test_wrong_face_joints_change_nothing(self):
        """Nose, eyes and ears are read by no metric: not by the means, the PA alignment nor the N-MPJPE scale."""
        with tempfile.TemporaryDirectory() as d, mock.patch("builtins.print"):
            tables = []
            for name, shift in (("a", 0.0), ("b", 500.0)):
                out = Path(d) / name
                write_run(out, methods=("convex_l2",), face_shift=shift)
                em.score(out)
                tables.append(pd.read_csv(out / "extra_metrics.csv"))
            pd.testing.assert_frame_equal(*tables)
            repo = [pd.read_csv(Path(d) / n / "results_w0.csv").mpjpe.mean() for n in "ab"]
            self.assertGreater(repo[1], repo[0] + 50)   # the 17-joint score of the evaluator does change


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


class DonePairsTests(unittest.TestCase):
    """The done file on Drive: what is written after a run, and what the next run leaves out."""
    def setUp(self):
        self.app = FakeWebApp()
        self.addCleanup(self.app.close)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        self.hook = DriveHook(self.app.hook_file(self.d))
        p = mock.patch.object(ps, "meta_of_args", lambda a: META)
        p.start()
        self.addCleanup(p.stop)

    def units(self, persons=("aria01", "aria02"), cams=("cam19", "cam20", "cam21")):
        return [{"segment": "s", "sequence": "001_mma5", "split": "a", "person": p, "A": {"id": a}, "B": {"id": b}}
                for p in persons for a in cams for b in cams if a != b]

    def left(self, methods=("convex_l2",), **kw):
        a = mock.Mock(methods=list(methods), mask=None, mask_margin=10.0)
        left, done = ps.split_done(self.units(**kw), a, ps.done_lines(self.units(**kw), self.hook))
        self.assertEqual(len(left) + len(done), len(self.units(**kw)))
        return {(u["person"], u["A"]["id"], u["B"]["id"]) for u in left}

    def scored(self, name="r", **kw):
        write_run(self.d / name, **kw)
        with mock.patch("builtins.print"):
            em.score(self.d / name, drive_hook=self.app.hook_file(self.d))

    def test_pairs_sent_to_drive_are_left_out(self):
        self.assertEqual(len(self.left()), 12)
        self.scored(methods=("convex_l2", "convex_l2@use_prior=false"))
        left = self.left()
        self.assertEqual(len(left), 8)   # cam19 <-> cam20 of both persons is on Drive
        self.assertFalse(any({m, s} == {"cam19", "cam20"} for _, m, s in left))
        self.assertEqual(len(self.left(methods=("convex_l2@use_prior=false",))), 8)
        self.assertEqual(len(self.left(methods=("convex_l2", "naive"))), 12)   # a method is missing there
        with mock.patch.object(ps, "meta_of_args", lambda a: {**META, "config_sha": "other"}):
            self.assertEqual(len(self.left()), 12)   # other parameters: not the same results
        self.app.trashed.add(self.app.folders["metrics_r"])
        self.assertEqual(len(self.left()), 12)   # result folder deleted on Drive

    def test_a_pair_with_a_person_missing_is_run_with_every_person(self):
        self.scored(persons=("aria01",))
        self.assertEqual(len(self.left()), 12)
        self.assertEqual(len(self.left(persons=("aria01",))), 4)

    def test_absent_person_is_remembered_but_other_failures_are_not(self):
        out = self.d / "r"
        write_run(out, persons=("aria01",))
        t = pd.read_csv(out / "results_w0.csv")
        bad = t.iloc[:2].copy()
        bad["person"], bad["slave"] = "aria02", ["cam20", "cam21"]
        bad["status"] = ["error: ValueError: Cannot read person payload from x.pkl", "error: OSError: [Errno 122] quota"]
        pd.concat([t, bad]).to_csv(out / "results_w0.csv", index=False)
        self.assertEqual([u[:3] for u in ps.mark_done(out, self.hook)], [("aria02", "cam19", "cam21")])
        line = [json.loads(x) for x in self.app.done[(self.app.ROOT, "001_mma5")]]
        self.assertEqual({tuple(u) for ln in line for u in ln["units"]}, {
            ("aria01", "cam19", "cam20", "ok"), ("aria01", "cam20", "cam19", "ok"), ("aria02", "cam19", "cam20", "none")})
        self.assertNotIn(("aria02", "cam19", "cam20"), self.left())
        self.assertIn(("aria02", "cam19", "cam21"), self.left())

    def test_other_mask_warns(self):
        masks = []
        for i, margin in enumerate((-5.0, 40.0, -6.0)):
            masks.append(self.d / f"m{i}.json")
            masks[-1].write_text(json.dumps({"margins": {"wham_001_mma5_cam19": {"aria01": {"0": margin, "1": None}},
                                                         "wham_002_x_cam19": {"aria01": {"0": 40.0 + i}}}}))
        got = [ps.mask_digest([m], "001_mma5", 10.0) for m in masks]
        self.assertEqual(got[0], got[2])   # same frames left out
        self.assertNotEqual(got[0], got[1])
        self.scored()
        a, log = mock.Mock(methods=["convex_l2"], mask=[masks[1]], mask_margin=10.0), []
        ps.split_done(self.units(), a, ps.done_lines(self.units(), self.hook), log=log.append)
        self.assertIn("another identity mask", log[0])

    def cli(self, app, *args):
        """run_cli with the fusion replaced by a record of the units it would run."""
        ran = []

        def cmd_run(a):
            ran.extend(rmc.build_units(None, None, None, None))
        with mock.patch.object(rmc, "build_units", lambda *a: self.units()), mock.patch.object(rmc, "cmd_run", cmd_run), \
                mock.patch.object(em, "score") as score, mock.patch("builtins.print") as out:
            em.run_cli(["--brute", "b.yml", "--methods", "convex_l2", "--out", str(self.d / "new"),
                        "--drive-hook", str(app.hook_file(self.d)), *args])
        return len(ran), score.called, " ".join(str(c.args[0]) for c in out.call_args_list if c.args)

    def test_run_asks_drive_first(self):
        self.assertEqual(self.cli(self.app)[:2], (12, True))
        self.scored()
        n, scored, text = self.cli(self.app)
        self.assertEqual((n, scored), (8, True))
        self.assertIn("4 of 12 units: 001_mma5 cam19->cam20, 001_mma5 cam20->cam19", text)
        self.assertEqual(self.cli(self.app, "--redo")[0], 12)
        self.hook.done("001_mma5", add={"settings": ps.settings_key(META), "methods": ["convex_l2"], "folder": "",
                                        "units": [[u["person"], u["A"]["id"], u["B"]["id"], "ok"] for u in self.units()]})
        n, scored, text = self.cli(self.app)
        self.assertEqual((n, scored), (0, False))
        self.assertIn("nothing left to run", text)

    def test_old_web_app_still_works_without_memory(self):
        old = FakeWebApp(knows_done=False)
        self.addCleanup(old.close)
        n, scored, text = self.cli(old)
        self.assertEqual((n, scored), (12, True))
        self.assertIn("no pair is skipped", text)
        write_run(self.d / "r")
        with mock.patch("builtins.print"):
            em.score(self.d / "r", drive_hook=old.hook_file(self.d))
        self.assertEqual(len(old.files), 12)

    def test_patches_are_removed_after_every_run(self):
        import evaluation_pipeline.executor as ev
        before = ev._compute_mpjpe_fixed_rotation, ev.run_evaluation, rmc.build_units
        with mock.patch.object(rmc, "cmd_run", side_effect=RuntimeError):
            for _ in range(2):
                with self.assertRaises(RuntimeError):
                    em.run(["--brute", "b.yml"], self.hook)
        self.assertEqual(before, (ev._compute_mpjpe_fixed_rotation, ev.run_evaluation, rmc.build_units))


class SweepTests(unittest.TestCase):
    def setUp(self):
        self.app = FakeWebApp()
        self.addCleanup(self.app.close)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.d = Path(tmp.name)
        gt = self.d / "in" / "001_mma5" / "processed_data" / "poses3d"
        gt.mkdir(parents=True)
        cams = []
        for c in ("cam19", "cam20", "cam21", "cam22"):
            pkl = self.d / f"{c}.pkl"
            if c != "cam22":   # its file was never downloaded
                pkl.write_text("x")
            cams.append({"id": c, "pkl": str(pkl)})
        segs = {"segments": [{"name": f"001_mma5_{p}", "target_person": p, "ground_truth_dir": str(gt), "cameras": cams}
                             for p in ("aria01", "aria02")]}
        (self.d / "001_mma5.yml").write_text(json.dumps(segs))
        self.argv = ["--segments", str(self.d / "001_mma5.yml"), "--configs-dir", str(self.d), "--out",
                     str(self.d / "sw"), "--drive-hook", str(self.app.hook_file(self.d))]

    def sweep(self, *args, run_jobs=None):
        jobs = []
        with mock.patch.object(ps, "run_jobs", run_jobs or (lambda j, n, out: jobs.extend(j) or [])), \
                mock.patch("builtins.print") as out:
            ps.sweep([*self.argv, *args])
        return jobs, " ".join(str(c.args[0]) for c in out.call_args_list if c.args)

    def test_only_what_is_not_on_drive(self):
        with self.assertRaisesRegex(SystemExit, "--seq 001_mma5 --no-run"):
            self.sweep()   # no identity mask yet
        (self.d / "identity_mask_001_mma5.json").write_text("{}")
        jobs, text = self.sweep()
        self.assertEqual([j["name"] for j in jobs], ["001_mma5_cam19_cam20", "001_mma5_cam19_cam21",
                                                     "001_mma5_cam20_cam21"])
        self.assertIn("no GVHMR file for cam22", text)
        argv = jobs[0]["argv"]
        got = rmc.build_parser().parse_args(["run", *argv])
        self.assertEqual((got.split, got.segments), (["aria01=aria01:cam19,cam20", "aria02=aria02:cam19,cam20"],
                                                     ["001_mma5_aria01"]))
        meta = {**ps.meta_of_args(got), "methods": ["convex_l2"], "commit": "c"}
        out = self.d / "sw" / "001_mma5" / "cam19_cam20"
        write_run(out, methods=("convex_l2",))
        (out / "run_meta.json").write_text(json.dumps(meta))
        ps.mark_done(out, DriveHook(self.app.hook_file(self.d)))
        jobs, text = self.sweep()
        self.assertEqual(len(jobs), 2)
        self.assertIn("12 units (person, master, slave): 4 already on Drive, 8 to run in 2 camera pairs", text)
        self.assertEqual(len(self.sweep("--redo")[0]), 3)
        self.assertEqual(len(self.sweep("--ablation")[0]), 3)
        self.assertEqual(len(self.sweep("--dry-run")[0]), 0)
        with mock.patch("sys.stderr"), self.assertRaises(SystemExit):
            self.sweep("--split", "a=b:c,d")
        old = FakeWebApp(knows_done=False)
        self.addCleanup(old.close)
        self.argv[-1] = str(old.hook_file(self.d))
        with self.assertRaisesRegex(SystemExit, "bản cũ"):   # a sweep without memory would start over every time
            self.sweep("--redo")

    def job(self, name="001_mma5_cam19_cam20", **kw):
        return {"name": name, "out": str(self.d / "sw" / name), "methods": ["convex_l2"], "argv": [], "parent": None,
                "hook": str(self.app.hook_file(self.d)), "zip": True, "folder": "metrics_sw_001_mma5",
                "logs": str(self.d / "logs"), **kw}

    def test_one_pair_is_sent_recorded_and_cleaned(self):
        seen = []

        def run(argv, hook=None):
            seen.append(argv)
            if "--fresh" in argv or len(seen) == 1:
                write_run(argv[argv.index("--out") + 1], methods=("convex_l2",))
        with mock.patch.object(em, "run", run):
            self.app.fail_puts = 99
            with mock.patch("drive_hook.time.sleep"):
                r = ps.run_pair(self.job())
            self.assertIn("không tải được", r["error"])
            self.assertEqual(self.app.done, {})
            self.app.fail_puts = 0
            r = ps.run_pair(self.job())   # results are still here: sent, not computed again
            self.assertEqual((r["ok"], r["none"], r["error"]), (4, 0, ""))
            self.assertNotIn("--fresh", seen[1])
            out = Path(self.job()["out"])
            self.assertEqual(sorted(p.name for p in out.iterdir()), ["extra_metrics.csv", "results_w0.csv", "run_meta.json"])
            ps.run_pair(self.job(zip=False))   # asked again after the per-frame files are gone
            self.assertIn("--fresh", seen[2])
        (zipped,), csvs = [k for k in self.app.files if k[1].endswith(".zip")], \
            [k for k in self.app.files if k[1].endswith(".csv")]
        self.assertEqual((zipped[1], len(csvs)), ("001_mma5_cam19_cam20.zip", 8))
        (self.d / "z.zip").write_bytes(self.app.files[zipped])
        names = zipfile.ZipFile(self.d / "z.zip").namelist()
        self.assertEqual(len(names), 8 + 2)
        self.assertIn("convex_l2_001_mma5_cam19_cam20_masked.csv", names)
        self.assertEqual(len(self.app.done[(self.app.ROOT, "001_mma5")]), 2)

    def test_stops_when_every_pair_fails(self):
        jobs = [self.job(f"p{i}", hook=str(self.d / "gone.txt")) for i in range(12)]
        with mock.patch("builtins.print"), self.assertRaisesRegex(SystemExit, "5 camera pairs failed in a row"):
            ps.run_jobs(jobs, 2, self.d / "sw")   # real worker processes


if __name__ == "__main__":
    unittest.main()
