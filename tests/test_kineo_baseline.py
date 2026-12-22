"""Method kineo: reading its pair files, and when a file may be used. Kineo itself is not run here."""
import copy
import json
import pickle
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import yaml

import extra_metrics
import kineo_baseline as kb
from fusion_pipeline.aotr_benchmark import evaluation_protocol, verify_aotr_execution
from fusion_pipeline.kineo import COCO17, fuse_kineo
from track_association import SlaveAssignment


def write_npz(path, n_frames=6, scale=2.0, tracks=(("p0", "p1"), ("p1", "p0")), cameras=("cam19", "cam20"),
              meta=None, zero=()):
    """Subject p at frame f, joint j sits at (p, f, j) in Kineo units. zero: (frame, subject, joint) not triangulated."""
    P = len(tracks[0])
    X = np.stack(np.meshgrid(np.arange(n_frames), np.arange(P), np.arange(17), indexing="ij"), -1).astype(np.float32)
    ref = X[..., [1, 0, 2]]
    world = ref + 1.0
    for f, p, j in zero:
        world[f, p, j] = 0
    extra = {kb.META_KEY: np.array(json.dumps(meta))} if meta else {}
    np.savez(path, frame_ids=np.arange(n_frames), scores=np.ones((n_frames, P, 17)), keypoints_3d_world=world,
             keypoints_3d_ref_cam_metric=scale * ref, metric_scale=np.float64(scale),
             camera_names=np.array(cameras), reference_camera=np.array(cameras[0]),
             subject_track_map=np.array(tracks), **extra)


def cfg_for(path, tracks=(("p1", "p0"),), frames=range(6), master="cam19", slave="cam20"):
    return {"pred_path": str(path), "expect_master": master, "expect_slave": slave, "revision": "abc",
            "expect_tracks": [{"master": m, "slave": s, "frames": list(frames)} for m, s in tracks]}


class FuseKineoTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.path = Path(self.dir.name) / "seq_cam19_cam20.npz"
        self.addCleanup(self.dir.cleanup)

    def test_person_frames_and_joints(self):
        write_npz(self.path)
        body, face, diag = fuse_kineo([4, 2], cfg_for(self.path))
        self.assertEqual(sorted(body[0]) + sorted(face[0]), sorted(COCO17[5:]) + sorted(COCO17[:5]))
        # subject 1 (Master track p1), frame 4, joint 13 = left_knee, times the metric scale
        self.assertEqual(body[0]["left_knee"], [2.0, 8.0, 26.0])
        self.assertEqual(face[1]["nose"], [2.0, 4.0, 0.0])
        self.assertEqual((diag["mode"], diag["frames"]), ("kineo", 2))

    def test_frame_seen_by_one_camera_is_missing(self):
        write_npz(self.path)   # Kineo wrote a point at frame 5, but the Slave's track stops at 4
        with self.assertRaisesRegex(RuntimeError, r"no Kineo 3D for 1 of 6 frames \(first: \[5\]\)"):
            fuse_kineo(range(6), cfg_for(self.path, frames=range(5)))

    def test_joint_not_triangulated_is_missing(self):
        write_npz(self.path, zero=[(3, 1, 7)])
        with self.assertRaisesRegex(RuntimeError, r"first: \[3\]"):
            fuse_kineo(range(6), cfg_for(self.path))
        fuse_kineo(range(6), cfg_for(self.path, tracks=(("p0", "p1"),)))   # the other person is complete

    def test_longer_track_first_then_the_other_fills(self):
        write_npz(self.path)
        cfg = cfg_for(self.path)
        cfg["expect_tracks"] = [{"master": "p1", "slave": "p0", "frames": [0, 1, 2]},
                                {"master": "p0", "slave": "p1", "frames": [2, 3]}]
        body, _, _ = fuse_kineo([2, 3], cfg)
        self.assertEqual([b["left_knee"][0] for b in body], [2.0, 0.0])   # subject 1, then subject 0

    def test_wrong_files_are_refused(self):
        write_npz(self.path)
        with self.assertRaisesRegex(ValueError, "reference cam19"):
            fuse_kineo([0], cfg_for(self.path, master="cam20", slave="cam19"))
        with self.assertRaisesRegex(ValueError, "same association file"):
            fuse_kineo([0], cfg_for(self.path, tracks=(("p1", "p1"),)))
        write_npz(self.path, scale=np.nan)
        with self.assertRaisesRegex(ValueError, "metric scale"):
            fuse_kineo([0], cfg_for(self.path))
        with self.assertRaises(FileNotFoundError):
            fuse_kineo([0], cfg_for(self.path.with_name("none.npz")))


class PairFileTests(unittest.TestCase):
    def test_settings_and_names(self):
        self.assertEqual(kb.pair_npz("d", "s", "cam1", "cam2", kb.settings_of(None)).name, "s_cam1_cam2.npz")
        self.assertEqual(kb.pair_npz("d", "s", "cam1", "cam2", kb.settings_of({"camera_init": False})).name,
                         "s_cam1_cam2__camera_init-False.npz")
        with self.assertRaisesRegex(ValueError, "unknown kineo setting"):
            kb.settings_of({"camera_int": False})
        with self.assertRaisesRegex(ValueError, "true or false"):
            kb.settings_of({"camera_init": 3})

    def test_focal_setting(self):
        cfg = kb.settings_of({"camera_init": False, "focal": 0.4})
        self.assertEqual(cfg, {"camera_init": False, "shared_intrinsics": True, "focal": 0.4})
        self.assertEqual(kb.pair_npz("d", "s", "cam1", "cam2", cfg).name, "s_cam1_cam2__camera_init-False__focal-0.4.npz")
        self.assertEqual(kb.settings_of({"focal": None}), kb.DEFAULTS)   # off: same settings and file as before
        with self.assertRaisesRegex(ValueError, "needs camera_init=false"):
            kb.settings_of({"focal": 0.4})
        for bad in (True, "0,4", 0, 1765):
            with self.assertRaisesRegex(ValueError, "share of the image diagonal"):
                kb.settings_of({"camera_init": False, "focal": bad})

    def test_fixed_focal_config(self):
        ba = {"_target_": "kineo.pipeline.stages.bundle_adjustment.BundleAdjustmentStage"}
        base = {"shared_intrinsics": True, "pipeline": {"seed": 19, "stages": {
            "gvhmr_keypoints_load": {"_target_": "x.GVHMRKeypointsLoadStage", "order": 5}, "rerun_export": None,
            "ba1": {**ba, "runtime_cfg": {"optimize_focal_length": False, "optimize_rotation": True}},
            "ba2": {**ba, "runtime_cfg": {"optimize_focal_length": True, "shared_intrinsics": "${shared_intrinsics}"}}}}}
        with tempfile.TemporaryDirectory() as d:
            src = Path(d) / "base.yaml"
            src.write_text(yaml.safe_dump(base))
            cfg = yaml.safe_load(kb.fixed_focal_config(src, d, [(3840, 2160), (2160, 3840)], 0.4).read_text())
            stages = cfg["pipeline"]["stages"]
            load = stages.pop("cameras_intrinsics")
            self.assertLess(load["order"], 5)   # before the stage that would guess the focal
            for name in ("ba1", "ba2"):
                self.assertFalse(stages[name]["runtime_cfg"].pop("optimize_focal_length"))
                base["pipeline"]["stages"][name]["runtime_cfg"].pop("optimize_focal_length")
            self.assertEqual(cfg, base)   # nothing else changed
            template = load["runtime_cfg"]["input_path_template"]
            with open(template.format(sequence_name="pair", annotation_key="cameras_intrinsics"), "rb") as f:
                views = pickle.load(f)["annotations"]
            self.assertEqual([v["view_id"] for v in views], ["view_0", "view_1"])
            self.assertEqual([v["resolution_hw"] for v in views], [[2160, 3840], [3840, 2160]])
            np.testing.assert_allclose(views[1]["K"], [[1762.32, 0, 1080], [0, 1762.32, 1920], [0, 0, 1]], atol=0.01)
            src.write_text(yaml.safe_dump({"pipeline": {"stages": {}}}))
            with self.assertRaisesRegex(RuntimeError, "focal cannot be fixed"):
                kb.fixed_focal_config(src, d, [(4, 4)], 0.4)

    def test_run_all_at_once_passes_the_focal(self):
        """KINEO_FOCAL adds one run of its own; the default Kineo call stays as it was."""
        text = (Path(kb.__file__).parent / "run_all_at_once.sh").read_text(encoding="utf-8")
        cap = text[text.index("KINEO_FOCAL=${"):text.index("\nloi=")] + "\nchuan_bi() { :; }\nchay() { echo \"$@\"; }\n" + \
            text[text.index("cap() {"):text.index("\ncap ")] + "\ncap s cam1 cam2\n"
        import os
        import shutil
        if not shutil.which("bash"):
            self.skipTest("no bash")
        for value, wanted in ((None, "0.4"), ("0.45", "0.45"), ("", None)):
            env = {k: v for k, v in os.environ.items() if k != "KINEO_FOCAL"}
            env.update({} if value is None else {"KINEO_FOCAL": value})
            lines = subprocess.run(["bash", "-c", cap], env=env, capture_output=True, text=True, check=True).stdout.splitlines()
            lines = [x for x in lines if "kineo" in x]
            self.assertEqual(lines[0], "s cam1 cam2 kineo --methods convex_l2 kineo --kineo-repo ../kineo-BK")
            self.assertEqual(lines[1:], [] if wanted is None else [
                f"s cam1 cam2 f{wanted}_kineo --methods convex_l2 kineo@camera_init=false,focal={wanted} "
                "--kineo-repo ../kineo-BK"])

    def test_outdated(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "a.npz"
            write_npz(p)
            self.assertIsNone(kb.outdated(p, {"cam19": "x"}, "c1"))   # made by hand: trusted
            write_npz(p, meta={"inputs_sha256": {"cam19": "x"}, "kineo_commit": "c1"})
            self.assertIsNone(kb.outdated(p, {"cam19": "x"}, "c1"))
            self.assertIsNone(kb.outdated(p, {"cam19": "x"}))
            self.assertIn("other GVHMR results", kb.outdated(p, {"cam19": "y"}))
            self.assertIn("checkout is at c2", kb.outdated(p, {"cam19": "x"}, "c2"))

    def test_method_cfg_takes_the_matched_tracks_longest_first(self):
        frames = {"m.pkl": {"p0": np.arange(5), "p1": np.arange(3, 13), "p2": np.arange(2)},
                  "s.pkl": {"a": np.arange(9), "b": np.arange(4)}}
        sa = SlaveAssignment("aria01", ["p0", "p1", "p2"], ["b", "a"], ["p2"], {})
        u = {"sequence": "s", "A": {"id": "cam1"}, "B": {"id": "cam2"}}
        with mock.patch.object(kb, "tracks_of", frames.get):
            cfg = kb.method_cfg({"camera_init": False}, "no_such_dir", u, "m.pkl", "s.pkl", sa)
        self.assertEqual([(t["master"], t["slave"], t["frames"]) for t in cfg["expect_tracks"]],
                         [("p1", "a", [3, 4, 5, 6, 7, 8]), ("p0", "b", [0, 1, 2, 3])])
        self.assertFalse(cfg["camera_init"])

    def test_missing_file_without_a_kineo_checkout_stops_before_fusion(self):
        u = {"sequence": "s", "A": {"id": "cam1"}, "B": {"id": "cam2"}}
        with tempfile.TemporaryDirectory() as d, mock.patch.object(kb, "inputs_sha", return_value={}):
            with self.assertRaisesRegex(SystemExit, r"s_cam1_cam2\.npz: missing"):
                kb.prepare_predictions(d, None, [u, u], [kb.DEFAULTS], None, lambda e: "x.pkl")
            with self.assertRaisesRegex(SystemExit, "not found there"):
                kb.prepare_predictions(d, d, [u], [kb.DEFAULTS], None, lambda e: "x.pkl")

    def test_failed_run_leaves_the_log_and_no_result(self):
        with tempfile.TemporaryDirectory() as d:
            pkl = Path(d) / "in" / "cam1.pkl"
            pkl.parent.mkdir()
            pkl.write_bytes(b"pkl")
            (pkl.parent / "keypoints_2d_p0.npz").write_bytes(b"npz")
            out = Path(d) / "pred" / "s_cam1_cam2.npz"
            cams = [("cam1", pkl, (64, 36)), ("cam2", pkl, (64, 36))]

            def fail(cmd, stdout, **kwargs):
                stdout.write("10%\r100%\nthe real reason\n")
                return mock.Mock(returncode=1)
            with mock.patch.object(kb, "tracks_of", return_value={"p0": np.arange(3)}), \
                    mock.patch.object(kb, "_pixi", return_value="pixi"), \
                    mock.patch.object(subprocess, "run", side_effect=fail) as run:
                with self.assertRaisesRegex(RuntimeError, r"(?s)exit code 1.*the real reason$"):
                    kb.run_kineo(d, out, "s", cams, kb.DEFAULTS, d, {}, "c1")
            cmd = run.call_args.args[0]
            self.assertIn("--gvhmr-camera-init", cmd)
            self.assertEqual([Path(c).name for c in cmd[-2:]], ["cam1.mp4", "cam2.mp4"])   # the Master first
            self.assertEqual([p.name for p in out.parent.iterdir()], ["s_cam1_cam2.log"])
            self.assertEqual(sorted(p.name for p in pkl.parent.iterdir()), ["cam1.pkl", "keypoints_2d_p0.npz"])


    def test_stops_only_when_kineo_failed_on_every_pair(self):
        u = {"sequence": "s", "A": {"id": "cam1", "image_size": [4, 4]}, "B": {"id": "cam2", "image_size": [4, 4]}}
        rev = {"sequence": "s", "A": u["B"], "B": u["A"]}
        stored = mock.Mock(path=Path("store/v1/cam1__cam2.json"))

        def run(repo, out, sequence, cams, *rest):
            if cams[0][0] in broken:
                raise RuntimeError("Kineo failed")

        with tempfile.TemporaryDirectory() as d, mock.patch.object(kb, "inputs_sha", return_value={}), \
                mock.patch("track_assoc.get_or_create", return_value=stored), mock.patch.object(kb, "run_kineo", run):
            (Path(d) / kb.KINEO_CONFIG).parent.mkdir(parents=True)
            (Path(d) / kb.KINEO_CONFIG).write_text("")
            args = (d, d, [u, rev], [kb.DEFAULTS], None, lambda e: "x.pkl", lambda *a, **k: None)
            broken = ("cam1",)
            kb.prepare_predictions(*args)
            broken = ("cam1", "cam2")
            with self.assertRaisesRegex(SystemExit, r"every pair \(2\)"):
                kb.prepare_predictions(*args)


class ProtocolTests(unittest.TestCase):
    CFG = {"fusion": {"method": "kineo", "aotr": {"enabled": True}, "kineo": {**kb.DEFAULTS, "revision": "c1"}},
           "inputs": {}, "evaluation": {}, "paths": {}}

    def test_protocol_ignores_the_pair_but_not_the_kineo_version(self):
        a, b, c = (copy.deepcopy(self.CFG) for _ in range(3))
        b["fusion"]["kineo"].update(pred_path="x", expect_tracks=[1])
        c["fusion"]["kineo"]["revision"] = "c2"
        self.assertEqual(evaluation_protocol(a), evaluation_protocol(b))
        self.assertNotEqual(evaluation_protocol(a), evaluation_protocol(c))

    def test_verify_needs_kineo_diagnostics(self):
        with tempfile.TemporaryDirectory() as d:
            cfg = copy.deepcopy(self.CFG)
            cfg["paths"]["fused_output_dir"] = d
            (Path(d) / "aotr_diagnostics.json").write_text(json.dumps({"mode": "kineo", "frames": 3}))
            with self.assertRaisesRegex(RuntimeError, "kineo diagnostics are missing"):
                verify_aotr_execution(cfg)
            (Path(d) / "kineo_diagnostics.json").write_text(json.dumps({"frames": 2}))
            with self.assertRaisesRegex(RuntimeError, "do not cover"):
                verify_aotr_execution(cfg)
            (Path(d) / "kineo_diagnostics.json").write_text(json.dumps({"frames": 3}))
            verify_aotr_execution(cfg)


class ScoreTests(unittest.TestCase):
    """extra_metrics.py score after units that failed, e.g. because Kineo did not run."""
    HEAD = "segment,split,person,master,slave,method,mask,status\n"

    def test_nothing_to_score_is_explained(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(SystemExit, "stopped before its first evaluation"):
                extra_metrics.score(d)
            # the per_frame folder of convex_l2, scored before kineo failed on the same unit
            left = Path(d) / "per_frame" / "s_a1_aria01_cam1_cam2_convex_l2_masked"
            left.mkdir(parents=True)
            (left / "ALIGNED_cam1.csv").write_text("")
            (Path(d) / "results_w0.csv").write_text(self.HEAD + "s,a1,aria01,cam1,cam2,,,error: no Kineo result\n")
            with mock.patch("builtins.print") as out, self.assertRaisesRegex(SystemExit, "every unit failed"):
                extra_metrics.score(d)
            self.assertIn("aria01 cam1->cam2: error: no Kineo result", out.call_args[0][0])


if __name__ == "__main__":
    unittest.main()
