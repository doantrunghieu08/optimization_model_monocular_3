"""MUC baseline: crop boxes, camera placement, video table, the precomputed fusion.method=muc hook.

The GPU part (muc_baseline/infer.py stage 1) is checked on the pod with --selftest; here only what runs
without CUDA. Tests that need local data or model files skip when those are absent.
"""
import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np
import yaml

from fusion_pipeline.aotr_benchmark import evaluation_protocol, report_csv_name, verify_aotr_execution
from fusion_pipeline.muc import fuse_muc
from muc_baseline import shared
from muc_baseline.shared import (camera_id, drive_id, fill_boxes, keypoint_boxes, muc_crop_boxes, pair_npz,
                                 process_bbox, read_video_table, real_camera_translation,
                                 PAIR_REVISION, crop_axis_rotation, full_camera_root, stale_results)

ROOT = Path(__file__).resolve().parents[1]
SMPLX_DIR = Path.home() / "Downloads" / "models"                       # .../smplx/SMPLX_NEUTRAL.npz
DEFTRAFO = Path.home() / "Downloads" / "model_transfer" / "smplx2smpl_deftrafo_setup.pkl"


def write_pair(path, frame_ids, names=("pelvis", "neck"), meta=None):
    T = len(frame_ids)
    joints = np.arange(T * len(names) * 3, dtype=np.float32).reshape(T, len(names), 3)
    face = np.ones((T, 5, 3), np.float32)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        np.savez(f, frame_ids=np.asarray(frame_ids), joints=joints, joint_names=np.array(names), face=face,
                 face_names=np.array(["nose", "right_eye", "left_eye", "right_ear", "left_ear"]),
                 meta=np.array(json.dumps(meta or {"person": "aria01", "master": "cam01", "slave": "cam02",
                                                   "model": "MUC(test)", "revision": "muc_pair_v1"})))
    return joints


class CropBoxTests(unittest.TestCase):
    def test_keypoint_box_matches_muc_get_bbox(self):
        kp = np.array([[[100, 200, 0.9], [300, 600, 0.8], [200, 400, 0.9], [250, 250, 0.9], [0, 0, 0.1]]], float)
        b = keypoint_boxes(kp)[0]
        # get_bbox: centre of min/max of valid joints, width and height x1.2
        np.testing.assert_allclose(b, [200 - 120, 400 - 240, 240, 480])
        self.assertTrue(np.isnan(keypoint_boxes(kp, conf_thr=0.85)[0]).all())   # < 4 confident joints

    def test_process_bbox_aspect_and_ratio(self):
        b = process_bbox(np.array([80.0, 160.0, 240.0, 480.0]), 3840, 2160)
        self.assertAlmostEqual(float(b[2] / b[3]), 384 / 512, places=5)
        self.assertAlmostEqual(float(b[3]), 479.0 * 1.25 * 0.833, places=2)   # sanitize: h - 1
        self.assertIsNone(process_bbox(np.array([5000.0, 10.0, 100.0, 100.0]), 3840, 2160))

    def test_crop_boxes_interpolate_missing_frames(self):
        kp = np.zeros((5, 17, 3))
        for t in (0, 4):
            kp[t, :, 0] = np.linspace(1000 + 10 * t, 1200 + 10 * t, 17)
            kp[t, :, 1] = np.linspace(500, 1100, 17)
            kp[t, :, 2] = 0.9
        boxes, own = muc_crop_boxes(kp, (3840, 2160))
        np.testing.assert_array_equal(own, [True, False, False, False, True])
        np.testing.assert_allclose(boxes[2], (boxes[0] + boxes[4]) / 2, rtol=1e-6)
        with self.assertRaises(ValueError):
            fill_boxes(np.full((3, 4), np.nan))


class CameraTests(unittest.TestCase):
    def test_translation_is_cam_trans_for_the_virtual_camera(self):
        box = np.array([[1000.0, 400.0, 576.0, 768.0]])
        s = box[0, 2] / 192
        K = np.array([[5000 * s, 0, box[0, 0] + 96 * s], [0, 5000 * s, box[0, 1] + 128 * s], [0, 0, 1]])
        pelvis, t = np.array([[0.01, -0.36, 0.02]]), np.array([[0.05, 0.2, 30.0]])
        np.testing.assert_allclose(real_camera_translation(pelvis, t, box, K), t, atol=1e-9)

    def test_anchor_keeps_pixel_and_image_scale_in_the_real_camera(self):
        box = np.array([[1500.0, 600.0, 450.0, 600.0]])
        K = np.array([[4405.8, 0, 1920.0], [0, 4405.8, 1080.0], [0, 0, 1]])
        pelvis, t = np.array([[0.0, -0.35, 0.01]]), np.array([[0.1, -0.05, 25.0]])
        T = real_camera_translation(pelvis, t, box, K)
        X = pelvis + T
        s = box[0, 2] / 192
        q = pelvis + t
        u_virtual = 5000 * s * q[0, :2] / q[0, 2] + box[0, :2] + np.array([96, 128]) * s
        u_real = K[0, 0] * X[0, :2] / X[0, 2] + K[:2, 2]
        np.testing.assert_allclose(u_real, u_virtual, atol=1e-6)
        # a 1 m segment at the anchor depth has the same length in pixels in both cameras
        self.assertAlmostEqual(K[0, 0] / X[0, 2], 5000 * s / q[0, 2], places=9)


class RootOrientationTests(unittest.TestCase):
    """MUC's root is relative to its crop camera; the evaluator needs it in the full camera."""
    K = np.array([[4405.8, 0, 1920.0], [0, 4405.8, 1080.0], [0, 0, 1]])

    def test_rotation_takes_the_optical_axis_to_the_crop_centre(self):
        box = np.array([[3000.0, 1400.0, 450.0, 600.0], [100.0, 50.0, 300.0, 400.0]])
        R = crop_axis_rotation(box, self.K)
        np.testing.assert_allclose(R @ R.transpose(0, 2, 1), np.tile(np.eye(3), (2, 1, 1)), atol=1e-12)
        np.testing.assert_allclose(np.linalg.det(R), 1.0)
        for r, b in zip(R, box):
            uvw = self.K @ r[:, 2]
            np.testing.assert_allclose(uvw[:2] / uvw[2], b[:2] + b[2:] / 2, atol=1e-6)
            axis = np.array([r[2, 1] - r[1, 2], r[0, 2] - r[2, 0], r[1, 0] - r[0, 1]])
            self.assertAlmostEqual(axis[2], 0.0)          # smallest rotation: no roll about the optical axis

    def test_centred_crop_keeps_the_root(self):
        box = np.array([[1920 - 225.0, 1080 - 300.0, 450.0, 600.0]])
        root = np.array([[3.0, 0.2, -0.1]])
        np.testing.assert_allclose(full_camera_root(root, box, self.K), root, atol=1e-9)

    def test_person_looks_the_same_in_the_crop_wherever_they_stand(self):
        """A body seen by the full camera, described in the crop camera, comes back with full_camera_root."""
        from scipy.spatial.transform import Rotation
        box = np.array([[3300.0, 1500.0, 450.0, 600.0]])
        true = Rotation.from_rotvec([[2.9, 0.4, 0.3]])
        in_crop = (Rotation.from_matrix(crop_axis_rotation(box, self.K)).inv() * true).as_rotvec()
        self.assertGreater(np.degrees((Rotation.from_rotvec(in_crop) * true.inv()).magnitude())[0], 20)
        got = Rotation.from_rotvec(full_camera_root(in_crop, box, self.K))
        self.assertLess((got * true.inv()).magnitude()[0], 1e-9)

    def test_per_frame_intrinsics_and_empty_track(self):
        box = np.array([[3000.0, 1400.0, 450.0, 600.0]] * 2)
        np.testing.assert_allclose(crop_axis_rotation(box, np.stack([self.K] * 2)), crop_axis_rotation(box, self.K))
        self.assertEqual(full_camera_root(np.zeros((0, 3)), np.zeros((0, 4)), self.K).shape, (0, 3))


class StaleResultsTests(unittest.TestCase):
    def test_old_muc_scores_are_reported(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            self.assertIsNone(stale_results(out))                                        # nothing there yet
            (out / "results_w0.csv").write_text("person,method,status\naria01,naive,ok\n")
            self.assertIsNone(stale_results(out))                                        # no MUC rows
            (out / "results_w1.csv").write_text("person,method,status\naria01,muc,ok\n")
            self.assertIn("muc_pair_v1", stale_results(out))                             # made before the key existed
            (out / "run_meta.json").write_text(json.dumps({"muc_revision": PAIR_REVISION}))
            self.assertIsNone(stale_results(out))


class VideoTableTests(unittest.TestCase):
    def test_drive_ids_and_camera_ids(self):
        fid = "1L66V_oquOd9jka5xYQzaSyoLhpF4dfWm"
        self.assertEqual(drive_id(fid), fid)
        self.assertEqual(drive_id(f"https://drive.google.com/file/d/{fid}/view?usp=sharing"), fid)
        self.assertEqual(drive_id(f"https://drive.google.com/open?id={fid}"), fid)
        self.assertIsNone(drive_id("/workspace/videos/cam01.mp4"))
        self.assertEqual([camera_id(x) for x in ("01", "1", "1.0", "cam7", "CAM12")],
                         ["cam01", "cam01", "cam01", "cam07", "cam12"])

    def test_csv_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp, "videos.csv")
            with open(p, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["STT", "action", "cam", "original_video"])
                w.writerow([1, "013_Grappling2", "01", "1L66V_oquOd9jka5xYQzaSyoLhpF4dfWm"])
                w.writerow([2, "013_grappling2", "2", ""])                      # blank: skipped
                w.writerow([3, "013_grappling2", "01", "ignored-duplicate"])
                w.writerow([4, "013_grappling2", "01", "https://drive.google.com/file/d/1L66V_oquOd9jka5xYQzaSyoLhpF4dfWm/view"])
            conflicts = []
            t = read_video_table(p, conflicts=conflicts)
            self.assertEqual(t, {("013_grappling2", "cam01"): "1L66V_oquOd9jka5xYQzaSyoLhpF4dfWm"})
            # lặp cùng video (link hay ID) không phải xung đột; lặp video khác thì có
            self.assertEqual(conflicts, [("013_grappling2", "cam01", "1L66V_oquOd9jka5xYQzaSyoLhpF4dfWm",
                                          "ignored-duplicate")])

    def test_folder_link_is_reported_not_downloaded(self):
        from muc_baseline.jobs import find_video
        from muc_baseline.shared import drive_folder_id
        link = "https://drive.google.com/drive/folders/1LmYBuMJO8yX4VYkWBm0hXsP01RVKUidg"
        self.assertIsNone(drive_id(link))
        self.assertEqual(drive_folder_id(link), "1LmYBuMJO8yX4VYkWBm0hXsP01RVKUidg")
        self.assertEqual(find_video({"id": "cam01"}, "001_mma4", {("001_mma4", "cam01"): link}, []),
                         (None, None, "folder"))
        self.assertEqual(find_video({"id": "cam02"}, "001_mma4", {("001_mma4", "cam01"): link}, []), (None, None, None))

    def test_train_video_table_covers_heldout_sequences(self):
        """configs/harmony4D-train.xlsx: mọi camera của 12 sequence grappling2 held-out có link tệp video."""
        p = ROOT / "configs" / "harmony4D-train.xlsx"
        if not p.is_file():
            self.skipTest("no configs/harmony4D-train.xlsx")
        conflicts = []
        t = read_video_table(p, conflicts=conflicts)
        segs = yaml.safe_load(open(ROOT / "configs" / "harmony4d_segments.yml", encoding="utf-8"))["segments"]
        held = {f"{n:03d}_grappling2" for n in (1, 4, 5, 8, 10, 12, 14, 16, 17, 20, 21, 24)}
        need = {(s["name"].rsplit("_", 1)[0], camera_id(c["id"])) for s in segs for c in s["cameras"]
                if s["name"].rsplit("_", 1)[0] in held}
        self.assertEqual(len(need), 240)
        self.assertEqual([k for k in sorted(need) if not drive_id(t.get(k))], [])
        self.assertEqual({a for a, *_ in conflicts if "grappling2" in a},
                         {"008_grappling2", "010_grappling2", "013_grappling2"})

    def test_gvhmr_video_name_from_pkl(self):
        from muc_baseline.jobs import gvhmr_video_name
        pkl = ROOT / "inputs/drive_gvhmr/013_grappling2/exo/cam01/013_grappling2_cam01_wham/wham_013_grappling2_cam01.pkl"
        if not pkl.is_file():
            self.skipTest("013 pkl not on this machine")
        name = gvhmr_video_name(pkl, {})
        self.assertTrue(name and "013_grappling2_cam01" in name, name)

    def test_harmony4d_sheet_if_present(self):
        p = Path.home() / "Downloads" / "videos của Harmony4D.xlsx"
        if not p.is_file():
            self.skipTest("sheet not on this machine")
        t = read_video_table(p)
        self.assertIn(("025_grappling2", "cam01"), t)
        self.assertTrue(all(drive_id(v) for v in t.values()))


class MucFusionTests(unittest.TestCase):
    def cfg(self, **muc):
        return {"fusion": {"method": "muc", "aotr": {"enabled": True}, "muc": muc},
                "inputs": {"target_person": "aria01"}}

    def test_fuse_muc_maps_source_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp, "p.npz")
            joints = write_pair(path, [10, 11, 12, 13])
            fused, faces, diag = fuse_muc([12, 10], {"pred_path": str(path), "expect_master": "cam01"},
                                          expected_names=["neck", "pelvis"])
            self.assertEqual(fused[0]["pelvis"], joints[2, 0].tolist())
            self.assertEqual(fused[1]["neck"], joints[0, 1].tolist())
            self.assertEqual(set(faces[0]), {"nose", "right_eye", "left_eye", "right_ear", "left_ear"})
            self.assertEqual(diag["frames"], 2)
            with self.assertRaises(RuntimeError):                       # frame 14 not predicted
                fuse_muc([13, 14], {"pred_path": str(path)})
            with self.assertRaises(ValueError):                         # another pair's file
                fuse_muc([10], {"pred_path": str(path), "expect_slave": "cam05"})
            with self.assertRaises(ValueError):                         # other joint set
                fuse_muc([10], {"pred_path": str(path)}, expected_names=["head"])
            with self.assertRaises(FileNotFoundError):
                fuse_muc([10], {"pred_path": str(Path(tmp, "missing.npz"))})

    def test_protocol_ignores_pair_path_but_not_model(self):
        a = self.cfg(pred_path="/x/a.npz", expect_master="cam01", model="MUC(smpler_x_b32+rich.pt)")
        b = self.cfg(pred_path="/x/b.npz", expect_master="cam02", model="MUC(smpler_x_b32+rich.pt)")
        c = self.cfg(pred_path="/x/a.npz", model="MUC(smpler_x_b32+human36m.pt)")
        self.assertEqual(evaluation_protocol(a), evaluation_protocol(b))
        self.assertNotEqual(evaluation_protocol(a), evaluation_protocol(c))
        self.assertIn("muc_aaai25_precomputed_v1", evaluation_protocol(a))
        self.assertTrue(report_csv_name(a).startswith("brute_force_report_muc_"))

    def test_verify_checks_muc_diagnostics(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self.cfg()
            cfg["paths"] = {"fused_output_dir": tmp}
            Path(tmp, "aotr_diagnostics.json").write_text(json.dumps({"mode": "muc", "frames": 6}))
            with self.assertRaises(RuntimeError):
                verify_aotr_execution(cfg)
            Path(tmp, "muc_diagnostics.json").write_text(json.dumps({"frames": 5}))
            with self.assertRaises(RuntimeError):
                verify_aotr_execution(cfg)
            Path(tmp, "muc_diagnostics.json").write_text(json.dumps({"frames": 6}))
            self.assertEqual(verify_aotr_execution(cfg)["mode"], "muc")

    def test_method_comparison_checks_pair_files(self):
        import argparse
        from run_method_comparison import check_muc_predictions, muc_method_cfg
        with tempfile.TemporaryDirectory() as tmp:
            units = [{"sequence": "013_grappling2", "person": "aria01", "A": {"id": a}, "B": {"id": b}}
                     for a, b in (("cam01", "cam02"), ("cam02", "cam01"), ("cam01", "cam03"))]
            write_pair(pair_npz(tmp, "013_grappling2", "aria01", "cam01", "cam02"), [0, 1])
            write_pair(pair_npz(tmp, "013_grappling2", "aria01", "cam02", "cam01"), [0, 1])
            a = argparse.Namespace(muc_pred=tmp)
            with self.assertRaises(SystemExit):                         # cam01_cam03 missing, not skipped
                check_muc_predictions(a, [("muc", "muc", {})], units)
            shared.job_json(tmp, "013_grappling2").write_text(json.dumps({"skipped_pairs": [
                {"person": "aria01", "master": "cam01", "slave": "cam03", "reason": "absent"}]}))
            check_muc_predictions(a, [("muc", "muc", {})], units)    # skipped on purpose: runs, fails later
            with self.assertRaises(SystemExit):
                check_muc_predictions(argparse.Namespace(muc_pred=None), [("muc", "muc", {})], units)
            mc = muc_method_cfg({}, tmp, units[0])
            self.assertEqual(mc["model"], "MUC(test)")
            self.assertEqual((mc["expect_master"], mc["expect_slave"]), ("cam01", "cam02"))


class StageTwoTests(unittest.TestCase):
    def test_smplx_to_evaluator_joints(self):
        """infer.body_points on CPU with the pip smplx layer (MUC uses its vendored copy of the same code)."""
        if not ((SMPLX_DIR / "smplx" / "SMPLX_NEUTRAL.npz").is_file() and DEFTRAFO.is_file()):
            self.skipTest("SMPL-X model / deformation transfer not on this machine")
        import torch
        import smplx
        from muc_baseline import infer
        from muc_baseline.jobs import regressor_spec
        reg = regressor_spec()
        R, F, _ = infer.load_smpl_maps(ROOT, reg, explicit=str(DEFTRAFO))
        layer = smplx.create(str(SMPLX_DIR), "smplx", gender="neutral", use_pca=False, use_face_contour=True,
                             create_global_orient=False, create_body_pose=False, create_left_hand_pose=False,
                             create_right_hand_pose=False, create_jaw_pose=False, create_leye_pose=False,
                             create_reye_pose=False, create_betas=False, create_expression=False, create_transl=False)
        box = np.array([[1700.0, 700.0, 480.0, 640.0]] * 2)
        K = np.array([[4405.8, 0, 1920.0], [0, 4405.8, 1080.0], [0, 0, 1]])
        pose, root = np.zeros((2, 156)), np.array([[np.pi, 0, 0], [np.pi, 0, 0]])   # upright, facing the camera
        cam_t = np.array([[0.0, 0.3, 30.0], [0.0, 0.3, 30.0]])
        joints, face, transl = infer.body_points(torch, layer, pose, root, cam_t, box, K,
                                                 torch.from_numpy(R).float(), torch.from_numpy(F).float(), device="cpu")
        names = reg["names"]
        self.assertEqual(joints.shape, (2, 21, 3))
        self.assertEqual(face.shape, (2, 5, 3))
        pelvis = joints[0, names.index("pelvis")]
        u = K[0, 0] * pelvis[:2] / pelvis[2] + K[:2, 2]
        self.assertTrue(np.all((u > box[0, :2]) & (u < box[0, :2] + box[0, 2:])), u)   # inside its crop box
        height = joints[0, names.index("left_ankle"), 1] - joints[0, names.index("head"), 1]   # y down
        self.assertGreater(height, 1.2)
        self.assertLess(height, 1.8)
        self.assertLess(face[0, 0, 1], joints[0, names.index("neck"), 1])   # nose above the neck


class JobTests(unittest.TestCase):
    def test_job_for_local_sequence(self):
        pkl = ROOT / "inputs/drive_gvhmr/013_grappling2/exo/cam13/013_grappling2_cam13_wham/wham_013_grappling2_cam13.pkl"
        if not pkl.is_file():
            self.skipTest("013_grappling2 inputs not on this machine")
        from muc_baseline.jobs import JobError, build_job
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(JobError):            # no video anywhere
                build_job(ROOT / "configs/013_grappling2.yml", tmp, download=False, only=("aria01", "cam13", "cam14"))
            vids = Path(tmp, "videos")
            vids.mkdir()
            for c in ("cam13", "cam14"):
                Path(vids, f"harmony4D_013_grappling2_{c}_ffmpeg.mp4").write_bytes(b"x")
            status, _, jp = build_job(ROOT / "configs/013_grappling2.yml", Path(tmp, "pred"), video_dirs=[vids],
                                      download=False, only=("aria01", "cam13", "cam14"))
            self.assertEqual(status, "ready")
            job = json.loads(jp.read_text())
            self.assertEqual([(p["master"], p["slave"]) for p in job["pairs"]], [("cam13", "cam14")])
            v = {x["camera"]: x for x in job["views"]}
            self.assertTrue(v["cam13"]["video"].endswith("cam13_ffmpeg.mp4"))
            self.assertEqual(len(v["cam13"]["frame_ids"]), len(v["cam13"]["boxes"]))
            self.assertEqual(job["regressor"]["names"][0], "head")


class ReleasedMucGapTests(unittest.TestCase):
    """infer.py fills two gaps of the released MUC code (AbsterZhu/MUC = bkhnk48/MUC_BK) without editing it."""

    def test_encoder_config_copy_without_missing_base(self):
        import os
        from muc_baseline import infer
        with tempfile.TemporaryDirectory() as d:
            enc = Path(d) / "pose_nets/transformer_utils/configs/smpler_x/encoder/body_encoder_base.py"
            enc.parent.mkdir(parents=True)
            enc.write_text("_base_ = [\n    '../../../../_base_/default_runtime.py',\n"
                           "    '../../../../_base_/datasets/coco.py'\n]\n"
                           "model = dict(type='TopDown', backbone=dict(type='ViT', depth=12))\n"
                           "data = dict(test=dict(dataset_info={{_base_.dataset_info}}))\n")
            out, missing = infer.encoder_config_without_missing_base(enc, Path(d) / "copy")
            self.assertEqual(missing, ["../../../../_base_/default_runtime.py", "../../../../_base_/datasets/coco.py"])
            ns = {}
            exec(out.read_text(encoding="utf-8"), ns)
            self.assertNotIn("_base_", ns)
            self.assertEqual(ns["model"], dict(type="TopDown", backbone=dict(type="ViT", depth=12)))
            self.assertIsNone(ns["data"]["test"]["dataset_info"])
            for b in missing:   # bases present (as in SMPLer-X): the config is used as is
                f = Path(os.path.normpath(enc.parent / b))
                f.parent.mkdir(parents=True, exist_ok=True)
                f.write_text("dataset_info = dict()\n")
            self.assertEqual(infer.encoder_config_without_missing_base(enc, Path(d) / "copy2"), (enc, []))

    def test_config_old_alias(self):
        import importlib
        import sys
        from muc_baseline import infer
        saved = {k: v for k, v in sys.modules.items() if k == "common" or k.startswith("common.")}
        notes = list(infer.NOTES)
        with tempfile.TemporaryDirectory() as d:
            pkg = Path(d) / "common" / "pose_nets"   # namespace packages, like MUC (no __init__.py)
            pkg.mkdir(parents=True)
            (pkg / "config.py").write_text("cfg = {'marker': 42}\n")
            for k in saved:
                del sys.modules[k]
            sys.path.insert(0, d)
            importlib.invalidate_caches()
            try:
                self.assertTrue(infer.alias_missing_config_old())
                from common.pose_nets.config_old import cfg
                import common.pose_nets.config as config
                self.assertIs(cfg, config.cfg)
                del sys.modules["common.pose_nets.config_old"]
                (pkg / "config_old.py").write_text("cfg = 'own'\n")   # a real config_old.py wins
                importlib.invalidate_caches()
                self.assertFalse(infer.alias_missing_config_old())
            finally:
                sys.path.remove(d)
                for k in [k for k in sys.modules if k == "common" or k.startswith("common.")]:
                    del sys.modules[k]
                sys.modules.update(saved)
                infer.NOTES[:] = notes


if __name__ == "__main__":
    unittest.main()
