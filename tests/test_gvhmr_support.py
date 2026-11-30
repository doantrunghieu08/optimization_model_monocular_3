"""Tests for GVHMR 3D + 2D + intrinsics support across compat, calib, extract_2d, executor, and convex_l2."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from compat import load_joblib_compat, resolve_person_payload
from fusion_pipeline.convex_l2 import fuse_convex_l2
from fusion_pipeline.executor import _extract_other_persons_by_frame
from json_io import read_json
from preprocess_pipeline.calib import export_camera_jsons
from preprocess_pipeline.extract_2d import _load_tracking_payload


def _skeleton(depth=4.0, elbow_lift=0.0):
    p = {
        "pelvis": [0.0, -0.10, 0.0], "neck": [0.0, 0.50, 0.0], "head": [0.0, 0.70, 0.0],
        "left_hip": [-0.12, -0.12, 0.0], "right_hip": [0.12, -0.12, 0.0],
        "left_knee": [-0.13, -0.55, 0.02], "right_knee": [0.13, -0.55, 0.02],
        "left_ankle": [-0.13, -0.95, 0.0], "right_ankle": [0.13, -0.95, 0.0],
        "left_shoulder": [-0.20, 0.45, 0.0], "right_shoulder": [0.20, 0.45, 0.0],
        "left_elbow": [-0.45, 0.30 + elbow_lift, 0.05], "right_elbow": [0.45, 0.30, 0.05],
        "left_wrist": [-0.60, 0.10 + elbow_lift, 0.15], "right_wrist": [0.60, 0.10, 0.15],
    }
    return {k: np.asarray(v) + np.array([0.0, 0.0, depth]) for k, v in p.items()}


def _fake_gvhmr(n_frames=6, z_shift=3.0, with_k=True):
    payload = {
        "smpl_params_incam": {
            "body_pose": torch.zeros((n_frames, 63), dtype=torch.float32),
            "global_orient": torch.zeros((n_frames, 3), dtype=torch.float32),
            "transl": torch.tensor([[0.0, 0.0, z_shift]] * n_frames, dtype=torch.float32),
            "betas": torch.zeros((n_frames, 10), dtype=torch.float32),
        },
        "smpl_params_global": {
            "body_pose": torch.zeros((n_frames, 63), dtype=torch.float32),
            "global_orient": torch.zeros((n_frames, 3), dtype=torch.float32),
            "transl": torch.zeros((n_frames, 3), dtype=torch.float32),
        },
        "verts": np.full((n_frames, 8, 3), z_shift, dtype=np.float32),
    }
    if with_k:
        payload["K_fullimg"] = torch.tensor(
            [[[2200.0, 0.0, 1920.0], [0.0, 2200.0, 1080.0], [0.0, 0.0, 1.0]]] * n_frames,
            dtype=torch.float32,
        )
    return payload


class GVHMRSupportTests(unittest.TestCase):
    def test_gvhmr_pt_translates_pose_intrinsics_and_companion_vitpose(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pt_path = root / "hmr4d_results_p0.pt"
            torch.save(_fake_gvhmr(6, z_shift=4.0), pt_path)
            (root / "preprocess").mkdir()
            vit = torch.ones((6, 17, 3), dtype=torch.float32) * 0.9
            torch.save(vit, root / "preprocess" / "vitpose_p0.pt")

            raw = load_joblib_compat(pt_path)
            pl = resolve_person_payload(raw, pkl_path=pt_path, target_person="p0")
            self.assertIsNotNone(pl)
            self.assertEqual(pl["pose"].shape, (6, 72))
            self.assertEqual(pl["pose_world"].shape, (6, 72))
            self.assertEqual(pl["source_model"], "gvhmr")
            self.assertAlmostEqual(pl["intrinsics"][0][0], 2200.0)
            self.assertIsNotNone(pl["tracking_results_for_reproj"])
            self.assertEqual(pl["tracking_results_for_reproj"]["keypoints"].shape, (6, 17, 3))

            tracking = _load_tracking_payload(pt_path, target_person="p0")
            self.assertIsNotNone(tracking)
            self.assertEqual(tracking["keypoints"].shape, (6, 17, 3))

    def test_gvhmr_sibling_lookup_and_other_person_meshes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p0 = root / "hmr4d_results_aria01.pt"
            p1 = root / "hmr4d_results_aria02.pt"
            torch.save(_fake_gvhmr(4, z_shift=3.0), p0)
            torch.save(_fake_gvhmr(4, z_shift=5.0), p1)
            # Also create a vitpose file that must NOT be mistaken for another person's mesh.
            torch.save(torch.zeros((4, 17, 3)), root / "vitpose_aria02.pt")

            # Requesting aria02 while pointing at aria01's file resolves the sibling .pt
            pl2 = resolve_person_payload(load_joblib_compat(p0), pkl_path=p0, target_person="aria02")
            self.assertAlmostEqual(float(pl2["trans"][0, 2]), 5.0)

            # Multi-person occlusion extracts aria02 meshes when aria01 is target
            others = _extract_other_persons_by_frame(load_joblib_compat(p0), target_person="aria01", pkl_path=p0)
            self.assertEqual(len(others), 4)
            self.assertEqual(len(others[0]), 1)
            self.assertAlmostEqual(float(others[0][0][0, 2]), 5.0)

    def test_calib_uses_gvhmr_k_fullimg_when_calib_txt_absent(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            p1 = root / "cam1.pt"
            p2 = root / "cam2.pt"
            torch.save(_fake_gvhmr(4, z_shift=3.0), p1)
            torch.save(_fake_gvhmr(4, z_shift=3.5), p2)
            out_dir = root / "pre"
            cfg = {
                "inputs": {"cam1_pkl": str(p1), "cam2_pkl": str(p2), "ground_truth_dir": str(root)},
                "paths": {"preprocess_output_dir": str(out_dir)},
            }
            export_camera_jsons(cfg, offset=0)
            d1 = read_json(out_dir / "data_cam1.json")
            self.assertEqual(d1["intrinsics_source"], "gvhmr")
            self.assertEqual(d1["intrinsics_detail"], "gvhmr_K_fullimg")
            self.assertAlmostEqual(d1["intrinsics_estimation"][0][0], 2200.0)

    def test_convex_l2_uses_2d_confidence_prior(self):
        master = [_skeleton(depth=4.0, elbow_lift=0.30) for _ in range(8)]
        slave = [_skeleton(depth=4.0, elbow_lift=0.0) for _ in range(8)]
        lo = [{"left_elbow": [0, 0, 0.1], "left_wrist": [0, 0, 0.1]} for _ in master]
        hi = [{"left_elbow": [0, 0, 0.95], "left_wrist": [0, 0, 0.95]} for _ in slave]
        base, _ = fuse_convex_l2(master, slave, {"lambda_accel": 0.0})
        weighted, diag = fuse_convex_l2(master, slave, {"lambda_accel": 0.0}, conf_master=lo, conf_slave=hi)
        self.assertGreater(diag["conf_2d_weighted_joints"], 0)
        d_base = np.linalg.norm(np.asarray(base[0]["left_wrist"]) - slave[0]["left_wrist"])
        d_weighted = np.linalg.norm(np.asarray(weighted[0]["left_wrist"]) - slave[0]["left_wrist"])
        self.assertLess(d_weighted, d_base)


    def test_label_persons_ignores_non_track_metadata_keys_and_handles_gvhmr(self):
        from preprocessing_data.label_persons import _extract_label_tracks
        raw = {
            "format": "gvhmr_bundle_v1",
            "K_fullimg": np.array([[2200.0, 0.0, 1920.0], [0.0, 2200.0, 1080.0], [0.0, 0.0, 1.0]]),
            "camera_angvel": np.zeros((5, 3)),
            "people": {
                "p0": {"verts_cam": np.zeros((5, 8, 3), dtype=np.float32), "frame_ids": np.arange(5)},
                "p1": _fake_gvhmr(5, z_shift=3.5, with_k=False),
            },
        }
        tracks = _extract_label_tracks(raw)
        self.assertEqual(sorted(tracks), ["p0", "p1"])
        self.assertEqual(tracks["p0"]["verts"].shape, (5, 8, 3))
        self.assertEqual(tracks["p1"]["verts"].shape, (5, 8, 3))
        # Also verify load_joblib_compat unwraps people bundle and propagates K_fullimg
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "gvhmr_bundle.pkl"
            import joblib
            joblib.dump(raw, p)
            loaded = load_joblib_compat(p)
            self.assertEqual(sorted(loaded), ["p0", "p1"])
            pl1 = resolve_person_payload(loaded, pkl_path=p, target_person="p1")
            self.assertAlmostEqual(pl1["intrinsics"][0][0], 2200.0)

    def test_gvhmr_loads_per_person_npz_2d_keypoints_and_masks_unobserved(self):
        import joblib
        from preprocess_pipeline.extract_2d import _load_tracking_payload
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkl = root / "wham_001_cam01_ffmpeg.pkl"
            raw = {
                "format": "gvhmr-harmony4d-v1",
                "K_fullimg": np.tile(np.array([[2200.0, 0.0, 1920.0], [0.0, 2200.0, 1080.0], [0.0, 0.0, 1.0]]), (4, 1, 1)),
                "people": {
                    "p0": {**_fake_gvhmr(4, with_k=False), "person_id": "p0"},
                    "p1": {**_fake_gvhmr(4, with_k=False), "person_id": "p1"},
                },
            }
            joblib.dump(raw, pkl)
            (root / f"{pkl.stem}_person_mapping.txt").write_text("p0 = aria01\np1 = aria02\n", encoding="utf-8")
            kp0 = np.full((4, 17, 3), 0.9, dtype=np.float32)
            np.savez(root / "keypoints_2d_p0.npz", keypoints=kp0, frame_ids=np.arange(4), observed_mask=np.array([False, True, True, True]))

            tr0 = _load_tracking_payload(pkl, target_person="aria01")
            self.assertIsNotNone(tr0)
            self.assertEqual(tr0["keypoints"].shape, (4, 17, 3))
            self.assertEqual(float(tr0["keypoints"][0, :, 2].max()), 0.0)
            self.assertAlmostEqual(float(tr0["keypoints"][1, 0, 2]), 0.9, places=5)
            # p1 has no keypoints_2d_p1.npz -> must NOT steal p0's file
            self.assertIsNone(_load_tracking_payload(pkl, target_person="aria02"))

    def test_gvhmr_drive_configs_schema_and_local_only_kp2d_check(self):
        import yaml
        from run_drive_benchmark import is_drive_segment, prepare_segment_inputs
        cfg_dir = Path(__file__).resolve().parents[1] / "configs"
        gvhmr_cfgs = sorted(cfg_dir.glob("*_grappling2.yml"))
        self.assertGreaterEqual(len(gvhmr_cfgs), 14)
        for cfg in gvhmr_cfgs:
            doc = yaml.safe_load(cfg.read_text(encoding="utf-8")) or {}
            segs = doc.get("segments") or []
            self.assertEqual(len(segs), 1, cfg.name)
            self.assertTrue(is_drive_segment(segs[0]), cfg.name)
            self.assertGreaterEqual(len(segs[0]["cameras"]), 15, cfg.name)
            self.assertIn("keypoints_2d", segs[0]["cameras"][0], cfg.name)
        with tempfile.TemporaryDirectory() as tmp:
            seg = yaml.safe_load(gvhmr_cfgs[0].read_text(encoding="utf-8"))["segments"][0]
            with self.assertRaises(FileNotFoundError) as ctx:
                prepare_segment_inputs(seg, Path(tmp), local_only=True)
            self.assertIn("keypoints_2d_p0.npz", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
