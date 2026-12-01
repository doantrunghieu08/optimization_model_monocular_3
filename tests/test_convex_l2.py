"""Convex-L2 banded two-view fusion (fusion.method=convex_l2) and its benchmark identity."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from fusion_pipeline.aotr import _ordered_bones
from fusion_pipeline.aotr_benchmark import evaluation_protocol, report_csv_name, verify_aotr_execution
from fusion_pipeline.convex_l2 import fuse_convex_l2


def skeleton(depth=4.0, elbow_lift=0.0):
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


def rotate(pose, deg, shift=(0.0, 0.0, 0.0)):
    a = np.radians(deg)
    R = np.array([[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]])
    c = pose["pelvis"]
    return {k: R @ (v - c) + c + np.asarray(shift) for k, v in pose.items()}


def max_diff(a, b):
    return max(float(np.linalg.norm(np.asarray(a[k]) - np.asarray(b[k]))) for k in a)


class ConvexL2FusionTests(unittest.TestCase):
    def test_identical_views_return_master(self):
        seq = [skeleton() for _ in range(8)]
        out, diag = fuse_convex_l2(seq, seq)
        self.assertEqual(diag["mode"], "convex_l2")
        self.assertEqual(diag["frames"], 8)
        self.assertLess(max(max_diff(o, m) for o, m in zip(out, seq)), 1e-9)

    def test_rigidly_moved_slave_returns_master(self):
        master = [skeleton() for _ in range(8)]
        slave = [rotate(p, 75, shift=(1.2, -0.3, 2.5)) for p in master]
        out, _ = fuse_convex_l2(master, slave)
        self.assertLess(max(max_diff(o, m) for o, m in zip(out, master)), 1e-9)

    def test_master_bone_lengths_preserved_with_fk(self):
        master = [skeleton() for _ in range(8)]
        slave = [rotate(skeleton(elbow_lift=0.20), 35) for _ in range(8)]
        out, _ = fuse_convex_l2(master, slave, {"fk_project": True})
        for o, m in zip(out, master):
            o = {k: np.asarray(v) for k, v in o.items()}
            for child, parent in _ordered_bones(m):
                self.assertAlmostEqual(
                    np.linalg.norm(o[child] - o[parent]),
                    np.linalg.norm(m[child] - m[parent]),
                    places=9,
                )

    def test_depth_explosion_prior_protects_clean_master(self):
        master = [skeleton(depth=4.0, elbow_lift=0.0) for _ in range(8)]
        exploded = [skeleton(depth=18.0, elbow_lift=0.35) for _ in range(8)]
        raw, _ = fuse_convex_l2(master, exploded, {"use_prior": False, "lambda_accel": 0.0})
        guarded, diag = fuse_convex_l2(master, exploded, {"use_prior": True, "lambda_accel": 0.0})
        self.assertEqual(diag["depth_outlier_frames"], 8)
        err_raw = np.linalg.norm(np.asarray(raw[0]["left_wrist"]) - master[0]["left_wrist"])
        err_guarded = np.linalg.norm(np.asarray(guarded[0]["left_wrist"]) - master[0]["left_wrist"])
        self.assertLess(err_guarded, 0.2 * err_raw)

    def test_mesh_occlusion_prior_trusts_visible_slave(self):
        master = [skeleton(depth=4.0, elbow_lift=0.30) for _ in range(8)]
        slave = [skeleton(depth=4.0, elbow_lift=0.0) for _ in range(8)]
        vis_m = [{"left_elbow": False, "left_wrist": False} for _ in master]
        base, _ = fuse_convex_l2(master, slave, {"lambda_accel": 0.0})
        occ, diag = fuse_convex_l2(master, slave, {"lambda_accel": 0.0}, vis_master=vis_m)
        self.assertGreater(diag["occluded_master_joints"], 0)
        d_base = np.linalg.norm(np.asarray(base[0]["left_wrist"]) - slave[0]["left_wrist"])
        d_occ = np.linalg.norm(np.asarray(occ[0]["left_wrist"]) - slave[0]["left_wrist"])
        self.assertLess(d_occ, d_base)

    def test_banded_d2_reduces_temporal_acceleration(self):
        master = [skeleton(elbow_lift=0.12 * (t % 2)) for t in range(16)]
        slave = [skeleton(elbow_lift=0.12 * (t % 2)) for t in range(16)]
        unsmooth, _ = fuse_convex_l2(master, slave, {"lambda_accel": 0.0, "fk_project": False})
        smooth, _ = fuse_convex_l2(master, slave, {"lambda_accel": 2.0, "fk_project": False})

        def wrist_accel(seq):
            arr = np.array([f["left_wrist"] for f in seq])
            return float(np.linalg.norm(arr[2:] - 2 * arr[1:-1] + arr[:-2], axis=-1).mean())

        self.assertLess(wrist_accel(smooth), 0.5 * wrist_accel(unsmooth))

    def test_frame_ids_gap_splits_segments_independently(self):
        seg1 = [skeleton(elbow_lift=0.0) for _ in range(6)]
        seg2 = [skeleton(elbow_lift=0.25) for _ in range(6)]
        out, diag = fuse_convex_l2(seg1 + seg2, seg1 + seg2, frame_ids=[0, 1, 2, 3, 4, 5, 20, 21, 22, 23, 24, 25])
        self.assertEqual(diag["segments"], 2)
        self.assertEqual(diag["frames"], 12)
        self.assertLess(max_diff(out[5], seg1[5]), 1e-9)
        self.assertLess(max_diff(out[6], seg2[0]), 1e-9)

    def test_static_orientation_fixes_occluded_global_rotation_preserving_bones(self):
        # 12 frames: first 8 clean (cam2 = rotate(+40 deg)), last 4 Master occluded & flipped +90 deg
        clean_gt = [skeleton(depth=4.0, elbow_lift=0.05 * (t % 2)) for t in range(12)]
        master = [p if t < 8 else rotate(p, 90) for t, p in enumerate(clean_gt)]
        slave = [rotate(p, 40, shift=(0.8, 0.0, 0.5)) for p in clean_gt]
        vis_m = [{} if t < 8 else {k: False for k in clean_gt[0]} for t in range(12)]
        conf_m = [{k: [0, 0, 0.95] for k in clean_gt[0]} if t < 8 else {k: [0, 0, 0.0] for k in clean_gt[0]} for t in range(12)]
        conf_s = [{k: [0, 0, 0.95] for k in clean_gt[0]} for _ in range(12)]
        no_ori, _ = fuse_convex_l2(master, slave, {"static_orientation": False}, vis_master=vis_m, conf_master=conf_m, conf_slave=conf_s)
        with_ori, diag = fuse_convex_l2(master, slave, {"static_orientation": True, "lambda_ori_accel": 2.0}, vis_master=vis_m, conf_master=conf_m, conf_slave=conf_s)
        self.assertTrue(diag["static_orientation"])
        err_no = np.mean([max_diff(no_ori[t], clean_gt[t]) for t in range(8, 12)])
        err_with = np.mean([max_diff(with_ori[t], clean_gt[t]) for t in range(8, 12)])
        self.assertLess(err_with, 0.25 * err_no)
        for o, m in zip(with_ori, master):
            o = {k: np.asarray(v) for k, v in o.items()}
            for child, parent in _ordered_bones(m):
                self.assertAlmostEqual(np.linalg.norm(o[child] - o[parent]), np.linalg.norm(m[child] - m[parent]), places=9)

    def test_smooth_root_reduces_pelvis_accel_without_changing_local_pose(self):
        master = [skeleton(depth=4.0 + 0.15 * (t % 2)) for t in range(16)]
        slave = [skeleton(depth=4.0) for _ in range(16)]
        raw, _ = fuse_convex_l2(master, slave, {"lambda_accel": 1.0, "smooth_root": False})
        sm, diag = fuse_convex_l2(master, slave, {"lambda_accel": 1.0, "smooth_root": True})
        self.assertTrue(diag["smooth_root"])
        def pel_accel(seq):
            arr = np.array([f["pelvis"] for f in seq])
            return float(np.linalg.norm(arr[2:] - 2 * arr[1:-1] + arr[:-2], axis=-1).mean())
        self.assertLess(pel_accel(sm), 0.35 * pel_accel(raw))
        # Pelvis-centered local pose must be bit-exact invariant
        for r, s in zip(raw, sm):
            pr, ps = np.asarray(r["pelvis"]), np.asarray(s["pelvis"])
            for k in r:
                np.testing.assert_allclose(np.asarray(r[k]) - pr, np.asarray(s[k]) - ps, atol=1e-12)

    def test_invalid_inputs_raise_value_error(self):
        seq = [skeleton() for _ in range(4)]
        with self.assertRaises(ValueError):
            fuse_convex_l2(seq, seq[:2])
        with self.assertRaises(ValueError):
            fuse_convex_l2(seq, seq, {"lambda_accel": -1.0})
        with self.assertRaises(ValueError):
            fuse_convex_l2(seq, seq, {"iterations": 0})


class ConvexL2BenchmarkIdentityTests(unittest.TestCase):
    def cfg(self, method="convex_l2", convex_cfg=None):
        return {
            "fusion": {
                "method": method,
                "aotr": {"enabled": True},
                "convex_l2": convex_cfg or {"lambda_accel": 1.0, "lambda_rot": 0.0},
            },
            "inputs": {"target_person": "aria02"},
        }

    def test_protocol_and_report_distinguish_convex_l2(self):
        c1 = self.cfg("convex_l2", {"lambda_accel": 1.0})
        c2 = self.cfg("convex_l2", {"lambda_accel": 2.0})
        self.assertNotEqual(evaluation_protocol(c1), evaluation_protocol(self.cfg("aotr")))
        self.assertNotEqual(evaluation_protocol(c1), evaluation_protocol(c2))
        self.assertIn("convex_l2_banded_fk_v1", evaluation_protocol(c1))
        self.assertTrue(report_csv_name(c1).startswith("brute_force_report_convex_l2_"))

    def test_verify_aotr_execution_checks_convex_l2_diagnostics(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = self.cfg("convex_l2")
            cfg["paths"] = {"fused_output_dir": tmp}
            Path(tmp, "aotr_diagnostics.json").write_text(json.dumps({"mode": "convex_l2", "frames": 6}))
            with self.assertRaises(RuntimeError):
                verify_aotr_execution(cfg)
            Path(tmp, "convex_l2_diagnostics.json").write_text(json.dumps({"mode": "convex_l2", "frames": 6}))
            self.assertEqual(verify_aotr_execution(cfg)["mode"], "convex_l2")


if __name__ == "__main__":
    unittest.main()
