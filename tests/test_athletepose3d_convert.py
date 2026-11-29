"""preprocessing_data.athletepose3d_to_poses3d + the executor GT loader on its output."""
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from evaluation_pipeline.executor import _load_ground_truth
from preprocessing_data.athletepose3d_to_poses3d import (
    COCO_FROM_H36M, convert_clip, find_inputs, h36m_to_coco17, main,
)


def _h36m_mm(n=3):
    """H36M-17 in mm, human-sized (thigh = |h36m[4] - h36m[5]| = 450 mm), distinct per joint."""
    base = np.arange(17 * 3, dtype=float).reshape(17, 3)
    base[4] = [100.0, 0.0, 900.0]   # left hip
    base[5] = [100.0, 0.0, 450.0]   # left knee
    return np.stack([base + 1000.0 * f for f in range(n)])


def _write_clip(folder, name="Axel_1_cam_1", n=3, h36m=None, meta=True):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{name}_h36m.npy"
    np.save(path, _h36m_mm(n) if h36m is None else h36m)
    if meta:
        (folder / f"{name}.json").write_text(json.dumps(
            {"cam": "fs_camera_1", "fps": 60.0, "source_file": "Axel_1.mp4",
             "source_start_frame": 67, "source_end_frame": 67 + n - 1, "keypoint_name": ["x"]}))
    return path


class ConvertTests(unittest.TestCase):
    def test_joint_map_unit_and_validity_column(self):
        h = _h36m_mm(2)
        coco = h36m_to_coco17(h, "mm")
        self.assertEqual(coco.shape, (2, 17, 4))
        for c, i in COCO_FROM_H36M.items():
            np.testing.assert_allclose(coco[:, c, :3], h[:, i] / 1000.0)
        self.assertTrue(np.isnan(coco[:, 1:5, :3]).all())
        np.testing.assert_array_equal(coco[:, 1:5, 3], 0.0)
        np.testing.assert_array_equal(coco[:, [0] + list(range(5, 17)), 3], 1.0)

    def test_writes_numbered_frames_from_00001_and_loader_drops_nan(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = _write_clip(Path(tmp) / "src", n=3)
            s = convert_clip(src, Path(tmp) / "out")
            poses = Path(s["poses_dir"])
            self.assertEqual(poses, Path(tmp) / "out" / "Axel_1_cam_1" / "processed_data" / "poses3d")
            self.assertEqual(sorted(p.name for p in poses.glob("*.npy")), ["00001.npy", "00002.npy", "00003.npy"])
            d = np.load(poses / "00002.npy", allow_pickle=True).item()
            self.assertEqual(list(d), ["aria01"])
            self.assertEqual(d["aria01"].shape, (17, 4))
            self.assertEqual(d["aria01"].dtype, np.float64)
            np.testing.assert_allclose(d["aria01"][5, :3], (_h36m_mm(3)[1, 11]) / 1000.0)
            self.assertEqual(s["missing_joints"], ["left_eye", "right_eye", "left_ear", "right_ear"])
            side = json.loads((poses.parent / "poses3d_source.json").read_text())
            self.assertEqual(side["clip_frame0_in_source_video"], 67)

            gt = _load_ground_truth(poses / "_.json", truth_dir=poses, target_person="aria01")
            self.assertEqual(sorted(gt), [0, 1, 2])  # 00001.npy -> frame id 0
            joints = gt[1]["joints"]
            self.assertEqual(len(joints), 13)
            for name in ("left_eye", "right_eye", "left_ear", "right_ear"):
                self.assertNotIn(name, joints)
            np.testing.assert_allclose(joints["nose"], _h36m_mm(3)[1, 9] / 1000.0)
            np.testing.assert_allclose(joints["right_ankle"], _h36m_mm(3)[1, 3] / 1000.0)

    def test_nan_input_joint_and_empty_frame(self):
        h = _h36m_mm(3)
        h[0, 13] = np.nan          # left wrist (COCO 9) missing in frame 0
        h[2] = np.nan              # nothing in frame 2
        with tempfile.TemporaryDirectory() as tmp:
            s = convert_clip(_write_clip(Path(tmp) / "src", h36m=h), Path(tmp) / "out")
            poses = Path(s["poses_dir"])
            self.assertEqual(s["empty_frames"], 1)
            d0 = np.load(poses / "00001.npy", allow_pickle=True).item()["aria01"]
            self.assertEqual(d0[9, 3], 0.0)
            self.assertTrue(np.isnan(d0[9, :3]).all())
            self.assertEqual(np.load(poses / "00003.npy", allow_pickle=True).item(), {})
            gt = _load_ground_truth(poses / "_.json", truth_dir=poses, target_person="aria01")
            self.assertEqual(sorted(gt), [0, 1])
            self.assertNotIn("left_wrist", gt[0]["joints"])
            self.assertIn("left_wrist", gt[1]["joints"])

    def test_refuses_overwrite_and_overwrite_removes_stale_frames(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            convert_clip(_write_clip(Path(tmp) / "a", n=4), out)
            short = _write_clip(Path(tmp) / "b", n=2)
            with self.assertRaises(FileExistsError):
                convert_clip(short, out)
            s = convert_clip(short, out, overwrite=True)
            self.assertEqual(sorted(p.name for p in Path(s["poses_dir"]).glob("*.npy")),
                             ["00001.npy", "00002.npy"])

    def test_wrong_unit_is_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            src = _write_clip(Path(tmp), h36m=_h36m_mm(2) / 1000.0)  # already metres
            with self.assertRaises(ValueError):
                convert_clip(src, Path(tmp) / "out", unit="mm")
            s = convert_clip(src, Path(tmp) / "out", unit="m")
            self.assertAlmostEqual(s["median_thigh_m"], 0.45)

    def test_cli_on_folder_and_duplicate_clip_names(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "data"
            _write_clip(root / "train", name="Axel_1_cam_1", meta=False)
            _write_clip(root / "train", name="Loop_2_cam_3", meta=False)
            self.assertEqual(main([str(root), "--out", str(Path(tmp) / "out")]), 0)
            for clip in ("Axel_1_cam_1", "Loop_2_cam_3"):
                self.assertTrue((Path(tmp) / "out" / clip / "processed_data" / "poses3d" / "00003.npy").is_file())
            _write_clip(root / "valid", name="Axel_1_cam_1", meta=False)
            with self.assertRaises(ValueError):
                find_inputs([root])


if __name__ == "__main__":
    unittest.main()
