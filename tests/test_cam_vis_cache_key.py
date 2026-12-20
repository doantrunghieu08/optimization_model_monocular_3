"""_CAM_VIS_CACHE must not hand one pair's per-frame visibility to another pair.

The exported joints of a camera depend on the pair (shared betas = median over the Master's frames
common with the Slave), so a bucket entry is keyed by (source frame, digest of the joints)."""
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from fusion_pipeline.executor import _cam_vis_entry_key  # noqa: E402


def _frame(shift=0.0):
    return {"camera1": {"Nose": [0.1 + shift, 0.2, 3.0], "Neck": [0.1, 0.0, 3.1]},
            "camera2": {"Nose": [0.5, 0.2, 2.0], "Neck": [0.5, 0.0, 2.1]}}


class CamVisEntryKeyTest(unittest.TestCase):
    def test_same_joints_same_key(self):
        self.assertEqual(_cam_vis_entry_key(_frame(), "camera1", 7), _cam_vis_entry_key(_frame(), "camera1", 7))

    def test_joint_order_does_not_matter(self):
        a = _frame()
        b = {"camera1": dict(reversed(list(a["camera1"].items())))}
        self.assertEqual(_cam_vis_entry_key(a, "camera1", 7), _cam_vis_entry_key(b, "camera1", 7))

    def test_other_pair_joints_miss(self):
        # same camera and source frame, joints shifted by 0.1 mm (another pair's shared betas)
        self.assertNotEqual(_cam_vis_entry_key(_frame(), "camera1", 7), _cam_vis_entry_key(_frame(1e-4), "camera1", 7))

    def test_frame_and_camera_are_part_of_key(self):
        self.assertNotEqual(_cam_vis_entry_key(_frame(), "camera1", 7), _cam_vis_entry_key(_frame(), "camera1", 8))
        self.assertNotEqual(_cam_vis_entry_key(_frame(), "camera1", 7), _cam_vis_entry_key(_frame(), "camera2", 7))


if __name__ == "__main__":
    unittest.main()
