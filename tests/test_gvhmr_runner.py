import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from preprocessing_data import gdrive_folder
import run_method_comparison as rmc

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "output/method_comparison/analysis/scripts"))
import report_c123  # noqa: E402


class DriveFolderTests(unittest.TestCase):
    def test_gt_folder_downloads_only_frames_from_poses3d(self):
        sub = [("a", "00001.npy", False), ("b", "00002.npy", False), ("c", "notes.txt", False)]
        jobs = []
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(gdrive_folder, "list_folder", return_value=sub), \
                mock.patch.object(gdrive_folder, "_download_all", side_effect=lambda j, **k: jobs.extend(j)):
            gdrive_folder.fetch_gt_folder([("s", "poses3d", True)], Path(tmp) / "poses3d")
        self.assertEqual(sorted(p.name for _, p in jobs), ["00001.npy", "00002.npy"])

    def test_colmap_without_scale_is_refused(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(gdrive_folder, "list_folder", return_value=[("a", "images.txt", False)]):
            with self.assertRaisesRegex(ValueError, "scale.npy"):
                gdrive_folder.fetch_colmap("x", tmp)


class CachedZipTests(unittest.TestCase):
    def test_cached_gt_zip_is_reused_without_asking_drive(self):
        from preprocessing_data import label_persons as lp

        with tempfile.TemporaryDirectory() as tmp:
            poses = Path(tmp) / "processed_data" / "poses3d"
            poses.mkdir(parents=True)
            (poses / "00001.npy").write_bytes(b"x")
            (poses.parent / lp.GT_MARKER).write_text("drive:abc")
            with mock.patch.object(gdrive_folder, "list_folder", side_effect=AssertionError("network")):
                self.assertEqual(lp.fetch_ground_truth(("drive", "abc"), Path(tmp)), poses)


class OutputDirTests(unittest.TestCase):
    units = [{"sequence": "013_grappling2"}]

    def test_gvhmr_default_is_output_gvhmr(self):
        self.assertEqual(rmc.resolve_out_dir(None, "gvhmr", self.units, True),
                         rmc.ROOT / "output_gvhmr/method_comparison/013_grappling2_ext")

    def test_gvhmr_never_writes_under_output(self):
        with self.assertRaises(SystemExit):
            rmc.resolve_out_dir(str(rmc.ROOT / "output/method_comparison/x"), "gvhmr", self.units, True)

    def test_wham_keeps_explicit_out(self):
        self.assertEqual(rmc.resolve_out_dir("output/a", "wham", self.units, False), Path("output/a"))
        with self.assertRaises(SystemExit):
            rmc.resolve_out_dir(None, "wham", self.units, False)

    def test_missing_pkl_stops_before_fusion(self):
        camera = {"id": "cam01", "pkl": "drive-id", "keypoints_2d": {"p0": "id"}}
        units = [{"segment": "s", "person": "aria01", "gt_dir": "gt", "A": camera, "B": camera}]
        self.assertEqual(rmc.detect_input_model(units), "gvhmr")
        with self.assertRaisesRegex(SystemExit, "pkl is not on this machine"):
            rmc.check_gvhmr_inputs(units, ext=False)


class ReportSeparationTests(unittest.TestCase):
    def test_discover_keeps_one_input_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name, model in (("a_ext", "gvhmr"), ("b_ext", None)):
                d = Path(tmp) / name
                d.mkdir()
                meta = {"methods": list(report_c123.METHODS), "ext": True, "brute": f"configs/{name[0]}.yml"}
                if model:
                    meta["input_model"] = model
                (d / "run_meta.json").write_text(json.dumps(meta))
                (d / "results_w0.csv").write_text("status\n")
            self.assertEqual(list(report_c123.discover(tmp, input_model="gvhmr")[0]), ["a"])
            self.assertEqual(list(report_c123.discover(tmp)[0]), ["b"])


if __name__ == "__main__":
    unittest.main()
