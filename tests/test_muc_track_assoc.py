"""MUC under association.method=track_assoc: the Slave view is the track matched to the Master's, as in the evaluator.

Fake GVHMR bundles as in tests/test_track_association.py: cam02 has the two people in the opposite order, a bystander,
and a deliberately wrong mapping file. No GPU: the npz a MUC run would write are made here from job.json.
"""
import json
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

import run_method_comparison as rmc
from fusion_pipeline.muc import fuse_muc
from muc_baseline import jobs
from muc_baseline.infer import slave_view_key
from muc_baseline.shared import job_json, npz_meta, pair_npz
import test_track_association as base   # tests/ is on sys.path under `unittest discover -s tests`
from track_association import assign_slave

SEQ = "001_test"


def _view_inputs(entry, person, cache):
    """jobs.view_inputs without 2D keypoints: the box encodes the track(s) used."""
    pkl = Path(entry["pkl"])
    payload = jobs._payload(pkl, person, cache)
    if not payload or payload.get("pose") is None:
        return None, f"no {person} track in {entry['id']}"
    tracks = jobs.track_set(entry, person, cache)
    frames = np.asarray(payload["frame_ids"], int).tolist()
    return {"camera": entry["id"], "person": person, "pkl": str(pkl), "gvhmr_video": None, "frame_ids": frames,
            "boxes": [[float(t[1:]) for t in tracks]] * len(frames), "own_box_frames": len(frames),
            "K": np.eye(3).tolist(), "K_source": "test", "image_size": [1920.0, 1080.0]}, None


@unittest.skipUnless(base.HAS_TRACK_ASSOC, "track-assoc is not installed (pip install -r requirements.txt)")
class MucTrackAssocTest(unittest.TestCase):
    def setUp(self):
        self.data = base.SlaveTrackFromMatchingTest("test_slave_track_is_the_match_and_bystander_unused")
        self.data.setUp()
        self.addCleanup(self.data.tearDown)
        self.root = Path(self.data.tmp.name)
        self.pred = self.root / "pred"
        video = self.root / "v.mp4"
        video.write_bytes(b"x")
        cams = [{"id": "cam01", "pkl": str(self.data.master), "video_local": str(video)},
                {"id": "cam02", "pkl": str(self.data.slave), "video_local": str(video)}]
        self.units = [{"segment": f"{SEQ}_{p}", "sequence": SEQ, "split": "all", "person": p, "A": a, "B": b}
                      for p in ("aria01", "aria02") for a, b in (cams, cams[::-1])]
        self.config = self.root / "c.yml"
        self.config.write_text("{}")

    def job(self, method):
        with mock.patch.object(rmc, "build_units", return_value=self.units), \
                mock.patch.object(jobs, "view_inputs", _view_inputs), \
                mock.patch.object(jobs, "find_video", lambda e, *_: (e["video_local"], None, "YAML")), \
                mock.patch.object(jobs, "association_settings", lambda: {"method": method, "store_dir": None}):
            status, msg, path = jobs.build_job(self.config, self.pred, log=lambda *_: None)
        return status, (json.loads(path.read_text()) if status == "ready" else None), path

    def write_outputs(self, job):
        """What infer.py writes, without the network."""
        for v in job["views"]:
            if v["todo"]:
                self.save(v["out"], {"fingerprint": v["fingerprint"]})
        for p in job["pairs"]:
            meta = {k: p[k] for k in ("person", "master", "slave", "fingerprint", "slave_tracks") if k in p}
            self.save(p["out"], {**meta, "model": "MUC(test)"})

    @staticmethod
    def save(path, meta):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, frame_ids=np.arange(3), joints=np.zeros((3, 1, 3)), joint_names=np.array(["pelvis"]),
                 face=np.zeros((3, 1, 3)), face_names=np.array(["nose"]), meta=np.array(json.dumps(meta)))

    def test_slave_view_is_the_matched_track(self):
        status, job, path = self.job("track_assoc")
        self.assertEqual((status, job["association"]), ("ready", "track_assoc"))
        self.assertEqual(path, job_json(self.pred, SEQ, "track_assoc"))
        views = {(v["person"], v["camera"]): v for v in job["views"]}
        pairs = {(p["person"], p["master"], p["slave"]): p for p in job["pairs"]}
        # aria01 = p0 in cam01, and p1 in cam02 (the mapping file of cam02 says p0 + p2)
        for person, want in (("aria01", 1.0), ("aria02", 0.0)):
            p = pairs[(person, "cam01", "cam02")]
            self.assertEqual(p["slave_tracks"], f"p{want:.0f}")
            self.assertEqual(views[slave_view_key(p)]["boxes"][0], [want])
        # cam02's own view of aria02 is exactly p1: reused for aria01, not computed twice
        self.assertEqual(slave_view_key(pairs[("aria01", "cam01", "cam02")]), ("aria02", "cam02"))
        self.assertEqual(slave_view_key(pairs[("aria02", "cam01", "cam02")]), ("track_p0", "cam02"))

    def test_same_tracks_as_the_evaluator_and_files_kept_apart(self):
        _, oracle, _ = self.job("oracle")
        self.assertTrue(all(slave_view_key(p) == (p["person"], p["slave"]) for p in oracle["pairs"]))
        self.write_outputs(oracle)
        before = {p["out"]: npz_meta(p["out"]) for p in oracle["pairs"]}
        _, job, _ = self.job("track_assoc")
        self.assertEqual([(v["person"], v["camera"]) for v in job["views"] if v["todo"]], [("track_p0", "cam02")])
        self.write_outputs(job)
        self.assertEqual(self.job("track_assoc")[0], "done")
        self.assertEqual(self.job("oracle")[0], "done")
        self.assertEqual({k: npz_meta(k) for k in before}, before)

        u = self.units[0]
        sa = assign_slave(u["A"]["pkl"], "cam01", u["B"]["pkl"], "cam02", "aria01")
        cfg = rmc.muc_method_cfg({}, self.pred, u, sa)
        self.assertEqual(cfg["pred_path"], str(pair_npz(self.pred, SEQ, "aria01", "cam01", "cam02", "track_assoc")))
        self.assertEqual(fuse_muc([0, 1], cfg)[2]["frames"], 2)
        # a file made from other tracks (association computed again) or the oracle file is refused
        with self.assertRaises(ValueError):
            fuse_muc([0, 1], {**cfg, "expect_slave_tracks": "p2"})
        with self.assertRaises(ValueError):
            fuse_muc([0, 1], {**cfg, "pred_path": str(pair_npz(self.pred, SEQ, "aria01", "cam01", "cam02"))})

    def test_evaluator_asks_for_the_files_of_its_association(self):
        import argparse
        a = argparse.Namespace(muc_pred=str(self.pred))
        self.write_outputs(self.job("oracle")[1])
        rmc.check_muc_predictions(a, [], self.units)
        with self.assertRaises(SystemExit):
            rmc.check_muc_predictions(a, [], self.units, "track_assoc")


if __name__ == "__main__":
    unittest.main()
