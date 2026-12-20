"""association.method=track_assoc: the Slave track comes from track-assoc's matching, not the Slave's mapping.

Fake GVHMR bundle pkls: the Slave's tracks are in the opposite order to the Master's and the Slave has an
extra bystander track. The Slave's mapping file is deliberately wrong, so a test passes only if it is not read.
Needs the track-assoc package (requirements.txt); skipped without it.
"""
import importlib.util
import pickle
import tempfile
import unittest
from pathlib import Path

import numpy as np

from compat import (load_joblib_compat, parse_person_mapping, person_mapping_override, person_mapping_signature,
                    resolve_person_payload)
from evaluation_pipeline.executor import _identity_excluded_ids
from track_association import association_cfg

HAS_TRACK_ASSOC = importlib.util.find_spec("track_assoc") is not None
F = 120


def _rotvec_walk(rng, n, step=0.08):
    from scipy.spatial.transform import Rotation
    r = Rotation.from_rotvec(rng.normal(size=3))
    out = []
    for _ in range(n):
        r = Rotation.from_rotvec(rng.normal(scale=step, size=3)) * r
        out.append(r.as_rotvec())
    return np.asarray(out)


def _person(rng):
    """Body -> world orientation and local joint rotations of one person over F frames."""
    return {"orient_world": _rotvec_walk(rng, F), "body_pose": _rotvec_walk(rng, F * 21, step=0.3).reshape(F, 63)}


def _track(person, cam_rot, track_id, rng, noise=0.01):
    """GVHMR entry of `person` seen by a camera whose world -> camera rotation is cam_rot."""
    from scipy.spatial.transform import Rotation
    go = (cam_rot * Rotation.from_rotvec(person["orient_world"])).as_rotvec()
    bp = person["body_pose"] + rng.normal(scale=noise, size=person["body_pose"].shape)
    params = {"global_orient": go.astype(np.float32), "body_pose": bp.astype(np.float32),
              "transl": np.tile([0.0, 0.0, 4.0], (F, 1)).astype(np.float32),
              "betas": np.zeros((F, 10), np.float32)}
    return {"smpl_params_incam": params, "smpl_params_global": dict(params),
            "frame_ids": np.arange(F), "observed_mask": np.ones(F, bool), "person_id": track_id}


def _bundle(path, people):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump({"format": "gvhmr-harmony4d-v1", "people": people,
                     "K_fullimg": np.array([[1000.0, 0, 960], [0, 1000.0, 540], [0, 0, 1]], np.float32)}, f)
    return path


def _mapping(pkl, mapping):
    (pkl.parent / f"{pkl.stem}_person_mapping.txt").write_text(
        "".join(f"{k} = {v}\n" for k, v in mapping.items()), encoding="utf-8")


class AssociationConfigTest(unittest.TestCase):
    def test_default_is_oracle(self):
        self.assertEqual(association_cfg({})["method"], "oracle")
        self.assertEqual(association_cfg({"association": {"method": "track_assoc"}}),
                         {"method": "track_assoc", "store_dir": None})
        with self.assertRaises(ValueError):
            association_cfg({"association": {"method": "hungarian"}})

    def test_no_override_reads_the_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            pkl = Path(tmp) / "wham_x.pkl"
            pkl.write_bytes(b"")
            _mapping(pkl, {"p0": "aria02"})
            self.assertEqual(parse_person_mapping(pkl), {"p0": "aria02"})
            self.assertEqual(person_mapping_signature(pkl), "")
            with person_mapping_override({pkl: {"p3": "aria02"}}):
                self.assertEqual(parse_person_mapping(pkl), {"p3": "aria02"})
                self.assertIn("p3=aria02", person_mapping_signature(pkl))
            self.assertEqual(parse_person_mapping(pkl), {"p0": "aria02"})


@unittest.skipUnless(HAS_TRACK_ASSOC, "track-assoc is not installed (pip install -r requirements.txt)")
class SlaveTrackFromMatchingTest(unittest.TestCase):
    def setUp(self):
        from scipy.spatial.transform import Rotation
        self.tmp = tempfile.TemporaryDirectory()
        exo = Path(self.tmp.name) / "001_test" / "exo"
        rng = np.random.default_rng(0)
        aria01, aria02, bystander = _person(rng), _person(rng), _person(rng)
        rot_m, rot_s = Rotation.from_rotvec([0.0, 0.3, 0.0]), Rotation.from_rotvec([0.2, 2.0, 0.1])
        self.master = _bundle(exo / "cam01" / "001_test_cam01_wham" / "wham_001_test_cam01.pkl",
                              {"p0": _track(aria01, rot_m, "p0", rng), "p1": _track(aria02, rot_m, "p1", rng)})
        # Slave: the two people in the opposite order, plus a bystander.
        self.slave = _bundle(exo / "cam02" / "001_test_cam02_wham" / "wham_001_test_cam02.pkl",
                             {"p0": _track(aria02, rot_s, "p0", rng), "p1": _track(aria01, rot_s, "p1", rng),
                              "p2": _track(bystander, rot_s, "p2", rng)})
        _mapping(self.master, {"p0": "aria01", "p1": "aria02"})
        _mapping(self.slave, {"p0": "aria01", "p1": "aria02", "p2": "aria01"})   # wrong on purpose
        self.exo = exo

    def tearDown(self):
        self.tmp.cleanup()

    def test_slave_track_is_the_match_and_bystander_unused(self):
        from track_association import assign_slave
        sa = assign_slave(self.master, "cam01", self.slave, "cam02", "aria01")
        self.assertEqual(sa.master_tracks, ["p0"])
        self.assertEqual(sa.slave_tracks, ["p1"])
        self.assertEqual(sa.unmatched, [])
        self.assertEqual(sa.mapping, {"p1": "aria01", "p0": "aria02"})
        self.assertNotIn("p2", sa.mapping)
        self.assertTrue(sa.created)
        self.assertEqual(Path(sa.path).resolve(), (self.exo / "track_assoc" / "v1" / "cam01__cam02.json").resolve())

        raw = load_joblib_compat(self.slave)
        with person_mapping_override({self.slave: sa.mapping}):
            got = resolve_person_payload(raw, pkl_path=self.slave, target_person="aria01")
            other = resolve_person_payload(raw, pkl_path=self.slave, target_person="aria02")
        want = raw["p1"]["smpl_params_incam"]["global_orient"]
        np.testing.assert_allclose(np.asarray(got["pose"])[:, :3], want, atol=1e-6)
        np.testing.assert_allclose(np.asarray(other["pose"])[:, :3], raw["p0"]["smpl_params_incam"]["global_orient"],
                                   atol=1e-6)
        # Without the override the (wrong) mapping file is used again: p0 + p2 for aria01.
        self.assertEqual(parse_person_mapping(self.slave), {"p0": "aria01", "p1": "aria02", "p2": "aria01"})

        # Second call, cameras the other way round: the stored file is read, not recomputed.
        sb = assign_slave(self.slave, "cam02", self.master, "cam01", "aria02")
        self.assertFalse(sb.created)

    def test_unmatched_master_track_leaves_no_slave_track(self):
        from track_association import assign_slave
        rng = np.random.default_rng(7)
        from scipy.spatial.transform import Rotation
        lonely = _bundle(self.exo / "cam03" / "001_test_cam03_wham" / "wham_001_test_cam03.pkl",
                         {"p0": _track(_person(rng), Rotation.identity(), "p0", rng)})
        sa = assign_slave(self.master, "cam01", lonely, "cam03", "aria01")
        self.assertEqual(sa.slave_tracks, [])
        self.assertEqual(sa.unmatched, ["p0"])
        raw = load_joblib_compat(lonely)
        with person_mapping_override({lonely: sa.mapping}):
            self.assertIsNone(resolve_person_payload(raw, pkl_path=lonely, target_person="aria01"))


class TrackMaskTest(unittest.TestCase):
    def test_slave_mask_uses_matched_tracks(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "mask.json"
            path.write_text(json.dumps({
                "margins": {"cam02": {"aria01": {"1": 50.0, "2": 50.0}}},   # mapping's track: excluded
                "track_margins": {"cam02": {
                    "p1": {"aria01": {"1": 0.0, "2": 30.0, "3": None}},
                    "p5": {"aria01": {"3": 40.0, "4": 40.0}},
                }}}), encoding="utf-8")
            mask = {"path": str(path), "margin_mm": 10.0}
            self.assertEqual(_identity_excluded_ids(dict(mask), "cam02", "aria01"), {1, 2})
            self.assertEqual(_identity_excluded_ids(dict(mask), "cam02", "aria01", tracks=["p1"]), {2})
            # Two tracks: frame 3 belongs to the longer p1 (margin null: kept), frame 4 to p5.
            self.assertEqual(_identity_excluded_ids(dict(mask), "cam02", "aria01", tracks=["p1", "p5"]), {2, 4})
            with self.assertRaises(ValueError):
                _identity_excluded_ids(dict(mask), "cam02", "aria01", tracks=["p9"])


if __name__ == "__main__":
    unittest.main()
