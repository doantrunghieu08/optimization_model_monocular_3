"""all_pairs_csv.join_csvs: one CSV per method and Master, readable by colab_fusion_metrics.ipynb."""
import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import extra_metrics as em  # noqa: E402
from all_pairs_csv import join_csvs  # noqa: E402


def frames(master, slave, method, errors):
    return pd.DataFrame([{"sequence": "s", "master": master, "slave": slave, "mask": "masked", "method": method,
                          "person": "aria01", "slave_track": "p0", "frame": i, **{m: e for m in em.METRICS},
                          **{f"{m}:left_knee": e for m in em.JOINT_METRICS}} for i, e in enumerate(errors)])


class JoinTests(unittest.TestCase):
    def test_slaves_of_a_master_share_one_file_and_all_is_the_mean_of_its_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            dirs = []
            for a, b, err in (("cam01", "cam02", [10.0, 20.0]), ("cam01", "cam03", [60.0])):
                d = Path(tmp, f"{a}_{b}")
                full = pd.concat([frames(a, b, m, err) for m in (em.MONO, "muc")] + [frames(b, a, "muc", err)])
                em.write_pair_csvs(full, em.csv_folder(d))
                dirs.append(d)
            files = join_csvs(dirs + [Path(tmp, "pair_without_tracks")], Path(tmp, "csv"))
            self.assertEqual([f.name for f in files], [f"{n}_all_masked.csv" for n in (
                "mono_s_cam01", "muc_s_cam01", "muc_s_cam02", "muc_s_cam03")])
            t = pd.read_csv(files[1], dtype={"frame": str})
            rows, total = t[t.person != "ALL"], t[t.person == "ALL"]
            self.assertEqual((len(rows), len(total), int(total.frames.iloc[0])), (3, 1, 3))
            self.assertAlmostEqual(total.MPJPE.iloc[0], 30.0)   # over frames, not the mean of the pairs' means
            self.assertAlmostEqual(total["MPJPE:left_knee"].iloc[0], 30.0)
            self.assertEqual(set(rows.slave), {"cam02", "cam03"})


if __name__ == "__main__":
    unittest.main()
