"""report_figs: figures/tables are written (SVG + PDF, LaTeX + CSV) and contain English text only."""
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "output" / "method_comparison" / "analysis" / "scripts"))
import report_c123 as rc  # noqa: E402
import report_figs as figs  # noqa: E402


def synthetic(n_masters=6, n_slaves=5, seed=0):
    rng = np.random.default_rng(seed)
    data = {}
    for p in ("aria01", "aria02"):
        for m in range(n_masters):
            for s in range(n_slaves):
                if m == s:
                    continue
                rec = {}
                for method, shift in (("aotr", 1.0), ("naive", 3.0), ("adaptive_naive", 2.0), ("aotr@fixed_alpha=0.5", 0.5)):
                    d = {}
                    for met, mono in (("pa", 60.0), ("mpjpe", 120.0), ("mble", 30.0), ("accel", 50.0)):
                        d[met + "_mono"] = mono
                        d[met] = shift + rng.normal(0, 2)
                    for met in ("pa", "mpjpe"):
                        for j in rc.JOINTS:
                            d[f"{met}@{j}_mono"], d[f"{met}@{j}"] = 80.0, shift + rng.normal(0, 2)
                    rec[method] = d
                data[(p, f"cam{m:02d}", f"cam{s:02d}")] = rec
    return data


class FigureTests(unittest.TestCase):
    def setUp(self):
        rc.set_main("aotr")

    def test_scope_writes_vector_figures_and_tables(self):
        data = synthetic()
        with tempfile.TemporaryDirectory() as tmp:
            figs.build_scope(rc, tmp, "synthetic", data, set(), U=data, pair_map=True)
            fdir, tdir = Path(tmp, "figures"), Path(tmp, "tables")
            for stem in ("fig1_safety", "fig2_gain_ecdf", "fig3_paired_scatter", "fig4_absolute_error",
                         "fig5_per_joint_gain", "fig6_masked_vs_unmasked", "fig7_ablation", "fig9_master_slave_map"):
                self.assertTrue((fdir / f"{stem}.pdf").stat().st_size > 1000, stem)
                svg = (fdir / f"{stem}.svg").read_text(encoding="utf-8")
                self.assertTrue(svg.lstrip().startswith("<?xml"), stem)
            for stem in ("table_safety_pa", "table_absolute_error", "table_paired_vs_baselines"):
                self.assertTrue((tdir / f"{stem}.tex").is_file() and (tdir / f"{stem}.csv").is_file(), stem)
            self.assertIn("\\toprule", (tdir / "table_safety_pa.tex").read_text(encoding="utf-8"))
            captions = (fdir / "captions.txt").read_text(encoding="utf-8")
            self.assertNotRegex(captions, r"[À-ỹ]")   # English only (no Vietnamese letters)

    def test_main_method_swap_changes_labels(self):
        data = {k: {**v, "convex_l2": v["aotr"]} for k, v in synthetic(4, 4).items()}
        rc.set_main("convex_l2")
        with tempfile.TemporaryDirectory() as tmp:
            figs.build_scope(rc, tmp, "synthetic", data, set())
            self.assertIn("Convex-L2", Path(tmp, "tables", "table_absolute_error.csv").read_text(encoding="utf-8"))

    def test_pretty_names(self):
        self.assertEqual(figs.pretty("convex_l2@static_orientation=false"), "Convex-L2 w/o SO(3)")
        self.assertEqual(figs.pretty("adaptive_naive"), "Adaptive-Naive")


if __name__ == "__main__":
    unittest.main()
