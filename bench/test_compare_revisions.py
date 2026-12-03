"""Checks for compare_revisions.py: exact-result matching and the summary."""
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_revisions as compare
from svmbench.impls import Fitted


class ComparisonTests(unittest.TestCase):
    def test_exact_comparison_includes_dual_objective_and_signed_zero(self):
        def model(weight=0.0, dual=1.0):
            return Fitted(np.array([1, -1]), np.array([[weight, 1.0]]), 1.0,
                          objectives=np.array([[2.0, dual]]))
        self.assertTrue(compare.exact_models(model(), model()))
        self.assertFalse(compare.exact_models(model(), model(dual=1.1)))
        self.assertFalse(compare.exact_models(model(), model(weight=-0.0)))

    def test_summary_reports_each_cell_separately(self):
        rows = [dict(protocol="scaling", n=50, d=10, loss="hinge", ratio=.2, exact=True),
                dict(protocol="scaling", n=50, d=100, loss="hinge", ratio=.8, exact=True)]
        summary = compare.summarize(rows)
        self.assertEqual(sorted(c["ratio"] for c in summary["cells"]), [.2, .8])
        self.assertEqual(summary["slowest_cell_ratio"], .8)
        self.assertTrue(summary["all_exact"])

    def test_any_differing_result_clears_all_exact(self):
        rows = [dict(protocol="cv", dataset="iris", loss="hinge", ratio=.5, exact=True),
                dict(protocol="cv", dataset="wine", loss="hinge", ratio=.5, exact=False)]
        summary = compare.summarize(rows)
        self.assertFalse(summary["all_exact"])
        self.assertEqual([c["exact"] for c in summary["cells"]], [True, False])


if __name__ == "__main__":
    unittest.main()
