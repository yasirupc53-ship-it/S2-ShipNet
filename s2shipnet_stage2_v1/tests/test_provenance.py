"""Portable diagnostic log regression tests (temporary fixture data only)."""
import csv
from pathlib import Path
import tempfile
import unittest

from ..scripts.provenance import audit_epochs


class EpochContractTest(unittest.TestCase):
    def create(self, path, count=300, invalid=False):
        with path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["epoch", "steps", "mean_masked_mse", "seconds", "peak_cuda_mib"])
            for e in range(1, count+1):
                w.writerow([e, 1603 if invalid and e == 200 else 1604,
                            0.01/e + 0.002, 60.0, 200.0])

    def test_complete(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"epochs.csv"
            self.create(p)
            r = audit_epochs(p)
            self.assertEqual(r["optimizer_steps"], 481200)
            self.assertEqual(r["minimum_training_mse_epoch"], 300)

    def test_incomplete(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"epochs.csv"
            self.create(p, 299)
            with self.assertRaises(RuntimeError):
                audit_epochs(p)

    def test_step_mismatch(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/"epochs.csv"
            self.create(p, invalid=True)
            with self.assertRaises(RuntimeError):
                audit_epochs(p)


if __name__ == "__main__":
    unittest.main()
