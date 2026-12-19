"""Lightweight integrity checks and numerical smoke tests for the archived models."""
import unittest
import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.check_repository import RUNTIME, verify_bundle, verify_models


class ArchiveIntegrity(unittest.TestCase):
    def test_artifact_hashes(self):
        self.assertEqual(verify_bundle(), 59)

    def test_archived_numerical_checks(self):
        with (RUNTIME / "results" / "numerical_checks.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 67)
        self.assertTrue(all(r["passed"] == "True" for r in rows))


class ModelSmokeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = verify_models()

    def test_model_shapes_and_policy_overlap(self):
        import numpy as np
        for model in self.models:
            self.assertEqual(model.H, 96)
            self.assertEqual(model.A, 3)
            self.assertAlmostEqual(float(model.initial.sum()), 1.0)
            _, candidates = model.candidates()
            self.assertEqual(len(candidates), 25)
            np.testing.assert_allclose(candidates.sum(axis=-1), 1.)
            self.assertTrue(np.all(candidates >= .25 * model.pi[None] - 1e-12))
            np.testing.assert_allclose(candidates[12], model.pi, atol=1e-12)

    def test_small_sequential_dr_calculation(self):
        import numpy as np
        from engine import sample, fit_values, risks, dr_values, dp_allocation, mean_dr
        model = self.models[0]
        pilot = sample(model, model.pi, 16, 123)
        qh = fit_values(model, pilot)
        mu = dp_allocation(model.pi, model.P, model.sigma2)
        data = sample(model, mu, 32, 456)
        dr = dr_values(model, data, qh, mu)
        self.assertEqual(dr.shape, (32,))
        self.assertTrue(np.isfinite(dr).all())
        self.assertTrue(np.isfinite(risks(model, mu, qh)).all())
        np.testing.assert_allclose(mu.sum(-1), 1.)
        self.assertAlmostEqual(float(mean_dr(model.pi, mu, qh, model.P, model.Rmean, model.initial)), model.v, places=7)


if __name__ == "__main__":
    unittest.main()
