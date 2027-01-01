"""Public regression checks. No receiver banks or raw direct trials required."""
import json
import math
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "v4_recovery/bidirectional"))
import feedback_intervals as feedback


class FeedbackIntervals(unittest.TestCase):
    def test_binary_endpoints(self):
        # With zero successes the upper endpoint solves (1 - p)^n = 0.025.
        n = 2048
        upper = 1 - .025**(1/n)
        a, b = feedback.direct_interval("anydup", 0., 0., n)
        self.assertEqual(a, 0.)
        self.assertAlmostEqual(b, upper)
        a, b = feedback.direct_interval("miss", 1., 0., n)
        self.assertAlmostEqual(a, 1 - upper)
        self.assertEqual(b, 1.)

    def test_constant_counts_at_all_values(self):
        for metric, (low, high) in feedback.COUNT_SUPPORT.items():
            for x in range(low, high + 1):
                with self.subTest(metric=metric, constant=x):
                    a, b = feedback.direct_interval(metric, x, 0., 2048)
                    self.assertTrue(low <= a <= x <= b <= high)
                    self.assertGreater(b, a)

    def test_count_radius_from_sample_variance(self):
        n = 2048
        # Alternating 0 and 2 responses, mean 1 and sample variance n/(n-1).
        radius = math.sqrt(2 * math.log(80) / (n - 1)) + 28 * math.log(80) / (3 * (n - 1))
        a, b = feedback.direct_interval("response", 1., 1/math.sqrt(n - 1), n)
        self.assertAlmostEqual(a, 1-radius)
        self.assertAlmostEqual(b, 1+radius)

    def test_invalid_statistics_and_archive_drift(self):
        for mean, se, n in [(4., 0., 10), (0., -.1, 10), (.35, .1, 10), (0., 0., 1)]:
            with self.assertRaises(ValueError):
                feedback.direct_interval("dup", mean, se, n)
        row = json.loads(feedback.ARCHIVE.read_bytes())["rows"][0]
        row["direct_marginal_ci95"][0] = [0., 0.]
        with self.assertRaisesRegex(ValueError, "binary interval"):
            feedback.summarize([row], feedback.TRIALS)

    def test_public_reconstruction(self):
        old = json.loads(feedback.ARCHIVE.read_bytes())
        new = feedback.public_summary()
        self.assertEqual(new, json.loads(feedback.CORRECTED.read_bytes()))
        self.assertEqual(old["max_abs_error"], new["max_abs_error"])
        self.assertEqual(len(new["rows"]), 36)
        self.assertEqual(new["n_z_available"], [18, 18, 24, 18, 22, 18])
        changed = 0
        for prior, row in zip(old["rows"], new["rows"], strict=True):
            for key in ("case", "scenario", "alpha", "model", "direct", "model_block_se", "direct_se"):
                self.assertEqual(row[key], prior[key])
            for k, metric in enumerate(feedback.METRICS):
                a, b = row["direct_marginal_ci95"][k]
                self.assertGreater(b, a)
                if metric in feedback.COUNT_SUPPORT:
                    x, y = prior["direct_marginal_ci95"][k]
                    changed += int(x == y)
                else:
                    self.assertEqual([a, b], prior["direct_marginal_ci95"][k])
                    self.assertTrue(a <= row["model"][k] <= b)
                self.assertEqual(row["direct_zero_se"][k], row["direct_se"][k] == 0)
                self.assertEqual(row["model_block_zero_se"][k], row["model_block_se"][k] == 0)
                score = row["z_combined_descriptive"][k]
                if row["direct_zero_se"][k] or row["model_block_zero_se"][k]:
                    self.assertIsNone(score)
                else:
                    self.assertAlmostEqual(score, prior["z_combined_descriptive"][k])
        self.assertEqual(changed, 44)

    def test_raw_summary_path_handles_model_only_degeneracy(self):
        # The raw-trial summarizer starts with no archived interval fields.
        row = json.loads(feedback.ARCHIVE.read_bytes())["rows"][0]
        del row["direct_marginal_ci95"]
        row["model_block_se"][2] = 0.
        self.assertGreater(row["direct_se"][2], 0.)
        result = feedback.summarize([row], 2048)
        self.assertIsNone(result["max_z_descriptive"][2])
        self.assertIsNone(result["rows"][0]["z_combined_descriptive"][2])
        self.assertEqual(result["n_z_available"][2], 0)


if __name__ == "__main__":
    unittest.main()
