import unittest

import torch

from bci.evaluate_calibration import calibrate, metrics_from_scores


class CalibrationTest(unittest.TestCase):
    def test_shapes_and_metrics(self):
        q = torch.randn(6, 8)
        g = torch.randn(6, 8)
        labels = torch.arange(6)
        for method in ["baseline", "l2", "csls_cos_1", "csls_logit_5"]:
            scores = calibrate(q, g, method)
            self.assertEqual(tuple(scores.shape), (6, 6))
            result = metrics_from_scores(scores, labels)
            self.assertEqual(result["n"], 6)
            self.assertGreaterEqual(result["top1"], 0.0)
            self.assertLessEqual(result["top1"], 1.0)


if __name__ == "__main__":
    unittest.main()
