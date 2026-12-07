import unittest

import torch

from bci.evaluate_calibration_v2 import inductive_scores, metrics_from_scores, transductive_scores


class CalibrationV2Test(unittest.TestCase):
    def test_score_shapes(self):
        q = torch.randn(6, 8)
        g = torch.randn(6, 8)
        ref = torch.randn(12, 8)
        cache = {"mean": ref.mean(dim=0)}
        for method in ["ind_raw", "ind_l2", "ind_center", "ind_zca_0.1", "ind_csls_5", "ind_csls_l2_5"]:
            scores = inductive_scores(q, g, ref, method, cache)
            self.assertEqual(tuple(scores.shape), (6, 6))
            result = metrics_from_scores(scores, torch.arange(6))
            self.assertEqual(result["n"], 6)
        for method in ["trans_csls_logit_5", "trans_csls_cos_5", "trans_dual_0.1_3"]:
            scores = transductive_scores(q, g, method)
            self.assertEqual(tuple(scores.shape), (6, 6))


if __name__ == "__main__":
    unittest.main()
