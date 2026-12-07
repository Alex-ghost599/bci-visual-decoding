import unittest

import torch
import torch.nn.functional as F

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

    def test_csls_l2_uses_normalized_branch(self):
        q = torch.randn(6, 8)
        g = torch.randn(6, 8)
        ref = torch.randn(12, 8)
        cache = {"mean": ref.mean(dim=0)}
        actual = inductive_scores(q, g, ref, "ind_csls_l2_2", cache)
        qn = F.normalize(q, dim=1)
        gn = F.normalize(g, dim=1)
        expected = qn @ gn.t() - torch.topk(F.normalize(ref, dim=1) @ gn.t(), 2, dim=0).values.mean(dim=0)[None, :]
        self.assertTrue(torch.allclose(actual, expected, atol=1e-6))


if __name__ == "__main__":
    unittest.main()
