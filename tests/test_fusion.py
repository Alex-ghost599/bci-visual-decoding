import unittest

import torch

from bci.evaluate_fusion import csls, score_metrics, score_zscore, shuffle_query_scores, simplex_weights


class FusionTest(unittest.TestCase):
    def test_simplex_weights_are_nonnegative_and_normalized(self):
        weights = simplex_weights(3, 0.25)
        self.assertEqual(len(weights), 15)
        for row in weights:
            self.assertAlmostEqual(sum(row), 1.0)
            self.assertTrue(all(value >= 0 for value in row))

    def test_score_metrics(self):
        scores = torch.tensor([[0.9, 0.1, 0.0], [0.1, 0.8, 0.1]])
        labels = torch.tensor([0, 1])
        result = score_metrics(scores, labels)
        self.assertEqual(result["top1"], 1.0)
        self.assertEqual(result["top5"], 1.0)

    def test_csls_shape(self):
        scores = torch.randn(5, 4)
        reference = torch.randn(6, 4)
        fused = csls(scores, reference, k=2)
        self.assertEqual(tuple(fused.shape), (5, 4))

    def test_score_zscore_is_per_query(self):
        scores = torch.tensor([[1.0, 2.0, 3.0], [10.0, 20.0, 30.0]])
        normalized = score_zscore(scores)
        self.assertTrue(torch.allclose(normalized.mean(dim=1), torch.zeros(2), atol=1e-6))
        self.assertTrue(torch.allclose(normalized.std(dim=1), torch.ones(2), atol=1e-6))

    def test_csls_uses_supplied_gallery_hubness(self):
        scores = torch.zeros(2, 3)
        reference = torch.zeros(4, 3)
        hubness = torch.tensor([1.0, 2.0, 3.0])
        fused = csls(scores, reference, k=1, gallery_hubness=hubness)
        self.assertTrue(torch.allclose(fused, -hubness.expand(2, 3)))

    def test_shuffle_happens_on_query_rows(self):
        scores = torch.arange(20, dtype=torch.float32).reshape(5, 4)
        shuffled, perm = shuffle_query_scores([scores], seed=7)
        self.assertEqual(tuple(shuffled[0].shape), (5, 4))
        self.assertTrue(torch.equal(shuffled[0], scores[perm]))


if __name__ == "__main__":
    unittest.main()
