import unittest

import torch

from bci.metrics import retrieval_metrics


class RetrievalMetricsTest(unittest.TestCase):
    def test_perfect_and_top5(self):
        gallery = torch.eye(6)
        labels = torch.arange(6)
        eeg = gallery[labels] * 2.0
        result = retrieval_metrics(eeg, gallery, labels, torch.tensor(1.0), batch_size=2)
        self.assertEqual(result["n"], 6)
        self.assertAlmostEqual(result["top1"], 1.0)
        self.assertAlmostEqual(result["top5"], 1.0)
        self.assertEqual(result["ranks"], [1, 1, 1, 1, 1, 1])

    def test_rank_above_five_is_not_top5(self):
        gallery = torch.eye(6)
        eeg = torch.tensor([[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]])
        result = retrieval_metrics(eeg, gallery, torch.tensor([0]), torch.tensor(1.0))
        self.assertAlmostEqual(result["top1"], 0.0)
        self.assertAlmostEqual(result["top5"], 0.0)
        self.assertEqual(result["ranks"], [6])


if __name__ == "__main__":
    unittest.main()
