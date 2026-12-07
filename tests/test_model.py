import unittest

import torch

from bci.model import ATMS, ClipLoss, EEGProject


class ModelTest(unittest.TestCase):
    def test_forward_and_backward(self):
        model = ATMS(num_subjects=10, num_channels=63, seq_len=250)
        eeg = torch.randn(2, 63, 250)
        subject_ids = torch.tensor([0, 9])
        target = torch.randn(2, 1024)
        target = target / target.norm(dim=1, keepdim=True)
        embeddings = model(eeg, subject_ids)
        self.assertEqual(tuple(embeddings.shape), (2, 1024))
        loss = ClipLoss()(embeddings, target, model.logit_scale)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertIsNotNone(model.logit_scale.grad)

    def test_eegproject(self):
        for variant in ("linear", "conv"):
            model = EEGProject(num_channels=63, seq_len=250, variant=variant)
            out = model(torch.randn(2, 63, 250), torch.tensor([0, 1]))
            self.assertEqual(tuple(out.shape), (2, 1024))

    def test_channel_subset(self):
        model = ATMS(num_subjects=10, num_channels=8, seq_len=250)
        eeg = torch.randn(2, 8, 250)
        out = model(eeg, torch.tensor([0, 9]))
        self.assertEqual(tuple(out.shape), (2, 1024))


if __name__ == "__main__":
    unittest.main()
