import re
import unittest
from pathlib import Path

import torch

from metaalign.context import ContextEncoder
from metaalign.diagnostics import gradient_cosine, transfer_slope
from metaalign.encoder import SourceEncoder, apply_deltas_to_input
from metaalign.inner import InnerContext
from metaalign.meta import Episode, InnerLR, MetaConfig, adapt, outer_loss, retrieval_topk


def _model(out_dim=16):
    torch.manual_seed(0)
    m = SourceEncoder(out_dim=out_dim, d=32, depth=2, heads=2, patch=10, dropout=0.0)
    return m.eval()


def _episode(c=8, t=60, n=12, d=16):
    g = torch.Generator().manual_seed(1)
    coords = torch.randn(c, 3, generator=g)
    batch = {"x": torch.randn(n, c, t, generator=g), "coords": coords,
             "x_a": torch.randn(n, c, t, generator=g), "x_b": torch.randn(n, c, t, generator=g)}
    return Episode(coords=coords, context_x=torch.randn(n, c, t, generator=g), inner=[batch],
                   query_x=torch.randn(n, c, t, generator=g), query_y=torch.randn(n, d, generator=g))


class MetaAlignTest(unittest.TestCase):
    def test_core_has_no_domain_imports(self):
        root = Path(__file__).resolve().parents[1] / "src" / "metaalign"
        for f in root.glob("*.py"):
            self.assertIsNone(re.search(r"^\s*(from|import)\s+bci\b", f.read_text(), re.M), f.name)

    def test_any_sensor_count(self):
        m = _model()
        for c in (4, 8, 63):
            out = m(torch.randn(3, c, 50), torch.randn(c, 3))
            self.assertEqual(out.shape, (3, 16))

    def test_zero_deltas_are_identity(self):
        m, ep = _model(), _episode()
        base = m(ep.query_x, ep.coords)
        for kinds in (("mix_w",), ("mix_lr", "mix_b", "film")):
            same = m(ep.query_x, ep.coords, m.zero_deltas(8, kinds))
            torch.testing.assert_close(base, same)

    def test_dense_mix_matches_d1_adapter(self):
        x = torch.randn(5, 8, 40)
        w = torch.randn(8, 8) * 0.1
        expected = x + torch.einsum("ij,bjt->bit", w, x)
        torch.testing.assert_close(apply_deltas_to_input(x, {"mix_w": w[None]}), expected)

    def test_fresh_context_module_is_identity(self):
        m, ep = _model(), _episode()
        ctx = ContextEncoder(m, d=32, rank=4, layers=1, heads=2, target_dim=16)
        deltas = ctx(m, ep.context_x, ep.coords)
        torch.testing.assert_close(m(ep.query_x, ep.coords, deltas), m(ep.query_x, ep.coords))

    def test_second_order_gradients_reach_everything(self):
        m, ep = _model(), _episode()
        ctx = ContextEncoder(m, d=32, rank=4, layers=1, heads=2)
        lrs = InnerLR(0.1, learn=True)
        cfg = MetaConfig(inner_objectives={"latent_mask": 1.0, "equivalence": 0.5}, inner_steps=2,
                         second_order=True)
        ictx = InnerContext(generator=torch.Generator().manual_seed(0))
        loss = outer_loss(m, adapt(m, ctx, ep, cfg, lrs, ictx, create_graph=True), ep)
        loss.backward()
        self.assertIsNotNone(ctx.u.weight.grad)
        self.assertGreater(float(ctx.u.weight.grad.abs().sum()), 0.0)
        self.assertIsNotNone(m.tokenizer.proj.weight.grad)
        used = [lrs.log_lr[n].grad for n in ("mix_u", "mix_v", "mix_b", "film")]
        self.assertTrue(any(g is not None and float(g.abs()) > 0 for g in used))

    def test_plain_ttt_and_diagnostics(self):
        m, ep = _model(), _episode()
        cfg = MetaConfig(inner_objectives={"signal_recon": 1.0}, inner_steps=3, use_context=False)
        ictx = InnerContext(generator=torch.Generator().manual_seed(0))
        deltas = adapt(m, None, ep, cfg, InnerLR(0.05, learn=False), ictx, create_graph=False)
        self.assertGreater(float(deltas["mix_w"].detach().abs().sum()), 0.0)
        leaf = m.zero_deltas(8, ("mix_w",))
        from metaalign.inner import signal_recon
        rho, gp, gt = gradient_cosine(lambda d: signal_recon(m, d, ep.inner[0], ictx),
                                      lambda d: outer_loss(m, d, ep), leaf)
        self.assertTrue(-1.0 <= rho <= 1.0 and gp > 0 and gt > 0)
        self.assertAlmostEqual(transfer_slope([1.0, 0.8, 0.6], [2.0, 1.9, 1.8]), 0.5)
        top1, top5 = retrieval_topk(m, deltas, ep.query_x, ep.coords, ep.query_y)
        self.assertTrue(0.0 <= top1 <= top5 <= 1.0)


if __name__ == "__main__":
    unittest.main()
