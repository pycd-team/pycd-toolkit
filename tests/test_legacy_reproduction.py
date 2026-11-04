"""Checks for opt-in historical reproduction tools, separate from model APIs."""
import random
import unittest
import torch
from reproduction.legacy.checkpoint_compat import icdm_uses_legacy_graph_layers


class LegacyReproductionTests(unittest.TestCase):
    def test_partial_icdm_graph_state_does_not_silently_use_legacy_mode(self):
        assert icdm_uses_legacy_graph_layers({'net.stu_emb.weight': torch.zeros(1)})
        assert not icdm_uses_legacy_graph_layers({
            'net.S_C.layers.0.fc_self.weight': torch.zeros(1)})


    def test_legacy_disengcd_requires_explicit_junyi_entrypoint(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from reproduction.legacy.disengcd_legacy_junyi import create_junyi_diagnostic

        class SmallLegacyModel(torch.nn.Module):
            def __init__(self, args):
                super().__init__()
                from reproduction.legacy.disengcd_legacy_junyi import Model_paths as LegacyPaths
                self.FusionLayer1 = LegacyPaths('cpu', 3, 4, 3, 12, 3, [4], .8, [3, 4], 1, .9, .9)

        args = SimpleNamespace(model_name='disengcd', dataset='junyi',
                               lr=.001, alr=.0003,
                               batch_size=2, epochs=1, fold=0, weight_decay=.001)
        with patch('reproduction.legacy.disengcd_legacy_junyi.DisenGCD', SmallLegacyModel):
            with self.assertWarnsRegex(RuntimeWarning, 'initialized, not recovered'):
                model = create_junyi_diagnostic(args)
        self.assertIsInstance(model, SmallLegacyModel)
        self.assertFalse(any('_as_' in key for key in model.state_dict()))
        args.dataset = 'math1'
        with self.assertRaisesRegex(ValueError, 'restricted to Junyi'):
            create_junyi_diagnostic(args)

    def test_xes_replay_is_explicit_and_preserves_historical_sampling(self):
        from unittest.mock import patch
        import pycd.models.disengcd as module
        from reproduction.legacy.disengcd_legacy_replay import install_legacy_replay

        original = module.Op.forward
        # Importing the adapter must not change the default model behavior.
        self.assertIs(module.Op.forward, original)
        rng = random.getstate()
        try:
            with patch.object(module.Op, 'forward', original), \
                 patch.object(module.DisenGCD, '_compute_fused_embeddings'), \
                 patch.object(module.DisenGCD, '_fused_embeddings'), \
                 patch.object(module.DisenGCD, 'load_state_dict'):
                install_legacy_replay(0)
                op = module.Op(2).eval()
                x = torch.arange(6, dtype=torch.float32).reshape(3, 2)
                adjs = [torch.eye(3).to_sparse() * (i + 1) for i in range(4)]
                weights = torch.tensor([.1, .2, .3, .4])
                random.seed(17)
                selected = random.sample(range(4), 2)
                expected_rng = random.getstate()
                expected = sum(weights[i] * torch.spmm(adjs[i], x)
                               for i in range(4) if i in selected) / 2
                random.seed(17)
                self.assertTrue(torch.equal(op(x, adjs, weights), expected))
                self.assertEqual(random.getstate(), expected_rng)
        finally:
            random.setstate(rng)
        self.assertIs(module.Op.forward, original)

if __name__ == "__main__":
    unittest.main()
