"""Regressions for checkpoint completeness and standard evaluation mode."""
import random

import unittest
import torch

from pycd.models.checkpoint_compat import (
    icdm_uses_legacy_graph_layers,
    require_disengcd_architecture,
)
from pycd.models.disengcd import Model_paths, Op
from pycd.models.icdm import ICDM, SAGENet


class CheckpointCompatibilityTests(unittest.TestCase):
    def test_icdm_default_serializes_layers_and_legacy_replays_seed(self):
        torch.manual_seed(42)
        modern = SAGENet(4, layers_num=2)
        torch.manual_seed(42)
        legacy = SAGENet(4, layers_num=2, legacy_graph_layers=True)
        assert modern.state_dict()
        assert not legacy.state_dict()
        for new, old in zip(modern.layers, legacy.layers):
            for key, value in new.state_dict().items():
                assert torch.equal(value, old.state_dict()[key])
        # Legacy construction must not accidentally promote omitted layers to
        # float64: the historical model kept them float32 outside module traversal.
        legacy.double()
        modern.double()
        assert next(legacy.layers[0].parameters()).dtype == torch.float32
        assert next(modern.layers[0].parameters()).dtype == torch.float64


    def test_partial_icdm_graph_state_does_not_silently_use_legacy_mode(self):
        assert icdm_uses_legacy_graph_layers({'net.stu_emb.weight': torch.zeros(1)})
        assert not icdm_uses_legacy_graph_layers({
            'net.S_C.layers.0.fc_self.weight': torch.zeros(1)})


    def test_icdm_eval_and_historical_training_entrypoint(self):
        model = ICDM(2, 2, 2, device='cpu')
        assert model.eval() is model
        assert not model.training
        assert model.train() is model
        assert model.training
        sentinel = object()
        model.fit = lambda *args, **kwargs: (args, kwargs)
        assert model.train(sentinel, 123) == ((sentinel, 123), {})
        assert model.train(np_train=sentinel) == ((), {'np_train': sentinel})


    def test_disengcd_architecture_roundtrip_and_missing_state_rejected(self):
        model = Model_paths('cpu', 3, 4, 3, 12, 3, [4], .8, [3, 4], 1, .9, .9)
        state = {'FusionLayer1.' + key: value for key, value in model.state_dict().items()}
        require_disengcd_architecture(state)
        other = Model_paths('cpu', 3, 4, 3, 12, 3, [4], .8, [3, 4], 1, .9, .9)
        other.load_state_dict(model.state_dict(), strict=True)
        for a, b in zip(model.alphas(), other.alphas()):
            assert torch.equal(a, b)
        del state['FusionLayer1._as_seq_0']
        with self.assertRaisesRegex(ValueError, 'Missing trained DisenGCD architecture state'):
            require_disengcd_architecture(state)


    def test_disengcd_eval_does_not_sample_random_operations(self):
        op = Op(2).eval()
        identity = torch.eye(3).to_sparse()
        x = torch.arange(6, dtype=torch.float32).reshape(3, 2)
        adjs = [identity * (i + 1) for i in range(4)]
        weights = torch.tensor([.1, .2, .3, .4])
        random.seed(1)
        first = op(x, adjs, weights)
        random.seed(900)
        assert torch.equal(first, op(x, adjs, weights))

    def test_disengcd_factory_separates_architecture_optimizer(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from pycd.models.init_model import create_model

        class SmallDisenGCD(torch.nn.Module):
            def __init__(self, args):
                super().__init__()
                self.FusionLayer1 = Model_paths('cpu', 3, 4, 3, 12, 3, [4], .8, [3, 4], 1, .9, .9)
                self.output = torch.nn.Linear(3, 1)

        args = SimpleNamespace(model_name='disengcd', lr=.001, alr=.0003,
                               batch_size=2, epochs=1, fold=0, weight_decay=.001)
        with patch('pycd.models.disengcd.DisenGCD', SmallDisenGCD):
            model, _, optimizers = create_model(args, 3, 3, 3)
        groups = [{id(p) for group in opt.param_groups for p in group['params']}
                  for opt in optimizers]
        self.assertFalse(groups[0] & groups[1])
        self.assertEqual(groups[1], {id(p) for p in model.FusionLayer1.alphas()})
        self.assertEqual(groups[0] | groups[1], {id(p) for p in model.parameters()})

    @staticmethod
    def _small_disengcd_checkpoint_model():
        from pycd.models.disengcd import DisenGCD
        # Exercise the actual model loader without constructing dataset graphs.
        model = DisenGCD.__new__(DisenGCD)
        torch.nn.Module.__init__(model)
        model.FusionLayer1 = Model_paths('cpu', 3, 4, 3, 12, 3, [4], .8, [3, 4], 1, .9, .9)
        model.output = torch.nn.Linear(3, 1)
        model._eval_fused_cache = object()
        return model

    def test_disengcd_incomplete_load_is_rejected_before_mutation(self):
        model = self._small_disengcd_checkpoint_model()
        before = {k: v.clone() for k, v in model.state_dict().items()}
        incomplete = {k: v.clone() + 1 for k, v in before.items()}
        del incomplete['FusionLayer1._as_seq_0']
        cache = model._eval_fused_cache
        for strict in (True, False):
            with self.assertRaisesRegex(ValueError, 'Missing trained DisenGCD architecture state'):
                model.load_state_dict(incomplete, strict=strict)
            for key, value in model.state_dict().items():
                self.assertTrue(torch.equal(value, before[key]))
            self.assertIs(model._eval_fused_cache, cache)

    def test_disengcd_saved_learned_architecture_roundtrip(self):
        import io
        source = self._small_disengcd_checkpoint_model()
        with torch.no_grad():
            for p in source.FusionLayer1.alphas():
                p.add_(.75)  # Stand in for an update to learned architecture.
        buffer = io.BytesIO()
        torch.save(source.state_dict(), buffer)
        buffer.seek(0)
        state = torch.load(buffer, map_location='cpu', weights_only=True)
        target = self._small_disengcd_checkpoint_model()
        result = target.load_state_dict(state, strict=True)
        self.assertEqual(result.missing_keys, [])
        self.assertEqual(result.unexpected_keys, [])
        self.assertIsNone(target._eval_fused_cache)
        for key, value in source.state_dict().items():
            self.assertTrue(torch.equal(value, target.state_dict()[key]))

    def test_legacy_disengcd_requires_explicit_junyi_flag(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from pycd.models.init_model import create_model

        class SmallLegacyModel(torch.nn.Module):
            def __init__(self, args):
                super().__init__()
                from pycd.models.disengcd_legacy_junyi import Model_paths as LegacyPaths
                self.FusionLayer1 = LegacyPaths('cpu', 3, 4, 3, 12, 3, [4], .8, [3, 4], 1, .9, .9)

        args = SimpleNamespace(model_name='disengcd', dataset='junyi',
                               disengcd_legacy_junyi=True, lr=.001, alr=.0003,
                               batch_size=2, epochs=1, fold=0, weight_decay=.001)
        with patch('pycd.models.disengcd_legacy_junyi.DisenGCD', SmallLegacyModel):
            with self.assertWarnsRegex(RuntimeWarning, 'initialized, not recovered'):
                model, _, _ = create_model(args, 3, 3, 3)
        self.assertIsInstance(model, SmallLegacyModel)
        self.assertFalse(any('_as_' in key for key in model.state_dict()))
        args.dataset = 'math1'
        with self.assertRaisesRegex(ValueError, 'restricted to Junyi'):
            create_model(args, 3, 3, 3)

    def test_xes_replay_is_explicit_and_preserves_historical_sampling(self):
        from unittest.mock import patch
        import pycd.models.disengcd as module
        from pycd.models.disengcd_legacy_replay import install_legacy_replay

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
