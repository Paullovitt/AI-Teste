import unittest
import torch

from memory_transformer import ByteTransformer, TransformerConfig
from dimensional_routing_transformer import RoutingConfig, RoutedByteTransformer, dimensional_route_indices


class DimensionalRoutingTests(unittest.TestCase):
    def setUp(self):
        self.config = TransformerConfig(
            d_model=64, n_heads=4, n_layers=2, d_ff=128,
            sequence_length=16, memory_length=8, memory_adapter_layers=(1,)
        )

    def _base_state(self):
        torch.manual_seed(11)
        return ByteTransformer(self.config, use_memory=False).eval().state_dict()

    def test_dense_routed_is_numerically_same_as_original(self):
        torch.manual_seed(11)
        original = ByteTransformer(self.config, use_memory=False).eval()
        routed = RoutedByteTransformer(self.config, RoutingConfig(ffn_block_size=32, moe_experts=4, moe_active_experts=4)).eval()
        routed.load_base_state_dict(original.state_dict())
        x = torch.randint(1, 257, (2, 16))
        with torch.inference_mode():
            expected = original(x)
            actual = routed(x)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    def test_dimensional_indices_are_strictly_causal(self):
        x = torch.tensor([[10, 20, 10, 20, 10, 20, 30, 40]])
        cfg = RoutingConfig(attention_mode="hybrid", local_window=2, global_k=3, ffn_block_size=32, moe_experts=4, moe_active_experts=4)
        indices, valid, stats = dimensional_route_indices(x, cfg)
        for pos in range(x.size(1)):
            selected = indices[0, pos][valid[0, pos]]
            self.assertTrue(bool(torch.all(selected <= pos)))
        self.assertLess(stats["selected_vs_dense_causal_pct"], 100.0)

    def test_block_sparse_reduces_active_ffn(self):
        routed = RoutedByteTransformer(
            self.config,
            RoutingConfig(ffn_mode="block_sparse", ffn_block_size=32, ffn_active_fraction=0.5, moe_experts=4, moe_active_experts=4),
        ).eval()
        routed.load_base_state_dict(self._base_state())
        with torch.inference_mode():
            out = routed(torch.randint(1, 257, (1, 16)))
        self.assertEqual((1, 16, 257), tuple(out.shape))
        self.assertAlmostEqual(0.5, routed.last_routing_stats["ffn_active_fraction_mean"])

    def test_block_router_runs_with_reduced_dimensions(self):
        routed = RoutedByteTransformer(
            self.config,
            RoutingConfig(
                attention_mode="block_router", local_window=4,
                attention_block_size=4, attention_global_blocks=2,
                router_dimensions=4, ffn_block_size=32,
                moe_experts=4, moe_active_experts=4,
            ),
        ).eval()
        routed.load_base_state_dict(self._base_state())
        with torch.inference_mode():
            out = routed(torch.randint(1, 257, (1, 16)))
        self.assertEqual((1, 16, 257), tuple(out.shape))
        self.assertLess(routed.last_routing_stats["router_dimension_pct"], 100.0)

    def test_predicted_mask_preserves_shape(self):
        routed = RoutedByteTransformer(
            self.config,
            RoutingConfig(
                ffn_mode="predicted_mask", ffn_block_size=32,
                ffn_active_fraction=0.75, moe_experts=4, moe_active_experts=4,
            ),
        ).eval()
        routed.load_base_state_dict(self._base_state())
        with torch.inference_mode():
            out = routed(torch.randint(1, 257, (1, 16)))
        self.assertEqual((1, 16, 257), tuple(out.shape))
        self.assertAlmostEqual(0.75, routed.last_routing_stats["ffn_active_fraction_mean"])

    def test_moe_reduces_active_experts(self):
        routed = RoutedByteTransformer(
            self.config,
            RoutingConfig(ffn_mode="moe", ffn_block_size=32, moe_experts=4, moe_active_experts=2),
        ).eval()
        routed.load_base_state_dict(self._base_state())
        with torch.inference_mode():
            routed(torch.randint(1, 257, (1, 16)))
        self.assertAlmostEqual(0.5, routed.last_routing_stats["ffn_active_fraction_mean"])


if __name__ == "__main__":
    unittest.main()
