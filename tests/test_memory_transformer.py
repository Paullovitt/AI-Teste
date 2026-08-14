import unittest

import torch

from memory_transformer import ByteTransformer, TransformerConfig
from prepare_portuguese_memory_dataset import byte_tokens, normalize_text, record_parts
from train_original_vs_v3_memory_transformer import make_batch, paired_loss_analysis


class MemoryTransformerTests(unittest.TestCase):
    """Valida arquitetura, adaptação e controles usados no comparativo."""

    def setUp(self):
        self.config = TransformerConfig(
            d_model=64,
            n_heads=4,
            n_layers=2,
            d_ff=128,
            sequence_length=16,
            memory_length=8,
            memory_adapter_layers=(1,),
        )

    def test_forward_shapes_with_and_without_memory(self):
        tokens = torch.randint(1, 257, (2, 16))
        memories = torch.randint(1, 257, (2, 8))
        baseline = ByteTransformer(self.config, use_memory=False)
        adapted = ByteTransformer(self.config, use_memory=True)

        self.assertEqual((2, 16, 257), tuple(baseline(tokens).shape))
        self.assertEqual((2, 16, 257), tuple(adapted(tokens, memories).shape))
        self.assertEqual((2, 16, 257), tuple(adapted(tokens, None).shape))

    def test_empty_retrieval_is_equivalent_to_disabled_memory(self):
        """Um miss da V3 não pode alterar a saída causal do modelo."""
        torch.manual_seed(9)
        model = ByteTransformer(self.config, use_memory=True).eval()
        tokens = torch.randint(1, 257, (2, 16))
        empty_memory = torch.zeros((2, 8), dtype=torch.long)
        with torch.inference_mode():
            disabled = model(tokens, None)
            empty = model(tokens, empty_memory)
        torch.testing.assert_close(empty, disabled)

    def test_adapter_adds_parameters_and_finite_gate(self):
        baseline = ByteTransformer(self.config, use_memory=False)
        adapted = ByteTransformer(self.config, use_memory=True)

        self.assertGreater(
            adapted.parameter_counts()["total"], baseline.parameter_counts()["total"]
        )
        gate = torch.sigmoid(adapted.memory_adapters["1"].gate_logit)
        self.assertGreater(float(gate.detach()), 0.0)
        self.assertLess(float(gate.detach()), 1.0)

    def test_shared_base_weights_can_be_loaded_exactly(self):
        torch.manual_seed(7)
        baseline = ByteTransformer(self.config, use_memory=False)
        state = {name: value.clone() for name, value in baseline.state_dict().items()}
        adapted = ByteTransformer(self.config, use_memory=True)
        missing, unexpected = adapted.load_state_dict(state, strict=False)

        self.assertFalse(unexpected)
        self.assertTrue(all(name.startswith("memory_") for name in missing))
        self.assertTrue(
            torch.equal(
                baseline.token_embedding.weight, adapted.token_embedding.weight
            )
        )

    def test_batch_masks_query_prefix_for_both_modes(self):
        sequences = torch.arange(34, dtype=torch.long).reshape(2, 17)
        memories = torch.ones((2, 8), dtype=torch.long)
        split = {"targets": sequences, "memories": memories}
        indices = torch.tensor([0, 1])

        _, baseline_labels, baseline_memory = make_batch(
            split, indices, query_length=4, device=torch.device("cpu"), memory_mode="none"
        )
        _, memory_labels, memory_tokens = make_batch(
            split,
            indices,
            query_length=4,
            device=torch.device("cpu"),
            memory_mode="correct",
        )

        self.assertTrue(torch.equal(baseline_labels, memory_labels))
        self.assertTrue(torch.all(baseline_labels[:, :3].eq(-100)))
        self.assertIsNone(baseline_memory)
        self.assertIsNotNone(memory_tokens)

    def test_byte_tokenizer_preserves_utf8_and_padding(self):
        tokens = byte_tokens("ação", 12)
        raw = bytes((tokens[tokens > 0] - 1).astype("uint8"))

        self.assertEqual("ação", raw.decode("utf-8"))
        self.assertTrue((tokens[len("ação".encode("utf-8")) :] == 0).all())

    def test_normalization_and_memory_id_parser(self):
        self.assertEqual("Olá mundo\n\nFim", normalize_text("Olá\t mundo\n\n\nFim"))
        self.assertEqual((12, 8), record_parts("d12-c8"))
        with self.assertRaises(ValueError):
            record_parts("formato-inválido")

    def test_paired_loss_analysis_reports_candidate_direction(self):
        analysis = paired_loss_analysis([2.0, 3.0, 4.0], [1.0, 2.0, 3.0])

        self.assertLess(analysis["mean_loss_delta"], 0)
        self.assertLess(analysis["estimated_ppl_change_pct"], 0)
        self.assertEqual(100.0, analysis["candidate_better_examples_pct"])


if __name__ == "__main__":
    unittest.main()
