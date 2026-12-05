"""CPU contracts for exact EOS handling, prompt boundaries and shifted likelihoods."""
import importlib.util
import json
from pathlib import Path
import tempfile
import types
import unittest


_PATH = Path(__file__).resolve().parents[1] / "runtime.py"
_SPEC = importlib.util.spec_from_file_location("vest_runtime_contract", _PATH)
runtime = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(runtime)

try:
    import torch
except ImportError:
    torch = None


class RuntimePureContracts(unittest.TestCase):
    """Verify alignment and padding contracts without constructing a model runtime."""

    def test_first_eos_included_later_eos_and_padding_removed(self):
        """pad == EOS must not extend a finished answer's optimization range."""
        self.assertEqual(runtime.trim_completion([7, 8, 2, 2, 2], [2, 3]), ([7, 8, 2], True))
        self.assertEqual(runtime.trim_completion([3, 9, 2], [2, 3]), ([3], True))

    def test_no_eos_keeps_the_budget_limited_response(self):
        """An unfinished response remains inspectable rather than inventing an EOS."""
        self.assertEqual(runtime.trim_completion([7, 8], 2), ([7, 8], False))
        with self.assertRaises(ValueError):
            runtime.trim_completion([7], None)

    def test_one_token_response_is_predicted_by_last_prompt_token(self):
        """The terminal prompt logit predicts even a response containing only EOS."""
        plan = runtime.response_alignment(3, 1, 4)
        self.assertEqual(plan["prediction_positions"], [2])
        self.assertEqual(plan["target_positions"], [3])
        self.assertEqual(plan["logits_to_keep"], 2)

    def test_multiple_response_tokens_are_shifted_once(self):
        """Suffix slicing must retain the prompt-to-first-answer prediction."""
        plan = runtime.response_alignment(4, 3, 7)
        self.assertEqual(plan["prediction_positions"], [3, 4, 5])
        self.assertEqual(plan["target_positions"], [4, 5, 6])
        self.assertEqual(plan["logits_to_keep"], 4)

    def test_context_caps_fail_without_truncation(self):
        """A too-long image/answer sequence must never become an altered training target."""
        with self.assertRaises(ValueError):
            runtime.response_alignment(4, 4, 7)
        with self.assertRaises(ValueError):
            runtime.response_alignment(0, 1, 7)

    def test_sft_answer_boundary_requires_official_strict_prefix(self):
        """Approximate string matching cannot decide which tokens receive supervised CE."""
        self.assertEqual(runtime.strict_answer_boundary([1, 2], [1, 2, 9, 3], 4), 2)
        for prefix, full, cap in (([1, 2], [1, 9, 2, 3], 4), ([1], [1], 4), ([1], [1, 2], 1)):
            with self.assertRaises(ValueError):
                runtime.strict_answer_boundary(prefix, full, cap)

    def test_loaded_adapter_dropout_is_rejected_without_silent_override(self):
        """A resumed policy cannot quietly change dropout relative to its checkpoint."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            metadata = {"base_model_name_or_path": "Qwen/Qwen3-VL-4B-Instruct", "peft_type": "LORA",
                        "lora_dropout": 0.0, "bias": "none", "modules_to_save": None,
                        "r": 16, "lora_alpha": 32}
            (path / "adapter_config.json").write_text(json.dumps(metadata))
            (path / "adapter_model.safetensors").write_bytes(b"dummy CPU contract fixture")
            config = {"model_path": "/pinned/qwen3vl", "lora_rank": 16, "lora_alpha": 32}
            self.assertEqual(runtime._validate_adapter(path, config), path.resolve())
            metadata["lora_dropout"] = 0.1
            (path / "adapter_config.json").write_text(json.dumps(metadata))
            with self.assertRaises(ValueError):
                runtime._validate_adapter(path, config)

    def test_loaded_adapter_rank_and_alpha_must_match_declared_settings(self):
        """A loaded adapter must not silently override the run's recorded LoRA size."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            metadata = {"base_model_name_or_path": "Qwen/Qwen3-VL-4B-Instruct", "peft_type": "LORA",
                        "lora_dropout": 0.0, "bias": "none", "modules_to_save": None,
                        "r": 16, "lora_alpha": 32}
            (path / "adapter_model.safetensors").write_bytes(b"dummy CPU contract fixture")
            config = {"model_path": "/pinned/qwen3vl", "lora_rank": 16, "lora_alpha": 32}
            for field, value in (("r", 32), ("lora_alpha", 64), ("r", True)):
                with self.subTest(field=field, value=value):
                    (path / "adapter_config.json").write_text(json.dumps({**metadata, field: value}))
                    with self.assertRaisesRegex(ValueError, "rank/alpha differs"):
                        runtime._validate_adapter(path, config)

    def test_loaded_adapter_rejects_per_layer_rank_and_alpha_patterns(self):
        """Matching global values cannot conceal unsupported per-layer LoRA changes."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            metadata = {"base_model_name_or_path": "Qwen/Qwen3-VL-4B-Instruct", "peft_type": "LORA",
                        "lora_dropout": 0.0, "bias": "none", "modules_to_save": None,
                        "r": 16, "lora_alpha": 32, "rank_pattern": {}, "alpha_pattern": {}}
            (path / "adapter_model.safetensors").write_bytes(b"dummy CPU contract fixture")
            config = {"model_path": "/pinned/qwen3vl", "lora_rank": 16, "lora_alpha": 32}
            (path / "adapter_config.json").write_text(json.dumps(metadata))
            self.assertEqual(runtime._validate_adapter(path, config), path.resolve())
            for field in ("rank_pattern", "alpha_pattern"):
                with self.subTest(field=field):
                    changed = {**metadata, field: {"language_model.layers.0.q_proj": 32}}
                    (path / "adapter_config.json").write_text(json.dumps(changed))
                    with self.assertRaisesRegex(ValueError, "patterns are unsupported"):
                        runtime._validate_adapter(path, config)

    def test_loaded_adapter_must_match_pinned_backbone(self):
        """Another base model's adapter must fail before reserving GPU memory."""
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)
            (path / "adapter_config.json").write_text(json.dumps({
                "base_model_name_or_path": "other/model", "peft_type": "LORA", "lora_dropout": 0.0}))
            with self.assertRaises(ValueError):
                runtime._validate_adapter(path, {"model_path": "/pinned/qwen3vl"})


@unittest.skipIf(torch is None, "Torch unavailable: pure token-contract tests still execute")
class RuntimeLikelihoodContracts(unittest.TestCase):
    """Exercise the real runtime method against small CPU modules, without GPU/model load."""

    def setUp(self):
        """Construct tiny logits models with independent trainable/frozen parameters."""
        class TinyModel(torch.nn.Module):
            """Return causal logits with the same suffix-selection contract as Qwen."""
            def __init__(self):
                """Allocate a deterministic token-to-vocabulary linear lookup table."""
                super().__init__()
                self.table = torch.nn.Parameter(torch.arange(25, dtype=torch.float32).reshape(5, 5) / 11)
                self.model = types.SimpleNamespace(rope_deltas=object())
                self.last_keep = None

            def forward(self, input_ids, attention_mask, use_cache, logits_to_keep, **unused):
                """Select the requested final logits without constructing prompt-wide logits."""
                self.last_keep = logits_to_keep
                return types.SimpleNamespace(logits=self.table[input_ids[:, -logits_to_keep:]])

        self.engine = runtime.VestRuntime.__new__(runtime.VestRuntime)
        self.engine.torch, self.engine.device = torch, torch.device("cpu")
        self.engine.config, self.engine._closed = {"max_length": 20}, False
        self.engine.model, self.engine.reference = TinyModel(), TinyModel().requires_grad_(False)
        self.prefix = {"input_ids": torch.tensor([[0, 1, 2]]), "attention_mask": torch.ones(1, 3, dtype=torch.long),
                       "mm_token_type_ids": torch.tensor([[0, 1, 0]])}
        self.ids = torch.tensor([3, 4, 2])

    def test_response_likelihood_matches_manually_shifted_full_logits(self):
        """The optimized suffix calculation must match a straightforward CPU oracle."""
        actual = self.engine.response_log_probs(self.prefix, self.ids)
        predicting_ids = torch.tensor([2, 3, 4])
        expected = torch.log_softmax(self.engine.model.table[predicting_ids], dim=-1).gather(1, self.ids[:, None])[:, 0]
        torch.testing.assert_close(actual, expected)
        self.assertEqual(actual.dtype, torch.float32)
        self.assertEqual(self.engine.model.last_keep, 4)
        self.assertIsNone(self.engine.model.model.rope_deltas)
        (-actual.mean()).backward()
        self.assertIsNotNone(self.engine.model.table.grad)

    def test_reference_likelihood_cannot_produce_gradients(self):
        """Fixed SFT reference likelihoods must remain constants in the GRPO objective."""
        actual = self.engine.response_log_probs(self.prefix, self.ids, reference=True)
        self.assertFalse(actual.requires_grad)
        self.assertIsNone(self.engine.reference.table.grad)
        self.assertIsNone(self.engine.reference.model.rope_deltas)

    def test_exact_completion_ids_and_multimodal_token_types_are_preserved(self):
        """Likelihood inputs append text token types while retaining the image prefix."""
        batch, completion, plan = self.engine._full_inputs(self.prefix, self.ids)
        self.assertEqual(batch["input_ids"].tolist(), [[0, 1, 2, 3, 4, 2]])
        self.assertEqual(batch["mm_token_type_ids"].tolist(), [[0, 1, 0, 0, 0, 0]])
        self.assertEqual(completion.tolist(), [3, 4, 2])
        self.assertEqual(plan["full_tokens"], 6)

    def test_trim_cpu_tensor_does_not_change_eos_contract(self):
        """Tensor slicing and pure-list slicing must agree on the same first EOS."""
        result, terminated = runtime.trim_completion(torch.tensor([1, 2, 2, 0]), 2)
        self.assertEqual(result.tolist(), [1, 2])
        self.assertTrue(terminated)


if __name__ == "__main__":
    unittest.main()
