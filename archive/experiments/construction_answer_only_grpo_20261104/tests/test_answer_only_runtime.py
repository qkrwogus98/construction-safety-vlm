"""CPU integration tests for answer-only GRPO; no VLM, GPU or dataset is loaded."""
from __future__ import annotations

from contextlib import ExitStack
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import assessment_ce
import batch_generation
import optimized_runtime as runtime_module
import recovery
from core import batch_advantages

_SPEC = importlib.util.spec_from_file_location(
    "answer_only_test_objective", ROOT / "tests" / "fixtures" / "objective.py"
)
OBJECTIVE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(OBJECTIVE)


def configuration(arm):
    """Keep both tested normalization variants explicit and disable CE/routing."""
    return dict(
        arm=arm, seed=20260917, prompts_per_step=2, num_generations=4,
        max_new_tokens=32, clip=.2, beta=.02, max_grad_norm=1.,
        prompt_generation_batch_size=2, sampling_seed_scheme="multi_prompt_v1",
        generation_mode="batched", assessment_ce_alpha=0.,
        assessment_localization_credit=False,
        record_generated_token_ids=True,
        advantage_batch_normalization=arm == "separate_norm",
        reward_weights=dict(assessment=1., structure=0., object_iou=0., situation_iou=0.),
    )


def capture_rng():
    """Capture all CPU generators used by this small checkpoint regression."""
    return dict(python=random.getstate(), numpy=np.random.get_state(), torch=torch.get_rng_state())


def restore_rng(state):
    """Restore CPU generators from the verified checkpoint state."""
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])


def rng_probe():
    """Draw from each CPU generator to expose missing RNG restoration."""
    return random.random(), float(np.random.random()), float(torch.rand(()))


class TinyPolicy(torch.nn.Module):
    """Use one differentiable vector instead of a pretrained multimodal model."""

    def __init__(self, reference=False):
        """Create deterministic, nonidentical policy and reference logits."""
        super().__init__()
        values = torch.tensor([.3, -.2, .6, -.4, .1, -.5], dtype=torch.float64)
        if reference:
            values = values + torch.tensor([.01, -.03, .02, -.01, .04, -.02])
        self.logits = torch.nn.Parameter(values)

    def save_pretrained(self, folder, safe_serialization=True):
        """Write fake adapter bytes solely to exercise production recovery hashes.

        This is deliberately not a real safetensors checkpoint. The temporary
        fixture's config labels its raw float64 payload, and no model loader uses it.
        """
        folder = Path(folder)
        (folder / "adapter_config.json").write_text(json.dumps({"fixture": "raw_float64_only"}))
        (folder / "adapter_model.safetensors").write_bytes(self.logits.detach().numpy().tobytes())

    def load_fixture(self, folder):
        """Load only this test's raw adapter fixture after checksum verification."""
        payload = bytearray((Path(folder) / "adapter_model.safetensors").read_bytes())
        with torch.no_grad():
            self.logits.copy_(torch.frombuffer(payload, dtype=torch.float64))


class AnswerOnlyRuntimeTests(unittest.TestCase):
    """Exercise real optimizer, normalization and recovery code with CPU doubles."""

    def setUp(self):
        """Prepare deterministic prefixes and sample IDs, and log each test start."""
        print(json.dumps({"time": datetime.now(timezone.utc).isoformat(),
                          "event": "cpu_runtime_test_started", "test": self.id()}), flush=True)
        self.rows = [dict(id="row-a", scenario="N-23", assessment="Normal", marker=1),
                     dict(id="row-b", scenario="Y-28", assessment="Abnormal", marker=2)]
        self.events = []
        self.pieces = ["prefix", " Normal", " Abnormal", " state-a", "<eos>", " state-b"]
        self.processor = SimpleNamespace(tokenizer=SimpleNamespace(decode=self.decode))
        self.backend = SimpleNamespace(prompt_inputs=self.prompt_inputs, response_log_probs=self.log_probs)
        self.runtime = (self.backend, OBJECTIVE.grpo_loss, None, None, None,
                        self.audit_scope, None, None)

    def tearDown(self):
        """Record completion without claiming GPU or real-model validation."""
        print(json.dumps({"time": datetime.now(timezone.utc).isoformat(),
                          "event": "cpu_runtime_test_finished", "test": self.id()}), flush=True)

    def decode(self, ids, **kwargs):
        """Decode fixture IDs without a tokenizer or a downloaded model."""
        return "".join(self.pieces[int(value)] for value in ids
                       if not (kwargs.get("skip_special_tokens") and int(value) == 4))

    def prompt_inputs(self, processor, row):
        """Preserve unequal prompt lengths to exercise per-image scoring."""
        return dict(input_ids=torch.tensor([[row["marker"]] * (row["marker"] + 2)]))

    def log_probs(self, model, prefix, ids, max_length):
        """Return actual differentiable token log-probabilities for the fixture."""
        self.events.append(("policy_forward" if model.logits.requires_grad else "reference_forward"))
        marker = int(prefix["input_ids"][0, 0])
        shift = torch.arange(6, dtype=torch.float64) * marker * .05
        return torch.log_softmax(model.logits + shift, dim=0)[ids]

    def audit_scope(self, *args, **kwargs):
        """Mark that the runtime reaches its normal post-backward scope audit."""
        self.events.append("gradient_audit")

    def sample_paired(self, model, processor, prefixes, max_new_tokens, count, backend, seed, seed_fn):
        """Inject actual token arrays at the generation boundary, retaining seed use."""
        self.assertEqual(len(prefixes), 2)
        self.assertEqual(count, 4)
        seed_fn(torch, seed)
        self.events.append("paired_generation")
        groups = []
        for prefix in prefixes:
            marker = int(prefix["input_ids"][0, 0])
            labels = (1, 2, 1, 2) if marker == 1 else (2, 2, 1, 1)
            samples = []
            for label in labels:
                suffix = 3 if torch.randint(0, 2, ()).item() == 0 else 5
                ids = torch.tensor([0, label, suffix, 4], dtype=torch.long)
                samples.append((ids, self.decode(ids, skip_special_tokens=True), True))
            groups.append(samples)
        return groups

    def seed_fn(self, module, seed):
        """Mimic deterministic CPU seeding without initializing CUDA."""
        random.seed(seed)
        np.random.seed(seed % (2**32))
        module.manual_seed(seed)

    def score(self, answer, row, variant):
        """Vary only inactive components while retaining identical class rewards."""
        predicted = "Abnormal" if "Abnormal" in answer else "Normal"
        odd = "state-b" in answer
        extras = (float(odd), .9 if odd else .1, .2 if predicted == "Normal" else .8)
        if variant:
            extras = tuple(1. - value for value in extras)
        return dict(assessment=float(predicted == row["assessment"]),
                    structure=extras[0], object_iou=extras[1], situation_iou=extras[2])

    def execute(self, arm, variant=0, model=None, reference=None, optimizer=None, step=1):
        """Run the unmocked optimizer window; replace only I/O and CUDA transfers."""
        model = TinyPolicy() if model is None else model
        reference = TinyPolicy(reference=True) if reference is None else reference
        reference.requires_grad_(False)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=False) if optimizer is None else optimizer
        reference_before = reference.logits.detach().clone()
        self.events = []
        native_to = torch.Tensor.to

        def cpu_to(tensor, *args, **kwargs):
            """Redirect explicit runtime CUDA transfers while preserving dtype math."""
            args = tuple("cpu" if isinstance(value, str) and value.startswith("cuda") else value for value in args)
            kwargs = dict(kwargs)
            if str(kwargs.get("device", "")).startswith("cuda"):
                kwargs["device"] = "cpu"
            return native_to(tensor, *args, **kwargs)

        def scored(answer, row, *args):
            """Supply controlled reward values at the external scorer boundary."""
            return self.score(answer, row, variant)

        def emit(event, **fields):
            """Retain runtime event names without logging fixture arrays."""
            self.events.append(event)

        forbidden = AssertionError("A must not call CE, reward routing, or the serial baseline")
        with ExitStack() as stack:
            stack.enter_context(patch.object(torch.cuda, "synchronize"))
            stack.enter_context(patch.object(torch.Tensor, "to", cpu_to))
            stack.enter_context(patch.object(batch_generation, "sample_prompt_batch", self.sample_paired))
            stack.enter_context(patch.object(runtime_module, "score_components", scored))
            for name in ("decompose_batch_contributions", "credit_loss_arguments", "baseline_window", "sample_group"):
                stack.enter_context(patch.object(runtime_module, name, side_effect=forbidden))
            stack.enter_context(patch.object(assessment_ce, "build_assessment_ce_plan", side_effect=forbidden))
            stack.enter_context(patch.object(assessment_ce, "assessment_nll", side_effect=forbidden))
            result = runtime_module.optimizer_window(model, reference, self.processor, self.rows,
                self.runtime, None, configuration(arm), dict(max_length=128), optimizer,
                step, self.seed_fn, emit)
        self.assertTrue(torch.equal(reference_before, reference.logits.detach()))
        return result, model, reference, optimizer, list(self.events)

    def test_inactive_rewards_cannot_change_update_and_no_ce_or_routing_runs(self):
        """Check both complete normalization paths through actual autograd and AdamW."""
        for arm in ("raw_sum", "separate_norm"):
            with self.subTest(arm=arm):
                first, policy_a, _, _, events_a = self.execute(arm, variant=0)
                second, policy_b, _, _, events_b = self.execute(arm, variant=1)
                self.assertNotEqual(first[0][0]["responses"][0]["rewards"], second[0][0]["responses"][0]["rewards"])
                advantages_a = [[response["advantage"] for response in row["responses"]] for row in first[0]]
                advantages_b = [[response["advantage"] for response in row["responses"]] for row in second[0]]
                self.assertEqual(advantages_a, advantages_b)
                self.assertEqual(first[1:4], second[1:4])
                self.assertTrue(torch.equal(policy_a.logits.grad, policy_b.logits.grad))
                self.assertTrue(torch.equal(policy_a.logits.detach(), policy_b.logits.detach()))
                self.assertGreater(float(policy_a.logits.grad.norm()), 0.)
                self.assertNotIn("assessment_ce", first[3])
                self.assertNotIn("assessment_localization_credit", first[3])
                self.assertTrue(all(response['generated_token_ids'] for row in first[0] for response in row['responses']))
                self.assertEqual(events_a, events_b)
                self.assertEqual(events_a.count("paired_generation"), 1)
                self.assertEqual(events_a.count("policy_forward"), 8)
                self.assertEqual(events_a.count("reference_forward"), 8)

    def test_raw_sum_matches_hand_computed_answer_only_grpo(self):
        """Guard sample-standard-deviation semantics with an independent calculation."""
        groups = [[dict(assessment=value, structure=.7, object_iou=.3, situation_iou=.8)
                   for value in (0., 0., 1., 1.)]]
        values, _, audit = batch_advantages(groups, "raw_sum", configuration("raw_sum")["reward_weights"])
        denominator = (1. / 3.) ** .5 + 1e-4
        expected = [-.5 / denominator, -.5 / denominator, .5 / denominator, .5 / denominator]
        self.assertEqual(values[0], expected)
        self.assertFalse(audit["applied"])

    def test_constant_class_rewards_zero_surrogate_but_kl_can_remain(self):
        """Avoid mistaking zero reward advantage for guaranteed zero total update."""
        groups = [[dict(assessment=1., structure=float(i % 2), object_iou=i / 4., situation_iou=1. - i / 4.)
                   for i in range(4)]]
        for arm in ("raw_sum", "separate_norm"):
            values, _, _ = batch_advantages(groups, arm, configuration(arm)["reward_weights"])
            self.assertEqual(values, [[0., 0., 0., 0.]])
            current = torch.tensor([-1., -2.], dtype=torch.float64, requires_grad=True)
            reference = current.detach() + torch.tensor([.1, -.2])
            loss, _ = OBJECTIVE.grpo_loss(current, current.detach(), reference, 0., beta=0.)
            loss.backward()
            self.assertEqual(float(loss.detach()), 0.)
            self.assertTrue(torch.equal(current.grad, torch.zeros_like(current)))
            current.grad = None
            regularized, _ = OBJECTIVE.grpo_loss(current, current.detach(), reference, 0., beta=.02)
            regularized.backward()
            self.assertGreater(float(current.grad.norm()), 0.)

    def assert_nested_equal(self, left, right):
        """Compare nested optimizer/RNG state without lossy numeric formatting."""
        if isinstance(left, torch.Tensor):
            self.assertTrue(torch.equal(left, right))
        elif isinstance(left, np.ndarray):
            self.assertTrue(np.array_equal(left, right))
        elif isinstance(left, dict):
            self.assertEqual(left.keys(), right.keys())
            for key in left:
                self.assert_nested_equal(left[key], right[key])
        elif isinstance(left, (list, tuple)):
            self.assertEqual(len(left), len(right))
            for a, b in zip(left, right):
                self.assert_nested_equal(a, b)
        else:
            self.assertEqual(left, right)

    def test_disk_checkpoint_restores_optimizer_rng_and_next_update(self):
        """Exercise real recovery in CPU memory; separate-process GPU replay is separate."""
        for arm in ("raw_sum", "separate_norm"):
            with self.subTest(arm=arm), tempfile.TemporaryDirectory(prefix="answer-only-checkpoint-") as directory:
                _, policy, reference, optimizer, _ = self.execute(arm)
                identity = "cpu-answer-only-" + arm
                checkpoint = recovery.save_checkpoint(Path(directory), policy, optimizer, 1, identity, capture_rng)
                expected_probe = rng_probe()
                expected, policy, _, optimizer, _ = self.execute(arm, model=policy,
                    reference=reference, optimizer=optimizer, step=2)
                expected_state = optimizer.state_dict()
                expected_weights = policy.logits.detach().clone()
                expected_gradient = policy.logits.grad.detach().clone()
                expected_rng = capture_rng()
                # Disturb every generator before reconstruction; reuse neither model nor optimizer.
                random.seed(31)
                np.random.seed(32)
                torch.manual_seed(33)
                recovered, step = recovery.recover_latest(Path(directory), identity)
                self.assertEqual(recovered, checkpoint)
                self.assertEqual(step, 1)
                state = torch.load(checkpoint / "state.pt", map_location="cpu", weights_only=False)
                resumed_policy = TinyPolicy()
                resumed_policy.load_fixture(checkpoint)
                resumed_optimizer = torch.optim.AdamW(resumed_policy.parameters(), lr=1e-3, foreach=False)
                resumed_optimizer.load_state_dict(state["optimizer"])
                restore_rng(state["rng"])
                self.assertEqual(rng_probe(), expected_probe)
                replay, resumed_policy, _, resumed_optimizer, _ = self.execute(arm,
                    model=resumed_policy, reference=reference, optimizer=resumed_optimizer, step=2)
                self.assertEqual(replay[:4], expected[:4])
                self.assertTrue(torch.equal(resumed_policy.logits.detach(), expected_weights))
                self.assertTrue(torch.equal(resumed_policy.logits.grad, expected_gradient))
                self.assert_nested_equal(resumed_optimizer.state_dict(), expected_state)
                self.assert_nested_equal(capture_rng(), expected_rng)
                with self.assertRaises(ValueError):
                    recovery.verify_checkpoint(checkpoint, "different-experiment")
                with (checkpoint / "state.pt").open("ab") as stream:
                    stream.write(b"corrupt")
                with self.assertRaises(ValueError):
                    recovery.verify_checkpoint(checkpoint, identity)


if __name__ == "__main__":
    unittest.main(verbosity=2)
