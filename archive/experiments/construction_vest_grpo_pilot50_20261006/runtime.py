"""Isolated single-image Qwen3-VL runtime for source-short VEST SFT and GRPO.

Torch, Transformers and PEFT are imported only when a GPU runtime is created.
The helpers remain usable by CPU contract tests without loading model weights.
This module never imports the project's generic ``common`` or ``modeling``
modules: their identical filenames belong to different experiments.
"""
from __future__ import annotations

import inspect
import gc
import hashlib
import json
import os
from pathlib import Path
import random
from typing import Any


def eos_values(eos_ids):
    """Normalize the model's one-or-many EOS IDs and reject a missing terminator."""
    values = eos_ids if isinstance(eos_ids, (list, tuple, set)) else [eos_ids]
    if not values or any(value is None for value in values):
        raise ValueError("A nonempty model EOS token contract is required")
    return {int(value) for value in values}


def trim_completion(tokens, eos_ids):
    """Keep the first EOS itself and discard later padding, including pad == EOS."""
    endings = eos_values(eos_ids)
    for index, token in enumerate(tokens):
        if int(token) in endings:
            return tokens[:index + 1], True
    return tokens, False


def response_alignment(prefix_tokens, completion_tokens, max_length):
    """Describe the final logits needed to predict every response token correctly.

    With P prompt tokens and T response tokens, response targets occupy P..P+T-1.
    Their predicting logits occupy P-1..P+T-2. Asking Qwen for T+1 final logits
    and dropping the last one therefore aligns all T targets, including EOS.
    """
    if prefix_tokens < 1 or completion_tokens < 1:
        raise ValueError("Prompt and completion must both contain tokens")
    if prefix_tokens + completion_tokens > max_length:
        raise ValueError("Full sequence exceeds context cap; no truncation performed")
    return {
        "full_tokens": prefix_tokens + completion_tokens,
        "logits_to_keep": completion_tokens + 1,
        "prediction_positions": list(range(prefix_tokens - 1, prefix_tokens + completion_tokens - 1)),
        "target_positions": list(range(prefix_tokens, prefix_tokens + completion_tokens)),
    }


def strict_answer_boundary(prefix_ids, full_ids, max_length):
    """Verify official prompt tokens are a strict prefix before masking SFT labels."""
    prefix_ids, full_ids = list(prefix_ids), list(full_ids)
    if not prefix_ids or len(prefix_ids) >= len(full_ids) or full_ids[:len(prefix_ids)] != prefix_ids:
        raise ValueError("Official generation prompt is not a strict token prefix of the full conversation")
    if len(full_ids) > max_length:
        raise ValueError("SFT conversation exceeds context cap; no truncation performed")
    return len(prefix_ids)


def reset_rope(model):
    """Clear Qwen's cached multimodal position offsets between independent images."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    inner = getattr(base, "model", None)
    if inner is not None and hasattr(inner, "rope_deltas"):
        inner.rope_deltas = None


def _validate_adapter(adapter, config):
    """Reject incompatible base models, dropout and nonstandard adapter scopes."""
    folder = Path(adapter).resolve()
    metadata = json.loads((folder / "adapter_config.json").read_text())
    source = str(metadata.get("base_model_name_or_path", ""))
    expected = str(config["model_path"])
    # The public model ID and its pinned local snapshot denote the same backbone.
    allowed = {expected, str(Path(expected).resolve()), config.get("base_model_id", "Qwen/Qwen3-VL-4B-Instruct")}
    if source not in allowed:
        raise ValueError("Adapter base_model_name_or_path does not match the pinned Qwen3-VL-4B backbone")
    if metadata.get("peft_type") != "LORA" or float(metadata.get("lora_dropout", 0)) != 0:
        raise ValueError("Only zero-dropout LoRA adapters are supported")
    if metadata.get("bias", "none") != "none" or metadata.get("modules_to_save"):
        raise ValueError("Adapter must contain language projection LoRA only, without bias/modules_to_save")
    if metadata.get("use_dora", False):
        raise ValueError("DoRA is outside the frozen language-only LoRA contract")
    if (type(metadata.get("r")) is not int or metadata["r"] != config["lora_rank"]
            or type(metadata.get("lora_alpha")) not in (int, float)
            or metadata["lora_alpha"] != config["lora_alpha"]):
        raise ValueError("Adapter rank/alpha differs from the declared LoRA configuration")
    if metadata.get("rank_pattern") or metadata.get("alpha_pattern"):
        raise ValueError("Per-layer LoRA rank/alpha patterns are unsupported")
    if not any(folder.glob("adapter_model*.safetensors")):
        raise FileNotFoundError("Adapter safetensors are missing")
    return folder


class VestRuntime:
    """Own one trainable language-only policy and an optional frozen VEST SFT ref."""

    def __init__(self, config, stage, initial_adapter=None, log=None):
        """Load a pinned local BF16 backbone and enforce Flash-only SDPA explicitly."""
        config = dict(config)
        if "max_length" not in config and "max_context_tokens" in config:
            config["max_length"] = config["max_context_tokens"]
        if "reference_adapter" not in config and config.get("reference_adapter_path"):
            config["reference_adapter"] = config["reference_adapter_path"]
        if int(config["max_length"]) < 2 or int(config["max_new_tokens"]) < 1:
            raise ValueError("Context and answer token budgets must be positive")
        if stage not in ("sft", "grpo"):
            raise ValueError("stage must be sft or grpo")
        if float(config["lora_dropout"]) != 0:
            raise ValueError("Nonzero LoRA dropout would change sampled/current policy likelihoods")
        if not 0 < float(config["cuda_memory_fraction"]) <= 1:
            raise ValueError("cuda_memory_fraction must be in (0, 1]")
        if not 0 < int(config["min_pixels"]) <= int(config["max_pixels"]):
            raise ValueError("Invalid image pixel budget")
        if stage == "grpo" and initial_adapter is None:
            raise ValueError("GRPO requires a completed VEST SFT adapter")
        self.config, self.stage, self.log = dict(config), stage, log
        self._closed = False
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        import numpy as np
        import torch
        from peft import LoraConfig, PeftModel, get_peft_model
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        self.torch, self.device = torch, torch.device("cuda:0")
        if not torch.cuda.is_available() or torch.cuda.device_count() != 1 or not torch.cuda.is_bf16_supported():
            raise ValueError("Expose exactly one BF16-capable CUDA GPU")
        torch.cuda.set_per_process_memory_fraction(float(config["cuda_memory_fraction"]), 0)
        random.seed(int(config["seed"])); np.random.seed(int(config["seed"]) % (2**32))
        torch.manual_seed(int(config["seed"])); torch.cuda.manual_seed_all(int(config["seed"]))
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cuda.enable_flash_sdp(True)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(False)
        torch.backends.cuda.enable_cudnn_sdp(False)
        if "logits_to_keep" not in inspect.signature(Qwen3VLForConditionalGeneration.forward).parameters:
            raise RuntimeError("Pinned Transformers lacks efficient Qwen response-only logits_to_keep")
        self._emit("runtime_loading", stage=stage, dtype="bfloat16", attention="sdpa_flash_only",
                   gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda,
                   torch_version=torch.__version__, deterministic_algorithms=True,
                   determinism_limit="Strict mode may reject unsupported kernels; cross-hardware equality is not promised")
        self.processor = AutoProcessor.from_pretrained(config["model_path"], local_files_only=True)
        self.processor.image_processor.size = {"shortest_edge": int(config["min_pixels"]),
                                               "longest_edge": int(config["max_pixels"])}
        self.processor.tokenizer.padding_side = "right"
        base = self._load_backbone(Qwen3VLForConditionalGeneration)
        base.requires_grad_(False)
        if initial_adapter is None:
            targets = [name for name, module in base.named_modules()
                       if "language_model.layers." in name and isinstance(module, torch.nn.Linear)
                       and name.rsplit(".", 1)[-1] in ("q_proj", "k_proj", "v_proj", "o_proj")]
            if not targets or any("visual" in name for name in targets):
                raise ValueError("Cannot identify explicit language attention projection targets")
            self.model = get_peft_model(base, LoraConfig(
                r=int(config["lora_rank"]), lora_alpha=int(config["lora_alpha"]),
                lora_dropout=0.0, target_modules=targets, bias="none", task_type="CAUSAL_LM"))
        else:
            adapter = _validate_adapter(initial_adapter, config)
            self.model = PeftModel.from_pretrained(base, str(adapter), is_trainable=True)
        self.model = self.model.to(self.device)
        self.model.config.use_cache = False
        self.model.enable_input_require_grads()
        if bool(config["gradient_checkpointing"]):
            self.model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        else:
            self.model.gradient_checkpointing_disable()
        self.reference = None
        if stage == "grpo":
            # A resumed policy is allowed, but the reference must remain original SFT.
            reference_adapter = _validate_adapter(config.get("reference_adapter", initial_adapter), config)
            reference_base = self._load_backbone(Qwen3VLForConditionalGeneration)
            self.reference = PeftModel.from_pretrained(reference_base, str(reference_adapter), is_trainable=False)
            self.reference = self.reference.to(self.device).eval()
            self.reference.requires_grad_(False)
            self.reference.config.use_cache = False
        for named_model in (self.model, self.reference):
            if named_model is None:
                continue
            for module in named_model.modules():
                if isinstance(module, torch.nn.Dropout) and module.p != 0:
                    raise ValueError("Model contains nonzero dropout; refusing a silent policy change")
        self.model.train()
        self._emit("runtime_ready", stage=stage, scope=self.scope_audit(),
                   reference_frozen=self.reference is None or not any(p.requires_grad for p in self.reference.parameters()),
                   gradient_checkpointing=bool(config["gradient_checkpointing"]))

    def _emit(self, name, **details):
        """Send structured runtime progress through the caller's persisted event logger."""
        if self.log is None:
            print(json.dumps({"event": name, **details}, ensure_ascii=False, allow_nan=False), flush=True)
        else:
            self.log(name, **details)

    def _load_backbone(self, model_class):
        """Load only local weights; no download, quantization or hidden attention fallback."""
        return model_class.from_pretrained(self.config["model_path"], local_files_only=True,
                                          dtype=self.torch.bfloat16, attn_implementation="sdpa")

    def _check_open(self):
        """Reject accidental reuse after GPU resources have been released."""
        if self._closed:
            raise RuntimeError("VEST runtime is closed")

    def _image(self, row):
        """Hash declared source bytes before decoding the unchanged raster/EXIF policy."""
        from PIL import Image
        expected = row.get("image_sha256")
        if not isinstance(expected, str) or len(expected) != 64:
            raise ValueError(f"A declared image SHA256 is required: {row['id']}")
        # Hash and decode from the same descriptor. A pathname replacement
        # between the operations cannot swap the file we are inspecting.
        with Path(row["image"]).open("rb") as stream:
            digest = hashlib.sha256()
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
            if digest.hexdigest() != expected:
                raise ValueError(f"Image bytes changed: {row['id']}")
            stream.seek(0)
            with Image.open(stream) as source:
                orientation = int(source.getexif().get(274, 1))
                if orientation != int(row.get("exif_orientation", 1)):
                    raise ValueError(f"Image orientation changed: {row['id']}")
                if orientation != 1 and row.get("image_orientation_policy") != "stored_pixels_no_exif":
                    raise ValueError(f"Unaudited rotated raster: {row['id']}")
                if "width" in row and "height" in row and source.size != (int(row["width"]), int(row["height"])):
                    raise ValueError(f"Image dimensions changed: {row['id']}")
                result = Image.new("RGB", source.size)
                result.paste(source.convert("RGB"))
        return result

    def _messages(self, row, answer=False):
        """Place only image and approved question in the policy's user message."""
        prompt = row["prompt"]
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("A nonempty approved VEST prompt is required")
        result = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
        if answer:
            if not isinstance(row.get("answer"), str) or not row["answer"].strip():
                raise ValueError("SFT requires a source-derived assistant target")
            result.append({"role": "assistant", "content": row["answer"]})
        return result

    def prefix(self, row):
        """Encode image plus question only; no scenario, GT boxes or target answer."""
        self._check_open()
        prompt = self.processor.apply_chat_template(self._messages(row), tokenize=False, add_generation_prompt=True)
        batch = self.processor(text=[prompt], images=[self._image(row)], return_tensors="pt", padding=False)
        if batch["input_ids"].shape[1] + int(self.config["max_new_tokens"]) > int(self.config["max_length"]):
            raise ValueError(f"Prompt plus generation exceeds context cap: {row['id']}; no truncation performed")
        return {key: value.to(self.device) for key, value in batch.items()}

    def _full_inputs(self, prefix, completion_ids):
        """Append exact sampled IDs and preserve multimodal tensors without re-tokenizing."""
        torch = self.torch
        completion = completion_ids.to(device=self.device, dtype=torch.long)
        if completion.ndim != 1:
            raise ValueError("completion_ids must be a one-dimensional token vector")
        if prefix["input_ids"].ndim != 2 or prefix["input_ids"].shape[0] != 1:
            raise ValueError("Only one image/prompt per likelihood forward is supported")
        alignment = response_alignment(prefix["input_ids"].shape[1], len(completion), int(self.config["max_length"]))
        batch = {key: value.to(self.device) for key, value in prefix.items()
                 if key in ("pixel_values", "image_grid_thw")}
        ids = torch.cat((prefix["input_ids"].to(self.device), completion[None]), dim=1)
        batch.update(input_ids=ids, attention_mask=torch.ones_like(ids))
        if "mm_token_type_ids" in prefix:
            batch["mm_token_type_ids"] = torch.cat((prefix["mm_token_type_ids"].to(self.device),
                                                    torch.zeros_like(completion)[None]), dim=1)
        return batch, completion, alignment

    def response_log_probs(self, prefix, completion_ids, reference=False):
        """Return correctly shifted FP32 response log probabilities, including EOS.

        The policy path retains gradients. The fixed-reference path explicitly
        disables gradients. Full-prompt vocabulary logits are never materialized.
        """
        self._check_open()
        import torch.nn.functional as F
        torch = self.torch
        model = self.reference if reference else self.model
        if model is None:
            raise ValueError("SFT runtime does not have a reference model")
        batch, completion, alignment = self._full_inputs(prefix, completion_ids)
        reset_rope(model)
        with torch.set_grad_enabled(not reference and torch.is_grad_enabled()):
            output = model(**batch, use_cache=False, logits_to_keep=alignment["logits_to_keep"])
            logits = output.logits[:, :-1, :]
            if logits.shape[1] != len(completion):
                raise ValueError("Qwen response logits do not match the strict shifted target contract")
            result = -F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), completion, reduction="none")
        return result

    def sft_loss(self, row):
        """Compute mean assistant-only CE from a verified official-template prefix."""
        self._check_open()
        torch = self.torch
        image = self._image(row)
        full_text = self.processor.apply_chat_template(self._messages(row, True), tokenize=False, add_generation_prompt=False)
        prompt_text = self.processor.apply_chat_template(self._messages(row), tokenize=False, add_generation_prompt=True)
        full = self.processor(text=[full_text], images=[image], return_tensors="pt", padding=False)
        prefix = self.processor(text=[prompt_text], images=[image], return_tensors="pt", padding=False)
        boundary = strict_answer_boundary(prefix["input_ids"][0].tolist(), full["input_ids"][0].tolist(), int(self.config["max_length"]))
        self.model.train()
        prefix = {key: value.to(self.device) for key, value in prefix.items()}
        # Generation prompt is an exact token prefix; use the authoritative full
        # answer IDs, never decoding/re-encoding labels or truncating an image.
        targets = full["input_ids"][0, boundary:].to(self.device)
        value = -self.response_log_probs(prefix, targets).mean()
        if not torch.isfinite(value):
            raise FloatingPointError("Nonfinite assistant-only VEST SFT loss")
        return value

    def sample(self, row, seed, count=None, greedy=False):
        """Generate a batched candidate group for one image, retaining first EOS only."""
        self._check_open()
        from transformers import GenerationConfig
        torch = self.torch
        count = (1 if greedy else int(self.config["num_generations"])) if count is None else int(count)
        if count < 1 or (greedy and count != 1):
            raise ValueError("Greedy uses exactly one candidate; sampled count must be positive")
        random.seed(int(seed)); torch.manual_seed(int(seed)); torch.cuda.manual_seed_all(int(seed))
        prefix = self.prefix(row)
        settings: dict[str, Any] = dict(
            do_sample=not greedy, num_beams=1, num_return_sequences=count,
            max_new_tokens=int(self.config["max_new_tokens"]), use_cache=True,
            repetition_penalty=1.0, bos_token_id=self.model.generation_config.bos_token_id,
            eos_token_id=self.model.generation_config.eos_token_id,
            pad_token_id=self.processor.tokenizer.pad_token_id)
        if not greedy:
            settings.update(temperature=float(self.config["temperature"]),
                            top_p=float(self.config["top_p"]), top_k=int(self.config["top_k"]))
        generation = GenerationConfig(**settings)
        was_training = self.model.training
        self.model.eval()
        reset_rope(self.model)
        try:
            with torch.no_grad():
                generated = self.model.generate(**prefix, generation_config=generation)
            if generated.ndim != 2 or generated.shape[0] != count:
                raise ValueError("Unexpected native Qwen batched candidate count")
            results = []
            for index, candidate in enumerate(generated[:, prefix["input_ids"].shape[1]:]):
                ids, terminated = trim_completion(candidate, generation.eos_token_id)
                if not len(ids):
                    raise ValueError("Empty generated completion")
                # Own storage prevents one short response retaining a complete
                # GPU generation batch; padding never enters CE/KL/reward text.
                ids = ids.detach().cpu().clone()
                results.append({"ids": ids, "text": self.processor.tokenizer.decode(ids, skip_special_tokens=True),
                                "terminated": terminated, "hit_token_budget": len(ids) >= int(self.config["max_new_tokens"]),
                                "tokens": len(ids), "seed": int(seed), "candidate_index": index})
        finally:
            self.model.train(was_training)
        return results

    def parameters(self):
        """Return trainable policy parameters only; fixed reference cannot enter optimizer."""
        self._check_open()
        return [parameter for parameter in self.model.parameters() if parameter.requires_grad]

    def scope_audit(self, gradients=False):
        """Fail if any selected weight/gradient belongs to vision, connector or base LLM."""
        selected = {name: parameter for name, parameter in self.model.named_parameters()
                    if (parameter.grad is not None if gradients else parameter.requires_grad)}
        if not selected:
            raise ValueError("No trainable/gradient-bearing policy parameters")
        projections = (".q_proj.", ".k_proj.", ".v_proj.", ".o_proj.")
        for name in selected:
            if ("lora_" not in name or "language_model.layers." not in name or "visual" in name
                    or not any(projection in name for projection in projections)):
                raise ValueError(f"Unexpected language-only LoRA training scope: {name}")
        if self.reference is not None and any(parameter.requires_grad or parameter.grad is not None
                                               for parameter in self.reference.parameters()):
            raise ValueError("Reference parameters/gradients must remain frozen")
        return {"mode": "language_attention_projection_lora_only", "gradients": bool(gradients),
                "parameter_count": sum(parameter.numel() for parameter in selected.values()),
                "tensor_count": len(selected), "selected": {name: parameter.numel() for name, parameter in selected.items()},
                "visual_and_connector_frozen": True}

    def close(self):
        """Release this runtime's GPU model ownership after a controlled profile/run."""
        if self._closed:
            return
        self.model = None
        self.reference = None
        self.processor = None
        self._closed = True
        # Hooks/PEFT modules can hold Python reference cycles; release them
        # before returning allocator cache to CUDA. Callers must also delete
        # optimizers/tensors that they own if replacing a runtime in-process.
        gc.collect()
        self.torch.cuda.empty_cache()
        self._emit("runtime_closed", stage=self.stage)
