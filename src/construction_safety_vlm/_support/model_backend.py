"""Single-GPU Qwen3-VL GRPO + supervised anchor, with audited checkpoint resume.

Uses the installed Torch/Transformers/PEFT stack, avoiding an in-place environment
upgrade. The explicit loop exposes every loss term and uses serial completions
for conservative memory use. GPU profiling is mandatory before the pilot stage.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


STOP = False


def request_stop(signum, frame):
    """Finish the current optimizer window before publishing a resumable checkpoint."""
    global STOP
    STOP = True


def canonical_hash(value):
    """Hash a JSON identity independently of serialization indentation."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def reset_rope(model):
    """Clear Qwen's cached multimodal position offsets between independent samples."""
    base = model.get_base_model()
    if hasattr(base.model, "rope_deltas"):
        base.model.rope_deltas = None


def load_policy(config, adapter, trainable):
    """Load the existing SFT adapter; never initialize a fresh LoRA over the base."""
    import torch
    from peft import PeftModel
    from transformers import Qwen3VLForConditionalGeneration
    from ..modeling import audit_training_scope
    base = Qwen3VLForConditionalGeneration.from_pretrained(
        config["model_path"], local_files_only=True, dtype=torch.bfloat16,
        attn_implementation=config["attention_implementation"])
    model = PeftModel.from_pretrained(base, str(adapter), is_trainable=trainable)
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0  # Keep rollout/old/current likelihoods on the same policy.
    for value in model.peft_config.values():
        value.lora_dropout = 0.0
    if trainable:
        audit_training_scope(model, "llm_lora")
        model.enable_input_require_grads()
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    else:
        model.requires_grad_(False)
    model.config.use_cache = False
    return model.to("cuda").eval()


def prompt_inputs(processor, row):
    """Encode image plus the approved question only; labels never enter generation."""
    from .common import chat
    from ..modeling import load_image
    text = processor.apply_chat_template(chat(row, False), tokenize=False, add_generation_prompt=True)
    return processor(text=[text], images=[load_image(row)], return_tensors="pt").to("cuda")


def full_inputs(prefix, completion, max_length):
    """Append generated tokens without decoding/re-tokenizing or truncating image input."""
    import torch
    ids = torch.cat((prefix["input_ids"], completion[None]), dim=1)
    if ids.shape[1] > max_length:
        raise ValueError("Full rollout exceeds context limit; no silent truncation")
    batch = {k: v for k, v in prefix.items() if k in ("pixel_values", "image_grid_thw")}
    batch.update(input_ids=ids, attention_mask=torch.ones_like(ids))
    if "mm_token_type_ids" in prefix:
        batch["mm_token_type_ids"] = torch.cat(
            (prefix["mm_token_type_ids"], torch.zeros_like(completion)[None]), dim=1)
    return batch


def response_log_probs(model, prefix, completion, max_length):
    """Compute only response-token logits while preserving the multimodal prefix."""
    from .objective import selected_log_probs
    reset_rope(model)
    batch = full_inputs(prefix, completion, max_length)
    output = model(**batch, use_cache=False, logits_to_keep=len(completion) + 1)
    logits = output.logits[:, :-1, :]
    if logits.shape[1] != len(completion):
        raise ValueError("Unexpected Qwen response-logit alignment")
    return selected_log_probs(logits, completion[None])[0]


def sample(model, processor, prefix, max_new_tokens, stochastic=True):
    """Generate from the actual unwarped policy; retain the terminal EOS token."""
    import torch
    from transformers import GenerationConfig
    reset_rope(model)
    model.eval()
    cfg = GenerationConfig(
        do_sample=stochastic, temperature=1.0, top_p=1.0, top_k=0,
        repetition_penalty=1.0, max_new_tokens=max_new_tokens, use_cache=True,
        bos_token_id=model.generation_config.bos_token_id,
        eos_token_id=model.generation_config.eos_token_id,
        pad_token_id=processor.tokenizer.pad_token_id)
    with torch.no_grad():
        ids = model.generate(**prefix, generation_config=cfg)[0, prefix["input_ids"].shape[1]:]
    eos = cfg.eos_token_id if isinstance(cfg.eos_token_id, list) else [cfg.eos_token_id]
    terminated = len(ids) > 0 and int(ids[-1]) in eos
    return ids, processor.tokenizer.decode(ids, skip_special_tokens=True), terminated


def supervised_loss(model, collator, row):
    """Anchor the policy to existing assistant targets, with prompt/image labels masked."""
    import torch.nn.functional as F
    batch = {k: v.to("cuda") for k, v in collator.encode(row).items()}
    labels = batch.pop("labels")
    boundary = int(labels[0].ne(-100).nonzero()[0])
    count = labels.shape[1] - boundary
    reset_rope(model)
    logits = model(**batch, use_cache=False, logits_to_keep=count + 1).logits[:, :-1].float()
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]), labels[:, boundary:].reshape(-1))


def capture_rng():
    """Save all randomness needed to replay sampling after a checkpoint."""
    import numpy as np
    import torch
    return dict(python=random.getstate(), numpy=np.random.get_state(),
                torch=torch.get_rng_state(), cuda=torch.cuda.get_rng_state_all())


def restore_rng(state):
    """Restore RNG only after model/optimizer initialization has completed."""
    import numpy as np
    import torch
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    torch.cuda.set_rng_state_all([v.cpu() for v in state["cuda"]])


@contextmanager
def evaluation_rng():
    """Keep monitoring from changing future sampled rollouts."""
    state = capture_rng()
    try:
        yield
    finally:
        restore_rng(state)


def save_checkpoint(out, model, optimizer, step, identity_hash):
    """Atomically publish adapter, optimizer and RNG with checksums; never prune SFT."""
    import torch
    from .common import sha, write_json, log
    target = out / f"checkpoint-{step}"
    if target.exists():
        verify_checkpoint(target, identity_hash)
        return target
    temp = out / f".checkpoint-{step}-{time.time_ns()}"
    temp.mkdir()
    model.save_pretrained(temp, safe_serialization=True)
    torch.save(dict(step=step, optimizer=optimizer.state_dict(), rng=capture_rng()), temp / "state.pt")
    files = {p.name: sha(p) for p in temp.iterdir() if p.is_file()}
    write_json(temp / "COMPLETE.json", dict(step=step, identity=identity_hash, files=files))
    temp.rename(target)
    write_json(out / "LATEST.json", dict(checkpoint=target.name, step=step))
    log("grpo_checkpoint_saved", step=step, path=str(target))
    return target


def verify_checkpoint(path, identity_hash):
    """Reject foreign or partially written checkpoints before loading trusted local state."""
    from .common import sha
    marker = json.loads((path / "COMPLETE.json").read_text())
    if marker["identity"] != identity_hash or path.name != f"checkpoint-{marker['step']}":
        raise ValueError("Checkpoint identity mismatch")
    for name, expected in marker["files"].items():
        if Path(name).name != name or sha(path / name) != expected:
            raise ValueError("Checkpoint checksum mismatch")
    return marker["step"]
