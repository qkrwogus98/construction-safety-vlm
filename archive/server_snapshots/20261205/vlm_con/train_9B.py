"""
Qwen3.5-9B Construction Safety VLM Fine-tuning Script

Usage:
    python Qwen3_5_4B_ConstructionSafety_2.py --mode train
    python Qwen3_5_4B_ConstructionSafety_2.py --mode merge --lora_path qwen_lora_v2

Eval is in a separate script (eval_vllm.py) due to vllm dependency conflicts.
"""

import argparse
import json
import os

import torch
from datasets import load_from_disk
from PIL import Image as PILImage
from torch.utils.data import Dataset as TorchDataset
from unsloth import FastVisionModel
from unsloth.trainer import UnslothVisionDataCollator
from trl import SFTTrainer, SFTConfig

# ============================================================
# Configuration
# ============================================================
DATA_ROOT = "/mnt/nvme0ssd/vlm_con/227.건설 현장 위험 상태 판단 데이터/data"
HF_DATASET_PATH = "/mnt/nvme0ssd/vlm_con/hf_constr_v2"
MODEL_NAME = "unsloth/Qwen3.5-9B"
OUTPUT_DIR = "outputs_v2"
LORA_SAVE_DIR = "qwen_lora_v2"
MERGED_DIR = "merged_model_v2"


# ============================================================
# Dataset
# ============================================================
class ConstructionSafetyVQA(TorchDataset):
    def __init__(self, hf_dataset):
        self.dataset = hf_dataset

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        sample = self.dataset[idx]
        messages = json.loads(sample["messages"])
        image = PILImage.open(sample["images"]).convert("RGB")

        # messages에서 user content의 image placeholder를 실제 이미지로 교체
        for msg in messages:
            if msg["role"] == "user" and isinstance(msg["content"], list):
                for item in msg["content"]:
                    if item.get("type") == "image":
                        item["image"] = image
            # assistant content가 문자열이면 리스트로 변환
            if msg["role"] == "assistant" and isinstance(msg["content"], str):
                msg["content"] = [{"type": "text", "text": msg["content"]}]

        return {"messages": messages}


# ============================================================
# Train session
# ============================================================
def run_train(args):
    dataset = load_from_disk(HF_DATASET_PATH)
    train_dataset = dataset["train"]

    model, tokenizer = FastVisionModel.from_pretrained(
        MODEL_NAME,
        load_in_4bit=False,
        use_gradient_checkpointing="unsloth",
    )
    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=True,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=16, lora_alpha=16, lora_dropout=0,
        bias="none", random_state=3407,
        use_rslora=False, loftq_config=None,
    )

    converted = ConstructionSafetyVQA(train_dataset)
    FastVisionModel.for_training(model)

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        data_collator=UnslothVisionDataCollator(model, tokenizer),
        train_dataset=converted,
        args=SFTConfig(
            per_device_train_batch_size=16,
            gradient_accumulation_steps=1,
            warmup_steps=100,
            num_train_epochs=1,
            learning_rate=2e-4,
            logging_steps=10,
            optim="adamw_8bit",
            weight_decay=0.001,
            lr_scheduler_type="cosine",
            seed=3407,
            output_dir=OUTPUT_DIR,
            report_to="none",
            save_steps=5000,
            save_total_limit=3,
            remove_unused_columns=False,
            dataset_text_field="",
            dataset_kwargs={"skip_prepare_dataset": True},
            max_length=2048,
            logging_first_step=True,
            logging_nan_inf_filter=False,
        ),
    )

    trainer.train(resume_from_checkpoint=args.resume)

    model.save_pretrained(LORA_SAVE_DIR)
    tokenizer.save_pretrained(LORA_SAVE_DIR)


# ============================================================
# Merge session (LoRA → merged model for vLLM)
# ============================================================
def run_merge(args):
    lora_path = args.lora_path or LORA_SAVE_DIR
    merged_path = args.merged_path or MERGED_DIR

    model, tokenizer = FastVisionModel.from_pretrained(
        lora_path,
        load_in_4bit=False,
    )
    model.save_pretrained_merged(merged_path, tokenizer)
    print(f"Merged model saved to {merged_path}/")


# ============================================================
# Entry point
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=["train", "merge"])
    parser.add_argument("--lora_path", default=None)
    parser.add_argument("--merged_path", default=None)
    parser.add_argument("--resume", default=None, help="Checkpoint path to resume training")
    args = parser.parse_args()

    if args.mode == "train":
        run_train(args)
    else:
        run_merge(args)
