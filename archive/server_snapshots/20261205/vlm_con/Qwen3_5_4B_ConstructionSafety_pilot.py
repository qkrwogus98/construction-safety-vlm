"""
Qwen3.5-9B Construction Safety VLM Fine-tuning Script

Usage:
    python Qwen3_5_4B_ConstructionSafety_2.py --mode train
    python Qwen3_5_4B_ConstructionSafety_2.py --mode eval
    python Qwen3_5_4B_ConstructionSafety_2.py --mode eval --lora_path qwen_lora
"""

import argparse
import os
import re
import random

import numpy as np
import torch
from collections import defaultdict
from datasets import load_from_disk
from PIL import Image as PILImage
from torch.utils.data import Dataset as TorchDataset
from tqdm import tqdm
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
EVAL_PER_TASK = 100


# ============================================================
# Dataset
# ============================================================
class ConstructionSafetyVQA(TorchDataset):
    def __init__(self, hf_dataset, base_path=DATA_ROOT):
        self.dataset = hf_dataset
        self.base_path = base_path

    def __len__(self):
        return len(self.dataset)

    def __getitem__(self, idx):
        sample = self.dataset[idx]
        image = PILImage.open(
            os.path.join(self.base_path, sample["image"])
        ).convert("RGB")
        return {"messages": [
            {"role": "user", "content": [
                {"type": "text", "text": sample["question"]},
                {"type": "image", "image": image},
            ]},
            {"role": "assistant", "content": [
                {"type": "text", "text": sample["answer"]},
            ]},
        ]}


# ============================================================
# Eval utilities
# ============================================================
def extract_bbox(text):
    match = re.search(r"<box>\((\d+),(\d+)\),\((\d+),(\d+)\)</box>", text)
    return tuple(int(v) for v in match.groups()) if match else None


def compute_iou(box1, box2):
    x1, y1 = max(box1[0], box2[0]), max(box1[1], box2[1])
    x2, y2 = min(box1[2], box2[2]), min(box1[3], box2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    area1 = (box1[2] - box1[0]) * (box1[3] - box1[1])
    area2 = (box2[2] - box2[0]) * (box2[3] - box2[1])
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


def extract_safety_label(text):
    t = text.strip()
    if "비정상" in t or "위험" in t:
        return "abnormal"
    if "정상" in t or "안전" in t:
        return "normal"
    return "unknown"


def extract_objects(text):
    """답변에서 객체 리스트를 집합으로 추출.
    패턴: "다음 객체가 감지됩니다: A, B." 또는 "안전 시설/장비: A, B."
    매칭 실패 시 쉼표/마침표 기준으로 split.
    """
    patterns = [
        r"감지됩니다:\s*(.+?)\.?$",
        r"시설/장비:\s*(.+?)\.",
        r"장비:\s*(.+?)\.",
    ]
    for p in patterns:
        m = re.search(p, text, re.MULTILINE)
        if m:
            items = [x.strip().rstrip(".") for x in m.group(1).split(",")]
            return set(x for x in items if x)
    # fallback
    items = [x.strip().rstrip(".") for x in text.split(",")]
    return set(x for x in items if x)


def compute_set_f1(gt_set, pred_set):
    if not gt_set and not pred_set:
        return 1.0
    if not gt_set or not pred_set:
        return 0.0
    tp = len(gt_set & pred_set)
    precision = tp / len(pred_set)
    recall = tp / len(gt_set)
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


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

    trainer.train()

    model.save_pretrained(LORA_SAVE_DIR)
    tokenizer.save_pretrained(LORA_SAVE_DIR)


# ============================================================
# Eval session
# ============================================================
def run_eval(args):
    from nltk.translate.meteor_score import meteor_score as nltk_meteor
    from pycocoevalcap.cider.cider_scorer import CiderScorer
    from bert_score import score as bert_score
    import nltk
    nltk.download("wordnet", quiet=True)
    nltk.download("omw-1.4", quiet=True)

    lora_path = args.lora_path or LORA_SAVE_DIR

    model, tokenizer = FastVisionModel.from_pretrained(
        lora_path,
        load_in_4bit=False,
    )
    FastVisionModel.for_inference(model)

    dataset = load_from_disk(HF_DATASET_PATH)
    val_dataset = dataset["validation"]

    # task_type별 균등 샘플링
    task_indices = defaultdict(list)
    for i in range(len(val_dataset)):
        task_indices[val_dataset[i]["task_type"]].append(i)

    random.seed(42)
    eval_indices = []
    for task_type, indices in task_indices.items():
        eval_indices.extend(random.sample(indices, min(EVAL_PER_TASK, len(indices))))

    # 생성 루프
    results = []
    for idx in tqdm(eval_indices, desc="Evaluating"):
        sample = val_dataset[idx]
        try:
            image = PILImage.open(
                os.path.join(DATA_ROOT, sample["image"])
            ).convert("RGB")
        except Exception:
            continue

        messages = [{"role": "user", "content": [
            {"type": "image", "image": image},
            {"type": "text", "text": sample["question"]},
        ]}]
        input_text = tokenizer.apply_chat_template(messages, add_generation_prompt=True)
        inputs = tokenizer(
            image, input_text, add_special_tokens=False, return_tensors="pt",
        ).to("cuda")

        with torch.no_grad():
            output_ids = model.generate(
                **inputs, max_new_tokens=512,
                temperature=0.1, min_p=0.1, use_cache=True,
            )
        pred = tokenizer.decode(
            output_ids[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        ).strip()

        results.append({
            "task_type": sample["task_type"],
            "image": sample["image"],
            "question": sample["question"],
            "gt": sample["answer"],
            "pred": pred,
        })

    # ── task별 샘플별 점수 계산 ──
    TEXT_TASKS = {"causal_reasoning", "situation_description"}
    SET_TASKS = {"object_detection", "equipment_check"}

    # 1) 샘플별 개별 점수 매기기
    for r in results:
        task, gt, pred = r["task_type"], r["gt"], r["pred"]
        r["score"] = None

        if task == "safety_judgment":
            gt_l, pred_l = extract_safety_label(gt), extract_safety_label(pred)
            r["score"] = 1.0 if (gt_l == pred_l and gt_l != "unknown") else 0.0

        elif task == "risk_detection":
            gt_box, pred_box = extract_bbox(gt), extract_bbox(pred)
            if gt_box and pred_box:
                r["score"] = compute_iou(gt_box, pred_box)
            elif gt_box:
                r["score"] = 0.0

        elif task in SET_TASKS:
            r["score"] = compute_set_f1(extract_objects(gt), extract_objects(pred))

        elif task in TEXT_TASKS:
            gt_tokens = list(gt)
            pred_tokens = list(pred)
            r["meteor"] = nltk_meteor([gt_tokens], pred_tokens)

    # 2) BERTScore (batch, 서술형만)
    for task in TEXT_TASKS:
        task_results = [r for r in results if r["task_type"] == task]
        if task_results:
            gts = [r["gt"] for r in task_results]
            preds = [r["pred"] for r in task_results]
            _, _, f1 = bert_score(preds, gts, lang="ko", verbose=False)
            for r, s in zip(task_results, f1.tolist()):
                r["score"] = s

    # 3) CSV 저장
    import csv
    csv_path = os.path.join(OUTPUT_DIR, "eval_details.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["task_type", "image", "score", "question", "gt", "pred"])
        for r in sorted(results, key=lambda x: (x["task_type"], x.get("score") or 0)):
            writer.writerow([
                r["task_type"], r["image"], f"{r.get('score', ''):.4f}" if r.get("score") is not None else "",
                r["question"], r["gt"], r["pred"],
            ])
    print(f"\n>> 샘플별 상세 결과 저장: {csv_path}")

    # ── 집계 테이블 ──
    metrics = defaultdict(lambda: {
        "scores": [], "safety_correct": 0, "safety_total": 0,
        "bbox_detected": 0, "bbox_total": 0,
        "meteor": [], "n": 0,
    })
    for r in results:
        task = r["task_type"]
        metrics[task]["n"] += 1
        if r.get("score") is not None:
            metrics[task]["scores"].append(r["score"])
        if task == "safety_judgment":
            metrics[task]["safety_total"] += 1
            if r["score"] == 1.0:
                metrics[task]["safety_correct"] += 1
        if task == "risk_detection":
            gt_box = extract_bbox(r["gt"])
            if gt_box:
                metrics[task]["bbox_total"] += 1
                if extract_bbox(r["pred"]):
                    metrics[task]["bbox_detected"] += 1
        if task in TEXT_TASKS and "meteor" in r:
            metrics[task]["meteor"].append(r["meteor"])

    print("\n" + "=" * 80)
    print("[ safety_judgment ] — 분류 정확도")
    print("=" * 80)
    m = metrics["safety_judgment"]
    if m["safety_total"] > 0:
        print(f"  N={m['safety_total']}  Accuracy: {m['safety_correct'] / m['safety_total'] * 100:.1f}%")

    print("\n" + "=" * 80)
    print("[ risk_detection ] — BBox 검출")
    print("=" * 80)
    m = metrics["risk_detection"]
    if m["bbox_total"] > 0:
        print(f"  N={m['n']}  IoU: {np.mean(m['scores']):.4f}  Detection Rate: {m['bbox_detected'] / m['bbox_total'] * 100:.1f}%")

    print("\n" + "=" * 80)
    print("[ object_detection / equipment_check ] — 집합 매칭 F1")
    print("=" * 80)
    for task in ["object_detection", "equipment_check"]:
        m = metrics[task]
        if m["scores"]:
            print(f"  {task:<22}  N={m['n']}  F1: {np.mean(m['scores']):.4f}")

    print("\n" + "=" * 80)
    print("[ causal_reasoning / situation_description ] — 서술형 생성")
    print(f"  {'Task':<25} {'N':>4} {'METEOR':>8} {'BERTScr':>8}")
    print("=" * 80)
    for task in ["causal_reasoning", "situation_description"]:
        m = metrics[task]
        if m["n"] > 0:
            avg_meteor = np.mean(m["meteor"]) if m["meteor"] else 0
            avg_bert = np.mean(m["scores"]) if m["scores"] else 0
            print(f"  {task:<25} {m['n']:>4} {avg_meteor:>8.4f} {avg_bert:>8.4f}")

    # ── task별 하위 5개 출력 ──
    WORST_N = 5
    print("\n" + "=" * 80)
    print(f"Worst {WORST_N} samples per task")
    print("=" * 80)
    for task in ["risk_detection", "object_detection", "equipment_check",
                 "causal_reasoning", "situation_description"]:
        task_results = [r for r in results if r["task_type"] == task and r.get("score") is not None]
        worst = sorted(task_results, key=lambda x: x["score"])[:WORST_N]
        if not worst:
            continue
        print(f"\n  [ {task} ]")
        for r in worst:
            print(f"    score={r['score']:.4f}  image: {r['image']}")
            print(f"      GT:   {r['gt'][:100]}")
            print(f"      Pred: {r['pred'][:100]}")


# ============================================================
# Entry point
# ============================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", required=True, choices=["train", "eval"])
    parser.add_argument("--lora_path", default=None)
    args = parser.parse_args()

    if args.mode == "train":
        run_train(args)
    else:
        run_eval(args)
