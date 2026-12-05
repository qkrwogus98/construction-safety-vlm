"""Response-dependent state rewards with image-fixed human applicability masks."""
from __future__ import annotations

import csv
import hashlib
import math
from collections import Counter
from pathlib import Path

from bootstrap import ROOT
from evidence_grpo.io_utils import read_json, read_jsonl
from evidence_grpo.masked_stats import masked_group_normalize
from evidence_grpo.parsing import parse_v5_answer
from evidence_grpo.schemas import RewardResult

ARMS = {
    "base_fixed": ("off", False),
    "source_fixed": ("source", False),
    "reviewed_fixed": ("reviewed", False),
    "reviewed_adaptive": ("reviewed", True),
    "source_masked_fixed": ("source_masked", False),
}
COMPONENTS = ("assessment", "structure_consistency", "name_iou_05", "state")
LABEL_FIELDS = (
    "id", "image_sha256", "scenario", "image", "attribute", "source_state",
    "state_reviewability", "state_value", "reviewer", "notes",
)


def surface(text):
    """Normalize only capitalization, whitespace, and one terminal full stop."""
    return " ".join((text or "").casefold().strip().rstrip(".").split())


class StateCatalog:
    """Map explicit complete Situation phrases to state slots, never substrings.

    This v1 is a conservative template verifier, not an unrestricted semantic
    judge. Unknown paraphrases score zero when the image has an eligible label;
    they never make themselves ineligible. Human evaluation is separate.
    """

    def __init__(self, document):
        """Validate disjoint phrases and scenario membership before scoring."""
        self.document = document
        self.scenarios, self.phrases, self.attributes = {}, {}, {}
        for item in document["attributes"]:
            attribute = item["attribute"]
            if attribute in self.attributes:
                raise ValueError(f"Duplicate attribute: {attribute}")
            self.attributes[attribute] = item
            for state, entry in item["values"].items():
                for scenario in entry["scenarios"]:
                    if scenario in self.scenarios:
                        raise ValueError(f"Duplicate scenario: {scenario}")
                    self.scenarios[scenario] = (attribute, state)
                for phrase in entry["phrases"]:
                    key = surface(phrase)
                    if not key or key in self.phrases:
                        raise ValueError(f"Empty/duplicate state phrase: {phrase}")
                    self.phrases[key] = (attribute, state)

    def extract(self, situation):
        """Extract a state from the generated Situation, independently of GT."""
        return self.phrases.get(surface(situation))


def load_labels(path, rows, catalog, *, complete=False):
    """Validate image-level labels; refuse old answer-specific yes/no reviews."""
    if path is None or not Path(path).exists():
        if complete:
            raise FileNotFoundError(f"Complete human state CSV is required: {path}")
        return {}
    expected = {r["id"]: r for r in rows if r["scenario"] in catalog.scenarios}
    result = {}
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if not set(LABEL_FIELDS).issubset(reader.fieldnames or []):
            raise ValueError("Use image-level state_labels CSV, not old response correctness CSV")
        for label in reader:
            label = {k: (v or "").strip() for k, v in label.items()}
            key = label["id"]
            if key not in expected or key in result:
                raise ValueError(f"Foreign or duplicate label: {key}")
            row = expected[key]
            attr, source_state = catalog.scenarios[row["scenario"]]
            if (label["image_sha256"], label["scenario"], label["attribute"], label["source_state"]) != (
                row["image_sha256"], row["scenario"], attr, source_state
            ):
                raise ValueError(f"Changed image/catalog identity: {key}")
            review = label["state_reviewability"]
            if review not in {"", "clear", "unreviewable"}:
                raise ValueError(f"Atomic state must be clear or unreviewable: {key}")
            if review == "clear" and label["state_value"] not in catalog.attributes[attr]["values"]:
                raise ValueError(f"Clear state needs a valid canonical value: {key}")
            if review != "clear" and label["state_value"]:
                raise ValueError(f"Unreviewable/pending state_value must be blank: {key}")
            if review and not label["reviewer"]:
                raise ValueError(f"Reviewer is required: {key}")
            if review == "unreviewable" and not label["notes"]:
                raise ValueError(f"Reason required for unreviewable: {key}")
            if complete and not review:
                raise ValueError(f"Pending human label: {key}")
            result[key] = label
    if complete and set(result) != set(expected):
        raise ValueError("Human CSV must cover the complete frozen state panel")
    return result


def state_reward(answer, row, label, catalog, mode):
    """Re-score each new answer with a mask fixed before reading its contents."""
    if mode not in {"off", "source", "source_masked", "reviewed"}:
        raise ValueError(mode)
    if mode == "off" or row["scenario"] not in catalog.scenarios:
        return RewardResult.masked("state_disabled_or_out_of_scope")
    attribute, source_value = catalog.scenarios[row["scenario"]]
    if mode in {"reviewed", "source_masked"}:
        if not label or label["state_reviewability"] != "clear":
            return RewardResult.masked("state_not_visually_reviewable")
    truth = label["state_value"] if mode == "reviewed" else source_value
    parsed = parse_v5_answer(answer)
    predicted = catalog.extract(parsed.situation)
    correct = predicted == (attribute, truth)
    return RewardResult.scored(float(correct), "canonical_state_match", details={
        "attribute": attribute, "expected": truth, "predicted": predicted,
        "extraction_status": "recognized" if predicted else "unrecognized_or_missing",
        "truth_authority": "human_image" if mode == "reviewed" else "source_scenario",
    })


def batch_advantages(groups, weights, accuracy_weight):
    """Normalize per image/component, average each component over valid images.

    Caller averages losses over B*G responses. B/B_valid compensates for missing
    labels without interpreting them as zero observations. Eligibility must be
    identical for every rollout of an image. Constant eligible groups remain in
    the denominator even though their advantage is zero.
    """
    if not groups or set(weights) != set(COMPONENTS) - {"assessment"}:
        raise ValueError("Unexpected components or empty batch")
    all_weights = {**weights, "assessment": accuracy_weight}
    if any(not math.isfinite(v) or v < 0 for v in all_weights.values()):
        raise ValueError("Weights must be finite and nonnegative")
    sizes = {len(group["assessment"]) for group in groups}
    if len(sizes) != 1 or min(sizes) < 2:
        raise ValueError("Need equal groups of at least two rollouts")
    size = next(iter(sizes))
    normalized = []
    for group in groups:
        item = {}
        for name in COMPONENTS:
            if len(group[name]) != size or len({r.valid for r in group[name]}) != 1:
                raise ValueError("Reward validity must be fixed per image, not output-dependent")
            item[name] = masked_group_normalize(group[name])
        normalized.append(item)
    applicable = {k: sum(g[k].valid_count > 0 for g in normalized) for k in COMPONENTS}
    scales = {k: len(groups) / count if count else 0.0 for k, count in applicable.items()}
    advantages = [[sum(all_weights[k] * scales[k] * g[k].advantages[j]
                       for k in COMPONENTS) for j in range(size)] for g in normalized]
    audit = {k: {
        "valid_groups": applicable[k], "valid_rollouts": sum(g[k].valid_count for g in normalized),
        "zero_variance_groups": sum(g[k].status == "zero_variance" for g in normalized),
        "signal_groups": sum(g[k].status == "ok" for g in normalized),
        "batch_scale": scales[k], "weight": all_weights[k],
    } for k in COMPONENTS}
    return advantages, normalized, audit


def stable_order(rows, seed, epoch=0):
    """Return reproducible sample order, independent of process hash state."""
    return sorted(rows, key=lambda row: hashlib.sha256(
        f"{seed}:{epoch}:{row['id']}".encode()).hexdigest())


def check_disjoint(left, right):
    """Check IDs, exact image bytes, filming group and paired N/Y filming group."""
    import re
    for field in ("id", "image_sha256", "raw_data_id", "paired_raw_data_id"):
        def keys(rows):
            """Build the selected split identity set, omitting missing metadata."""
            if field in {"id", "image_sha256"}:
                return {r[field] for r in rows}
            values = {r.get("metadata", {}).get("raw_data_id") for r in rows}
            values.discard(None)
            return {re.sub(r"_[NY]-(\d{2})_", r"_PAIR-\1_", v) for v in values} if field.startswith("paired") else values
        if keys(left) & keys(right):
            raise ValueError(f"Train/evaluation overlap: {field}")


def evaluation_summary(records):
    """Report separate denominators and both joint/conditional evidence errors."""
    known = [r for r in records if r["state"]["valid"]]
    correct = [r for r in known if r["assessment"] == 1]
    errors = sum(r["state"]["value"] < 1 for r in correct)
    def mean(values):
        """Keep empty populations undefined rather than returning zero."""
        return sum(values) / len(values) if values else None
    return {
        "images": len(records), "assessment_accuracy": mean([r["assessment"] for r in records]),
        "state_valid_images": len(known), "state_accuracy": mean([r["state"]["value"] for r in known]),
        "assessment_correct_state_valid": len(correct), "correct_assessment_wrong_state_count": errors,
        "correct_assessment_wrong_state_conditional_rate": errors / len(correct) if correct else None,
        "correct_assessment_wrong_state_joint_rate": errors / len(known) if known else None,
        "joint_correct_on_state_valid": mean([r["assessment"] * r["state"]["value"] for r in known]),
        "state_unrecognized_count": sum(r["state"]["details"].get("extraction_status") != "recognized" for r in known),
        "human_review_required_for_semantic_claims": True,
    }


def baseline_evaluation_summary(records):
    """Summarize label-free automatic metrics for frozen SFT outputs.

    State factuality is deliberately absent: the v2 state verifier is not yet
    connected.  Keeping this summary independent of state labels lets the SFT
    baseline run now and allows its saved answers to be rescored later.
    """
    def mean(values):
        """Return an undefined metric for an empty valid population."""
        return sum(values) / len(values) if values else None

    classes = sorted({record["expected_assessment"] for record in records})
    by_class = {}
    for label in classes:
        selected = [record for record in records if record["expected_assessment"] == label]
        correct = sum(record["assessment"] == 1.0 for record in selected)
        by_class[label] = {
            "support": len(selected),
            "correct": correct,
            "recall": correct / len(selected) if selected else None,
        }

    predicted = Counter(record["predicted_assessment"] or "unparseable" for record in records)
    iou_records = [record for record in records if record["name_iou"]["valid"]]
    matched = sum(record["name_iou"]["details"].get("matched", 0) for record in iou_records)
    annotated = sum(record["name_iou"]["details"].get("annotated_gt", 0) for record in iou_records)
    return {
        "images": len(records),
        "assessment_correct": sum(record["assessment"] == 1.0 for record in records),
        "assessment_accuracy": mean([record["assessment"] for record in records]),
        "assessment_by_class": by_class,
        "predicted_assessment_counts": dict(predicted),
        "structure_accuracy": mean([record["structure"] for record in records]),
        "assessment_and_structure_rate": mean([
            record["assessment"] * record["structure"] for record in records
        ]),
        "name_iou_05_valid_images": len(iou_records),
        "name_iou_05_masked_images": len(records) - len(iou_records),
        "name_iou_05_macro_recall": mean([
            record["name_iou"]["value"] for record in iou_records
        ]),
        "name_iou_05_matched_objects": matched,
        "name_iou_05_annotated_objects": annotated,
        "name_iou_05_micro_recall": matched / annotated if annotated else None,
        "state_metric": None,
        "state_metric_reason": "v2 state verifier not connected; rescore the saved raw answers later",
    }
