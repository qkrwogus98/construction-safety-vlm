"""Full-population validation scheduling, atomic resume records, and honest metrics."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from core import COMPONENTS, stable_order


def digest(value) -> str:
    """Bind a JSON artifact to its exact structured content."""
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def atomic_json(path: Path, value) -> None:
    """Publish complete JSON only; a killed write must not look like a valid record."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    temporary.replace(path)


def validation_schedule(horizon: int, interval: int) -> list[int]:
    """Always include step zero and the final step, without duplicating exact multiples."""
    if horizon < 1 or interval < 1:
        raise ValueError('Positive horizon and interval required')
    return sorted({0, horizon, *range(interval, horizon + 1, interval)})


def full_validation_rows(rows: list[dict], expected: int, seed: int) -> list[dict]:
    """Keep every validation row, including an odd count and the original class ratio."""
    if len(rows) != expected or len({r['id'] for r in rows}) != expected:
        raise ValueError('Full validation count/unique IDs do not match the manifest')
    return stable_order(rows, seed)


def profile_rows(rows: list[dict], count: int, seed: int) -> list[dict]:
    """Choose a bounded resource probe, including long targets and large source images."""
    ordered = stable_order(rows, seed)
    hard = [max(rows, key=lambda r: len(r['answer'])),
            max(rows, key=lambda r: r['width'] * r['height'])]
    return list({r['id']: r for r in hard + ordered}.values())[:count]


def summarize(records: list[dict]) -> dict:
    """Count parse failures as failures and keep localization separate from factuality."""
    from evaluation import summarize_evaluation
    n = len(records)
    if not n:
        raise ValueError('Cannot summarize an empty validation')
    evaluation_summary = summarize_evaluation(records)
    # The evaluation validator accepts harmless case/whitespace variants. Use
    # those same labels locally without modifying the saved source records.
    labels = [(r['gt_assessment'].strip().lower(),
               r['predicted_assessment'].strip().lower() if r['predicted_assessment'] is not None else None)
              for r in records]
    classes = {}
    for label in ('normal', 'abnormal'):
        tp = sum(gt == label and prediction == label for gt, prediction in labels)
        support = sum(gt == label for gt, _ in labels)
        predicted = sum(prediction == label for _, prediction in labels)
        precision = tp / predicted if predicted else 0.0
        recall = tp / support if support else None
        f1 = 2 * tp / (support + predicted) if support + predicted else 0.0
        classes[label] = dict(support=support, predicted=predicted, precision=precision, recall=recall, f1=f1)
    return dict(**evaluation_summary, samples=n,
                means={k: sum(r['rewards'][k] for r in records) / n for k in COMPONENTS},
                classes=classes, macro_f1=sum(x['f1'] for x in classes.values()) / 2,
                judgment_parse_failures=sum(r['predicted_assessment'] is None for r in records),
                hit_token_budget=sum(r['hit_token_budget'] for r in records),
                situation_iou_at_05=sum(r['rewards']['situation_iou'] >= .5 for r in records) / n,
                situation_iou_at_075=sum(r['rewards']['situation_iou'] >= .75 for r in records) / n,
                assessment_correct_high_situation_iou=sum(
                    r['rewards']['assessment'] == 1 and r['rewards']['situation_iou'] >= .75 for r in records),
                semantic_state_factuality_evaluated=False)


def validate_cached_summary(result: dict, store: ValidationStore, step: int, scope: str) -> dict:
    """Recompute cached aggregates from verified records before selection or reuse."""
    if (not isinstance(result, dict) or result.get('identity_hash') != store.identity_hash
            or result.get('complete') is not True or type(result.get('step')) is not int
            or result['step'] != step or result.get('scope') != scope):
        raise ValueError('Cached summary identity, completion, step, or scope mismatch')
    records = store.completed_records()
    if result.get('records') != records:
        raise ValueError('Cached summary records disagree with verified image records')
    expected = summarize(records)
    mismatches = [key for key, value in expected.items() if key not in result or result[key] != value]
    if mismatches:
        raise ValueError(f'Cached summary aggregates disagree with verified image records: {mismatches}')
    return result


class ValidationStore:
    """Resume image-level evaluation only for the same saved checkpoint and population."""

    def __init__(self, folder: Path, identity: dict):
        """Reject stale or foreign caches before any inference is skipped."""
        self.folder, self.identity = folder, identity
        self.identity_hash = digest(identity)
        self.ids = identity['ids']
        if not self.ids or len(set(self.ids)) != len(self.ids):
            raise ValueError('Empty or duplicate validation IDs')
        path = folder / 'identity.json'
        if path.exists() and json.loads(path.read_text()) != identity:
            raise ValueError('Validation identity changed; cached predictions cannot be reused')
        if not path.exists():
            atomic_json(path, identity)

    def path(self, row_id: str) -> Path:
        """Use a digest filename so arbitrary identifiers cannot escape the output folder."""
        return self.folder / 'records' / (hashlib.sha256(row_id.encode()).hexdigest() + '.json')

    def read(self, row_id: str):
        """Verify record identity and checksum before accepting a cached answer."""
        path = self.path(row_id)
        if not path.exists():
            return None
        item = json.loads(path.read_text())
        if (item['identity_hash'] != self.identity_hash or item['record']['id'] != row_id
                or item['record_hash'] != digest(item['record'])):
            raise ValueError('Validation record identity/checksum mismatch')
        return item['record']

    def save(self, record: dict) -> None:
        """Store a generated answer immediately, without presenting partial metrics as final."""
        if record['id'] not in self.ids:
            raise ValueError('Prediction is outside the validation population')
        atomic_json(self.path(record['id']), dict(identity_hash=self.identity_hash,
                    record_hash=digest(record), record=record))

    def completed_records(self) -> list[dict]:
        """Require exact population coverage before publishing an aggregate result."""
        records = [self.read(row_id) for row_id in self.ids]
        if any(record is None for record in records):
            raise ValueError('Validation is incomplete; no final aggregate may be published')
        return records
