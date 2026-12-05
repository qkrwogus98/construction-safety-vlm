"""Versioned syntax-only re-score; never edit source answers or the ontology."""
import argparse
import json
import re
from collections import Counter
from pathlib import Path

from .common import log, read_rows, sha, write_json
from .object_matching_v2 import ANY_BOX, ObjectOntology
from .rescore_name_iou_v2 import load_saved_predictions, score_saved

BOX = ANY_BOX.pattern
LABELED = re.compile(rf"(?im)^(?P<indent>\s*(?:[-*•]\s*)?)Object:\s*(?P<name>[^;\n]+);\s*Box:\s*(?P<box>{BOX});\s*Observation:\s*")
PLACEHOLDER = re.compile(rf"(?i)\bThe object name at\s*(?P<box>{BOX})\s+(?P<name>[^\n:;.]+?)\s+observable condition\s*:\s*")
BARE = re.compile(rf"(?m)^(?P<prefix>\s*(?:[-*•]\s*|\d+[.)]\s*)?)(?P<name>[A-Za-z][A-Za-z0-9 _/'()–-]{{0,99}}?)\s+(?P<box>{BOX})")


def noun_only(name):
    """Reject clauses and placeholders rather than guessing their noun referents."""
    return not re.search(r"\b(is|are|was|were|has|have|shows|appears|seems|used|being|indicating|creating|providing|at|object name)\b", name, re.I)


def repair_syntax(text):
    """Translate explicitly paired syntax into legacy grammar, recording every edit."""
    repairs = []

    def replace(match):
        """Preserve the exact name and coordinates, changing only separators."""
        name = match['name'].strip().strip('*').strip()
        if not name or not noun_only(name):
            return match.group(0)
        new = '\nThe ' + name + ' at ' + match['box'] + ' '
        repairs.append({'original': match.group(0), 'replacement': new})
        return new

    # Restrict the new grammars to the public grounding block, if uniquely present.
    blocks = list(re.finditer(r'<grounding>(.*?)</grounding>', text, re.I | re.S))
    if len(blocks) != 1:
        return text, repairs
    block = blocks[0]
    body = block[1]
    body = LABELED.sub(replace, body)
    body = PLACEHOLDER.sub(replace, body)
    body = BARE.sub(replace, body)
    return text[:block.start(1)] + body + text[block.end(1):], repairs


def parse_status(text):
    """Accept only one explicit binary Assessment; keep mixed judgments unresolved."""
    strict = re.findall(r'(?im)^\s*Assessment:\s*(Normal|Abnormal)\.?\s*$', text)
    original = strict[0].lower() if len(strict) == 1 else None
    lines = []
    for line in text.splitlines():
        cleaned = line.replace('**', '').replace('__', '').strip()
        cleaned = re.sub(r'^[-*•]\s+', '', cleaned)
        if re.match(r'^Assessment\s*[:：]', cleaned, re.I):
            lines.append(cleaned)
    value = None
    if len(lines) == 1:
        match = re.fullmatch(r'Assessment\s*[:：]\s*(Normal|Abnormal)\s*\.?', lines[0], re.I)
        if match:
            value = match[1].lower()
    return {'strict': original, 'prediction': value, 'assessment_lines': lines,
            'reason': 'explicit_binary' if value else 'missing_multiple_or_nonbinary'}


def status_summary(rows):
    """Count unresolved outputs as misses, without inventing a binary prediction."""
    confusion = Counter((r['reference'], r['prediction'] or 'unparsed') for r in rows)
    classes = {}
    for label in ('normal', 'abnormal'):
        tp = confusion[label, label]
        predicted = sum(n for (a, b), n in confusion.items() if b == label)
        support = sum(n for (a, b), n in confusion.items() if a == label)
        classes[label] = {'support': support, 'predicted': predicted,
                          'precision': tp / predicted if predicted else None,
                          'recall': tp / support if support else None,
                          'f1': 2 * tp / (predicted + support) if predicted + support else None}
    return {'samples': len(rows), 'accuracy': sum(r['reference'] == r['prediction'] for r in rows) / len(rows),
            'unparsed': sum(r['prediction'] is None for r in rows), 'classes': classes,
            'confusion': {f'{a}->{b}': n for (a, b), n in sorted(confusion.items())}}


def audit(rows, predictions, ontology, out):
    """Report old and revised scoring side by side; keep every raw response intact."""
    repaired, edits, statuses = {}, [], []
    for row in rows:
        pred = predictions[row['id']]
        text, changes = repair_syntax(pred['answer'])
        repaired[row['id']] = {**pred, 'answer': text}
        edits.append({'id': row['id'], 'repairs': changes})
        statuses.append({'id': row['id'], 'reference': row['assessment'], **parse_status(pred['answer'])})
    old, _, _ = score_saved(rows, predictions, ontology)
    new, details, scenarios = score_saved(rows, repaired, ontology)
    summary = {'protocol': 'syntax_only_v3', 'before': old, 'after': new,
               'status': status_summary(statuses),
               'strict_status_accuracy': sum(s['strict'] == s['reference'] for s in statuses) / len(rows),
               'repaired_images': sum(bool(e['repairs']) for e in edits),
               'repair_count': sum(len(e['repairs']) for e in edits)}
    for name, value in [('metrics.json', summary), ('repairs.json', edits), ('status_details.json', statuses),
                        ('bbox_details.json', details), ('scenario_metrics.json', scenarios)]:
        write_json(out / name, value)
    log('syntax_audit_complete', samples=len(rows), repaired_images=summary['repaired_images'], out=str(out))
    return summary


def main():
    """Re-score a complete frozen split in a new folder without any API or GPU calls."""
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--phase', choices=['test', 'validation'], required=True)
    p.add_argument('--predictions-dir', required=True)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    out = Path(args.out)
    if out.exists():
        raise ValueError('Use a new audit directory; prior results are immutable')
    config = json.loads(Path(args.config).read_text())
    dataset = Path(config['dataset_dir'])
    split = dataset / (args.phase + '.jsonl')
    manifest = json.loads((dataset / 'manifest.json').read_text())
    if sha(split) != manifest['export_sha256'][args.phase]:
        raise ValueError('Split checksum mismatch')
    rows = read_rows(split)
    predictions, paths = load_saved_predictions(args.predictions_dir)
    if set(predictions) != {r['id'] for r in rows}:
        raise ValueError('Require exactly one prediction for every split ID')
    ontology_path = Path(__file__).with_name('object_ontology_v2.json')
    out.mkdir(parents=True)
    write_json(out / 'identity.json', {'protocol': 'syntax_only_v3', 'split_sha256': sha(split),
               'source': str(Path(args.predictions_dir).resolve()),
               'ontology_sha256': sha(ontology_path),
               'code_sha256': {n: sha(Path(__file__).with_name(n)) for n in
                               ['syntax_audit_v3.py', 'object_matching_v2.py', 'rescore_name_iou_v2.py']},
               'prediction_sha256': {i: sha(path) for i, path in sorted(paths.items())}})
    log('syntax_audit_start', samples=len(rows), phase=args.phase)
    audit(rows, predictions, ObjectOntology.load(ontology_path), out)


if __name__ == '__main__':
    main()
