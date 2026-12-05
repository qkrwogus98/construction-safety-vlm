"""Prepare a validation-only format ablation, or run its paired GPT arms explicitly."""
import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path

from common import log, read_rows, sha, write_json, write_rows
from object_matching_v2 import ObjectOntology
from syntax_audit_v3 import audit

OLD_BODY = '''Briefly describe the depicted safety-related situation.
The object name at [x_min, y_min, x_max, y_max] observable condition.
Repeat the object sentence only for additional relevant visible objects.'''
NEW_BODY = '''Situation: {brief description of the depicted safety-related situation}
Object: {object name}; Box: [x_min, y_min, x_max, y_max]; Observation: {visible condition relevant to the assessment}
Repeat the Object line only for additional relevant visible objects.'''
OLD_ANSWER = '''Assessment: Normal or Abnormal.
Briefly justify the assessment using only visible observations.'''
NEW_ANSWER = '''Assessment: {Normal or Abnormal}
Reason: {brief justification using only visible observations}'''


def format_prompt(prompt):
    """Change output grammar only; retain all existing task and safety instructions."""
    for old in (OLD_BODY, OLD_ANSWER, 'Replace the example wording with your answer.'):
        if prompt.count(old) != 1:
            raise ValueError('Unexpected source prompt; refusing an implicit protocol change')
    return prompt.replace(OLD_BODY, NEW_BODY).replace(OLD_ANSWER, NEW_ANSWER).replace(
        'Replace the example wording with your answer.',
        'Replace all placeholders with your answer; do not copy placeholder text. '
        'Write one Object line per object. Choose exactly one Assessment value: Normal or Abnormal.')


def panel(rows, seed):
    """Select two rows per N/Y scenario using a seeded ID hash, independent of outcomes."""
    groups = defaultdict(list)
    for row in rows:
        groups[row['scenario']].append(row)
    expected = {f'{state}-{i:02d}' for state in 'NY' for i in range(1, 51)}
    if set(groups) != expected or any(len(v) < 2 for v in groups.values()):
        raise ValueError('Validation must contain at least two rows in every N/Y scenario')
    selected = []
    for key in sorted(groups):
        selected.extend(sorted(groups[key], key=lambda r: hashlib.sha256(
            f'{seed}:{r["id"]}'.encode()).hexdigest())[:2])
    return selected


def main():
    """Prepare without API calls by default; explicitly run a chosen arm when requested."""
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--run', action='store_true', help='Explicitly authorize GPT validation calls')
    p.add_argument('--variant', choices=['original', 'format'], default='format')
    p.add_argument('--max-output-tokens', type=int, default=1024)
    args = p.parse_args()
    config = json.loads(Path(args.config).read_text())
    dataset = Path(config['dataset_dir'])
    source = dataset / 'validation.jsonl'
    manifest = json.loads((dataset / 'manifest.json').read_text())
    if sha(source) != manifest['export_sha256']['validation']:
        raise ValueError('Validation checksum mismatch')
    rows = panel(read_rows(source), config['seed'])
    changed = [{**r, 'prompt': format_prompt(r['prompt'])} for r in rows]
    out = Path(args.out)
    identity = {'protocol': 'validation_format_only_v3', 'seed': config['seed'],
                'source_sha256': sha(source), 'ids': [r['id'] for r in rows],
                'code_sha256': sha(Path(__file__)), 'count': len(rows),
                'scope': 'format only; no new safety policy, ontology, references, or test prompts'}
    out.mkdir(parents=True, exist_ok=True)
    idpath = out / 'panel_identity.json'
    if idpath.exists() and json.loads(idpath.read_text()) != identity:
        raise ValueError('Panel changed: use a new directory')
    write_json(idpath, identity)
    # These are model-facing requests, with no reference labels or scenario IDs.
    for name, values in [('original', rows), ('format', changed)]:
        write_rows(out / f'{name}_requests.jsonl', [
            {k: r[k] for k in ('id', 'image', 'image_sha256', 'width', 'height', 'prompt')}
            for r in values])
    log('validation_panel_ready', samples=len(rows), scenarios=len(Counter(r['scenario'] for r in rows)), out=str(out))
    if not args.run:
        return
    model_name = os.environ.get('OPENAI_GENERATOR_MODEL')
    if not model_name or not os.environ.get('OPENAI_API_KEY'):
        raise ValueError('Set OPENAI_GENERATOR_MODEL and OPENAI_API_KEY in the shell')
    from gpt51_vqa_pilot import generate_one, generation_function_sha256
    from openai import OpenAI
    selected = rows if args.variant == 'original' else changed
    run = out / args.variant
    run.mkdir(exist_ok=True)
    run_identity = {**identity, 'variant': args.variant, 'model': model_name,
                    'max_output_tokens': args.max_output_tokens,
                    'generation_sha256': generation_function_sha256(),
                    'requests_sha256': sha(out / f'{args.variant}_requests.jsonl')}
    run_id = run / 'identity.json'
    if run_id.exists() and json.loads(run_id.read_text()) != run_identity:
        raise ValueError('Generation settings changed: choose a new experiment directory')
    write_json(run_id, run_identity)
    client = OpenAI(max_retries=0, timeout=120)
    predictions = {}
    log('validation_generation_start', variant=args.variant, model=model_name, samples=len(rows))
    for i, row in enumerate(selected, 1):
        if sha(row['image']) != row['image_sha256']:
            raise ValueError('Image hash changed')
        path = run / f'prediction-{i:06d}.json'
        if path.exists():
            result = json.loads(path.read_text())
            if result['id'] != row['id']:
                raise ValueError('Cached prediction ID mismatch')
        else:
            result = generate_one(client, model_name, row, args.max_output_tokens)
            write_json(path, result)
        predictions[row['id']] = result
        log('validation_prediction_saved', done=i, total=len(rows))
    score_dir = run / 'syntax_v3'
    score_identity = {n: sha(Path(__file__).with_name(n)) for n in
                      ['syntax_audit_v3.py', 'object_matching_v2.py', 'rescore_name_iou_v2.py', 'object_ontology_v2.json']}
    if score_dir.exists() and json.loads((score_dir / 'identity.json').read_text()) != score_identity:
        raise ValueError('Scoring code changed; preserve prior metrics and re-score separately')
    score_dir.mkdir(exist_ok=True)
    write_json(score_dir / 'identity.json', score_identity)
    audit(rows, predictions, ObjectOntology.load(Path(__file__).with_name('object_ontology_v2.json')), score_dir)
    log('validation_ablation_complete', variant=args.variant, samples=len(rows))


if __name__ == '__main__':
    main()
