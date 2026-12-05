"""Separate validation protocol for one situation linked to multiple object observations."""
import argparse
import json
import os
from pathlib import Path

from common import log, read_rows, sha, write_json, write_rows
from situation_prompt_v4 import build_prompt, parse_links, scoring_text, situation_text
from object_matching_v2 import ObjectOntology
from rescore_name_iou_v2 import score_saved
from syntax_audit_v3 import parse_status, status_summary
from validation_format_v3 import panel


def code_identity():
    """Hash shared prompt/parser/metric dependencies to prevent incompatible resume."""
    names = ['validation_situation_v4.py', 'situation_prompt_v4.py', 'validation_format_v3.py',
             'syntax_audit_v3.py', 'object_matching_v2.py', 'rescore_name_iou_v2.py',
             'object_ontology_v2.json', 'common.py']
    return {name: sha(Path(__file__).with_name(name)) for name in names}


def evaluate(rows, predictions, out):
    """Score localization and source-label agreement, with separate ID diagnostics."""
    converted = {i: {**p, 'answer': scoring_text(p['answer'])} for i, p in predictions.items()}
    ontology = ObjectOntology.load(Path(__file__).with_name('object_ontology_v2.json'))
    geometry, details, scenarios = score_saved(rows, converted, ontology)
    statuses = [{'id': r['id'], 'reference': r['assessment'],
                 **parse_status(predictions[r['id']]['answer'])} for r in rows]
    links = [{'id': r['id'], **parse_links(predictions[r['id']]['answer'])} for r in rows]
    summary = {'protocol': 'single_situation_v4_3_binary_clear_primary', 'source_label_agreement': status_summary(statuses),
               'name_iou': geometry,
               'link_structure_diagnostic': {'valid': sum(bool(v['valid_structure']) for v in links),
                                             'samples': len(rows), 'is_semantic_accuracy': False},
               'gpt_judge': 'not_run',
               'bertscore': {'status': 'not_run', 'scope': 'Situation field only; legacy reference situation only'},
               'scope_warning': 'Evaluation uses only images with one clearly observable primary safety-related situation.'}
    for name, data in [('metrics.json', summary), ('bbox_details.json', details),
                       ('status_details.json', statuses), ('scenario_metrics.json', scenarios),
                       ('link_details.json', links)]:
        write_json(out / name, data)
    # Prepared for a later versioned BERTScore run; these are Situation texts, not BERT scores.
    write_rows(out / 'situation_pairs.jsonl', [{'id': r['id'],
        'candidate_situation': situation_text(predictions[r['id']]['answer']),
        'reference_situation': situation_text(r['answer'], allow_legacy_reference=True)} for r in rows])
    log('situation_scoring_complete', samples=len(rows), out=str(out))


def main():
    """Prepare the same validation IDs; API generation requires the explicit --run flag."""
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--run', action='store_true')
    p.add_argument('--max-output-tokens', type=int, default=1024)
    args = p.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    root = Path(cfg['dataset_dir'])
    source = root / 'validation.jsonl'
    manifest = json.loads((root / 'manifest.json').read_text())
    if sha(source) != manifest['export_sha256']['validation']:
        raise ValueError('Validation checksum mismatch')
    rows = [{**r, 'prompt': build_prompt(r)} for r in panel(read_rows(source), cfg['seed'])]
    out = Path(args.out)
    identity = {'protocol': 'single_situation_v4_3_binary_clear_primary', 'ids': [r['id'] for r in rows],
                'source_sha256': sha(source), 'code_sha256': code_identity(), 'seed': cfg['seed'],
                'scope': 'binary assessment; one clearly observable primary situation; multiple object observations; English output; no Reason field'}
    idpath = out / 'panel_identity.json'
    if idpath.exists() and json.loads(idpath.read_text()) != identity:
        raise ValueError('Protocol changed: use a new directory')
    out.mkdir(parents=True, exist_ok=True)
    write_json(idpath, identity)
    write_rows(out / 'requests.jsonl', [{k: r[k] for k in
               ('id', 'image', 'image_sha256', 'width', 'height', 'prompt')} for r in rows])
    log('situation_panel_ready', samples=len(rows), out=str(out))
    if not args.run:
        return
    model_name = os.environ.get('OPENAI_GENERATOR_MODEL')
    if not model_name or not os.environ.get('OPENAI_API_KEY'):
        raise ValueError('Set API key and generator model in the shell')
    from gpt51_vqa_pilot import generate_one, generation_function_sha256
    from openai import OpenAI
    run = out / 'generation'
    run.mkdir(exist_ok=True)
    rid = {**identity, 'model': model_name, 'max_output_tokens': args.max_output_tokens,
           'generation_sha256': generation_function_sha256(), 'requests_sha256': sha(out / 'requests.jsonl')}
    ridpath = run / 'identity.json'
    if ridpath.exists() and json.loads(ridpath.read_text()) != rid:
        raise ValueError('Model or generation settings changed: use a new directory')
    write_json(ridpath, rid)
    client = OpenAI(max_retries=0, timeout=120)
    predictions = {}
    log('situation_generation_start', model=model_name, samples=len(rows))
    for i, row in enumerate(rows, 1):
        if sha(row['image']) != row['image_sha256']:
            raise ValueError('Source image changed')
        path = run / f'prediction-{i:06d}.json'
        if path.exists():
            result = json.loads(path.read_text())
            if result['id'] != row['id']:
                raise ValueError('Cached ID mismatch')
        else:
            result = generate_one(client, model_name, row, args.max_output_tokens)
            write_json(path, result)
        predictions[row['id']] = result
        log('situation_prediction_saved', done=i, total=len(rows))
    evaluate(rows, predictions, run)


if __name__ == '__main__':
    main()
