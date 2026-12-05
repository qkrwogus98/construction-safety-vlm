"""Content-bound, training-only calibration shared by generation and the controller."""
from __future__ import annotations
import hashlib
import importlib.metadata
import json
from pathlib import Path
from core import stable_order


def digest(path):
    """Hash file contents without loading model weights into memory."""
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def sampling_contract(config):
    """Declare the identical SFT policy and unwarped sampling settings used for G3."""
    return dict(adapter=config['adapter_path'], dataset=config['dataset_dir'], seed=config['seed'],
                max_new_tokens=config['max_new_tokens'], num_generations=config['num_generations'],
                temperature=config['temperature'], top_p=config['top_p'], top_k=config['top_k'])


def panel(config):
    """Select 200 uniform hash-ranked train IDs before inspecting any model results."""
    root = Path(config['dataset_dir'])
    splits = {name: [json.loads(line) for line in (root / f'{name}.jsonl').read_text().splitlines() if line.strip()]
              for name in ('train', 'validation', 'test')}
    ids = {name: {row['id'] for row in rows} for name, rows in splits.items()}
    if any(len(ids[name]) != len(rows) for name, rows in splits.items()):
        raise ValueError('Duplicate dataset IDs')
    if ids['train'] & (ids['validation'] | ids['test']):
        raise ValueError('Calibration train IDs overlap evaluation IDs')
    selected = stable_order(splits['train'], config['seed'], epoch=731)[:200]
    if len(selected) != 200:
        raise ValueError('Calibration needs 200 training images')
    return selected


def fingerprints(config):
    """Bind adapter, data, preprocessing, scorer, sampler and installed inference packages."""
    root = Path(__file__).resolve().parent
    files = list(root.glob('*.py'))
    files += list(Path(config['training_backend']).glob('*.py'))
    files += list(Path(config['sft_code']).glob('*.py'))
    files += [Path(config['sft_config']), Path(config['sft_training_report']),
              Path(config['sft_code']) / 'object_ontology_v2.json']
    files += [Path(config['adapter_path']) / name for name in ('adapter_config.json', 'adapter_model.safetensors')]
    files += [Path(config['dataset_dir']) / name for name in
              ('manifest.json', 'contract.json', 'train.jsonl', 'validation.jsonl', 'test.jsonl')]
    return dict(files={str(path): digest(path) for path in sorted(set(files))},
                packages={name: importlib.metadata.version(name) for name in
                          ('torch', 'transformers', 'peft', 'numpy', 'Pillow')})


def verify_report(config):
    """Reaggregate the saved 800 judgments and reject stale or incomplete calibration."""
    path = Path(config['adaptive_accuracy']['baseline_report'])
    report = json.loads(path.read_text())
    if not report.get('complete') or report.get('split') != 'train' or report.get('samples') != 200:
        raise ValueError('G3 requires completed train200 calibration, not greedy validation/test accuracy')
    if report['sampling_contract'] != sampling_contract(config) or report['fingerprints'] != fingerprints(config):
        raise ValueError('Calibration policy, data, code, package or sampling identity changed')
    ids = [row['id'] for row in panel(config)]
    if report['ids'] != ids:
        raise ValueError('Calibration panel changed')
    correct = count = 0
    for identifier in ids:
        record_path = path.parent / 'records' / f'{identifier}.json'
        if digest(record_path) != report['record_sha256'][identifier]:
            raise ValueError('Calibration record changed')
        record = json.loads(record_path.read_text())
        if record['id'] != identifier or len(record['responses']) != config['num_generations']:
            raise ValueError('Wrong calibration group')
        for response in record['responses']:
            value = response['assessment_reward']
            if value not in (0, 1):
                raise ValueError('Calibration accuracy must be binary')
            correct += value
            count += 1
    if report['responses'] != count or report['correct'] != correct or report['accuracy'] != correct / count:
        raise ValueError('Calibration summary disagrees with saved responses')
    return report
