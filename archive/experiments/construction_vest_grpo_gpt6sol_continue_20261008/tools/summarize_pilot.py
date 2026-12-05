"""Summarize saved train candidates; never call a judge or evaluate held-out data."""
import json
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from legacy import load_preparation
from recovery import atomic_json, file_sha256


def main():
    """Count coordinate outputs and reward diversity from committed update records."""
    config = json.loads((ROOT/'configs/pilot50.json').read_text())
    output = Path(config['output_dir'])
    parser = load_preparation(config)['vest_parser']
    steps = [json.loads(p.read_text()) for p in sorted((output/'steps').glob('step-*.json'))]
    counts = Counter()
    windows = {}
    for label, selected in [('first10',steps[:10]),('last10',steps[-10:]),('all',steps)]:
        c = Counter()
        for step in selected:
            for row in step['records']:
                c['images'] += 1
                c['total_reward_zero_variance_groups'] += int(row['zero_variance'])
                for k, zero in row['zero_variance_by_component'].items():
                    c['zero_variance_'+k] += int(zero)
                for response in row['responses']:
                    parsed = parser.parse(response['text'])
                    c['responses'] += 1
                    c['bbox_key_present'] += int('bbox_2d' in response['text'])
                    c['coordinate_valid'] += int(parsed['coordinate_valid'])
                    c['format_valid'] += int(parsed['format_valid'])
                    c['terminated'] += int(response['terminated'])
        windows[label] = dict(c)
    ids = [r['id'] for step in steps for r in step['records']]
    report = {'status':'complete' if len(steps)==50 else 'partial','split':'train',
        'steps_completed':len(steps),'unique_images':len(set(ids)), 'image_exposures':len(ids),
        'windows':windows, 'full_validation':False,'test_evaluated':False,
        'quality_improvement_claimed':False,
        'mean_seconds_per_step':sum(s['seconds'] for s in steps)/len(steps) if steps else None,
        'peak_reserved_gib':max((s['peak_reserved_gib'] for s in steps),default=None),
        'step_files_sha256':{p.name:file_sha256(p) for p in sorted((output/'steps').glob('step-*.json'))},
        'limitations':['Different train images occur in first/last windows; changes are descriptive, not a controlled accuracy comparison.',
                       'Coordinate validity does not establish visual correctness or IoU.']}
    atomic_json(output/'PILOT_REPORT.json', report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
