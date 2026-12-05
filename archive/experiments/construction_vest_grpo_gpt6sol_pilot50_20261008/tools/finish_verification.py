"""Pin fresh resource/replay evidence and the actual Sol judge audit separately."""
import argparse
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from recovery import atomic_json, file_sha256, log_event


def finish(resources_only=False):
    """Keep resource readiness distinct from readiness for real reward updates."""
    v = ROOT / 'verification'
    profile = json.loads((v / 'profile2/PROFILE.json').read_text())
    resume = json.loads((v / 'resume/RESUME_VERIFICATION.json').read_text())
    key = profile['identity_key']
    if (profile['status'] != 'complete' or not profile['full_settings']
            or not profile['sampled_tokens_repeat_exact'] or resume['status'] != 'passed'
            or not resume['full_settings'] or resume['identity_key'] != key):
        raise ValueError('Resource or exact-resume verification failed')
    gates = ['profile2/PROFILE.json', 'resume/RESUME_VERIFICATION.json']
    result = {'status': 'passed', 'identity_key': key, 'production_training_started': False,
              'mean_gpu_seconds_per_update': profile['mean_seconds_per_update'],
              'peak_reserved_gib': profile['peak_reserved_gib'], 'live_judge_validated': False}
    if not resources_only:
        judge = json.loads((v / 'judge/JUDGE_PROFILE.json').read_text())
        if (judge['status'] != 'complete' or judge['identity_key'] != key
                or judge['rubric_status'] != 'passed' or not judge['live_api_measured']
                or judge['model_requested'] != 'gpt-6-sol'
                or judge['model_returned'] != 'gpt-6-sol'):
            raise ValueError('Fresh GPT-6 Sol judge verification failed')
        gates.append('judge/JUDGE_PROFILE.json')
        result.update(live_judge_validated=True, model_requested=judge['model_requested'],
                      model_returned=judge['model_returned'],
                      judge_api_calls=judge['unique_cached_requests'])
    result['gates_sha256'] = {p: file_sha256(v / p) for p in gates}
    name = 'RESOURCE_READY.json' if resources_only else 'READY.json'
    atomic_json(v / name, result)
    log_event(ROOT, 'resource_verification_passed' if resources_only else 'all_verification_passed', **result)
    print(json.dumps(result, indent=2), flush=True)


def main():
    """Expose resource-only completion while keeping real judge checks mandatory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--resources-only', action='store_true')
    finish(parser.parse_args().resources_only)


if __name__ == '__main__':
    main()
