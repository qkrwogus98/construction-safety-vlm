"""Record measured accumulation comparison and pin the launch artifacts."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from recovery import atomic_json, file_sha256


def main():
    """Reject mismatched gates; compare seconds per image rather than per optimizer step."""
    v = ROOT/'verification'
    profiles = {str(n):json.loads((v/f'profile{n}/PROFILE.json').read_text()) for n in (2,4)}
    resume = json.loads((v/'resume/RESUME_VERIFICATION.json').read_text())
    judge = json.loads((v/'judge/JUDGE_PROFILE.json').read_text())
    key = profiles['2']['identity_key']
    if (any(p['status']!='complete' or not p['full_settings'] or not p['sampled_tokens_repeat_exact'] for p in profiles.values())
        or resume['status']!='passed' or resume['identity_key']!=key
        or judge['status']!='complete' or judge['identity_key']!=key or judge['rubric_status']!='passed'):
        raise ValueError('Pilot verification gates failed')
    measured = {n:{'mean_seconds_per_step':p['mean_seconds_per_update'],
                   'seconds_per_image':p['mean_seconds_per_update']/int(n),
                   'peak_reserved_gib':p['peak_reserved_gib']} for n,p in profiles.items()}
    comparison = {'status':'complete','measured':measured,'pilot_prompts_per_step':2,
       'batch4_speed_ratio_per_image':measured['2']['seconds_per_image']/measured['4']['seconds_per_image'],
       'interpretation':'Both settings accumulate serial image forwards; batch4 is not simultaneous multimodal batching.',
       'limitations':['Only two updates per setting, different image sets, fixture rewards and no API latency.',
                      'Changing accumulation changes optimizer update frequency; the 50-step pilot remains 100 images.']}
    atomic_json(v/'BATCH_COMPARISON.json',comparison)
    gates = ['profile2/PROFILE.json','resume/RESUME_VERIFICATION.json','judge/JUDGE_PROFILE.json']
    atomic_json(v/'READY.json',{'status':'passed','identity_key':key,
                 'gates_sha256':{p:file_sha256(v/p) for p in gates},
                 'judge_availability_not_rechecked':True,'new_api_calls':0})
    print(json.dumps(comparison,indent=2))


if __name__ == '__main__':
    main()
