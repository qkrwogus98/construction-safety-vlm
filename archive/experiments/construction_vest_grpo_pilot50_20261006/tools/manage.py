"""Explicit VEST verification/training commands; never auto-start the study."""
import argparse
import getpass
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from recovery import log_event


def paths():
    """Resolve every artifact from the script path, independent of shell variables."""
    # Keep pre-fix measurements intact; changed code needs fresh identity gates.
    verification = ROOT / "verification" / "prelaunch_fix_v1"
    return {
        "config": ROOT / "configs/grpo_vest_fulltrain.json",
        "preflight": verification / "preflight",
        "profile": verification / "gpu_profile_full",
        "replay": verification / "resume_full",
        "judge": verification / "judge_full",
    }


def command(mode, artifacts, resume=False):
    """Build reviewed argv lists; shell expansion and secret command arguments are absent."""
    config = json.loads(artifacts["config"].read_text())
    base = [sys.executable, "-u", str(ROOT / "train.py")]
    if mode == "stop":
        return base + ["stop", "--output", config["output_dir"]]
    if mode == "judge":
        return [sys.executable, "-u", str(ROOT / "judge_benchmark.py"),
                "--config", str(artifacts["config"]),
                "--resource-profile", str(artifacts["profile"] / "PROFILE.json"),
                "--output", str(artifacts["judge"]), "--rubric", "--live"]
    if mode == "train":
        return base + ["train", "--config", str(artifacts["config"]),
                "--output", config["output_dir"],
                "--profile", str(artifacts["profile"] / "PROFILE.json"),
                "--resume-verification", str(artifacts["replay"] / "RESUME_VERIFICATION.json"),
                "--judge-profile", str(artifacts["judge"] / "JUDGE_PROFILE.json"),
                "--accept-adaptation", "--live-judge"] + (["--resume"] if resume else [])
    output_key = {"preflight": "preflight", "profile": "profile", "verify-resume": "replay"}[mode]
    return base + [mode, "--config", str(artifacts["config"]), "--output", str(artifacts[output_key])]


def main():
    """Run only the requested stage; keep a hidden API key in process memory only."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("preflight", "profile", "verify-resume", "judge", "train", "stop"))
    parser.add_argument("--gpu", default="1")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prompt-key", action="store_true")
    parser.add_argument("--wait-profile-seconds", type=int, default=0)
    args = parser.parse_args()
    artifacts = paths()
    env = dict(os.environ, PYTHONHASHSEED="20260917", CUBLAS_WORKSPACE_CONFIG=":4096:8",
               TOKENIZERS_PARALLELISM="false", CUDA_VISIBLE_DEVICES=args.gpu)
    if args.mode == "judge":
        env["CUDA_VISIBLE_DEVICES"] = ""
    if args.mode in ("judge", "train"):
        judge_config = json.loads((ROOT / "preparation/judge_config.json").read_text())
        variable = judge_config["api_key_env"]
        if not env.get(variable) and args.prompt_key:
            entered = getpass.getpass("OPENAI_API_KEY (hidden; memory only): ").strip()
            if entered:
                env[variable] = entered
            del entered
        if not env.get(variable):
            raise SystemExit("API key missing: use --prompt-key inside a tmux terminal; never paste it into chat.")
    argv = command(args.mode, artifacts, args.resume)
    log_event(ROOT, "manager_started", mode=args.mode, gpu=args.gpu, resume=args.resume,
              study_training_requested=args.mode == "train")
    if args.wait_profile_seconds:
        if args.mode != "judge" or not 1 <= args.wait_profile_seconds <= 7200:
            raise SystemExit("Profile waiting is restricted to the bounded judge probe (1..7200 seconds).")
        profile = artifacts["profile"] / "PROFILE.json"
        deadline = time.monotonic() + args.wait_profile_seconds
        log_event(ROOT, "judge_waiting_for_resource_profile", timeout_seconds=args.wait_profile_seconds)
        while not profile.exists():
            events = artifacts["profile"] / "events.jsonl"
            if events.exists() and any(json.loads(line).get("event") == "command_failed"
                                       for line in events.read_text().splitlines() if line.strip()):
                raise SystemExit("GPU profile failed; API probe was not started.")
            if time.monotonic() >= deadline:
                raise SystemExit("GPU profile wait expired; API probe was not started.")
            time.sleep(5)
        if json.loads(profile.read_text()).get("status") != "complete":
            raise SystemExit("GPU profile did not pass; API probe was not started.")
    result = subprocess.run(argv, cwd=ROOT.parent, env=env, check=False)
    log_event(ROOT, "manager_completed", mode=args.mode, exit_code=result.returncode)
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()
