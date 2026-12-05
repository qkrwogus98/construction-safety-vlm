"""Resume the approved 4800 checkpoint with bounded 503/timeout retries."""
from __future__ import annotations

import getpass
import json
import sys
import warnings
from pathlib import Path

from launch_fulltrain import (ROOT, TOTAL_STEPS, child_environment, commands, existing_run,
                             run_logged, status, validate_contract, validate_judge_profile,
                             wait_for_resources, RunLock)
from retry_entry import verify_extension


def launch():
    """Keep credentials in memory and check live API access before GPU replay."""
    info, config, _, checkpoint = verify_extension()
    judge_config = json.loads(Path(config["judge_config"]).read_text())
    validate_contract(config, judge_config)  # SDK retries remain zero; outer policy is separate.
    if existing_run(config, resume=True):
        return
    env = child_environment(config)
    variable = judge_config["api_key_env"]
    fields = {"total_steps": TOTAL_STEPS, "resume_step": info["resume_step"],
              "physical_gpu": 0, "extension_key": info["key"], "retry_policy": info["policy"],
              "save_steps": 100}
    try:
        status("awaiting_private_key", training_started=False, **fields)
        key = env.get(variable)
        if not key:
            if not sys.stdin.isatty():
                raise RuntimeError("Private terminal API key input required")
            with warnings.catch_warnings():
                warnings.simplefilter("error", getpass.GetPassWarning)
                key = getpass.getpass("OPENAI_API_KEY (hidden; memory only): ").strip()
        if not key:
            raise RuntimeError("API key missing")
        env[variable] = key
        del key
        ready = wait_for_resources()
        judge, finish, train = commands(ROOT / "configs/grpo_vest_fulltrain.json", config, resume=True)
        status("judge_cache_verification", training_started=False, **fields)
        run_logged(judge, env, "fulltrain_judge_verification.log")
        validate_judge_profile(ready["identity_key"])
        run_logged(finish, {k: v for k, v in env.items() if k != variable}, "fulltrain_launch_gate.log")
        status("live_api_probe", training_started=False, **fields)
        entry = str(ROOT / "tools/retry_entry.py")
        run_logged([sys.executable, "-B", "-u", entry, "--probe"], env, "fulltrain_retry_probe.log")
        train[3] = entry
        status("training_process_running", training_started=True, checkpoint=str(checkpoint), **fields)
        run_logged(train, env, "fulltrain_train.log")
        state = json.loads((Path(config["output_dir"]) / "STATUS.json").read_text())
        if state.get("status") == "complete" and state.get("step") != TOTAL_STEPS:
            raise ValueError("Full epoch incomplete")
        if state.get("status") not in ("complete", "interrupted"):
            raise RuntimeError("Training did not finish or save an interruption")
        status(state["status"], training_started=True, completed_step=state.get("step"), **fields)
    finally:
        env.pop(variable, None)


def main():
    """Use the existing launcher lock and sanitize every terminal failure."""
    with RunLock(ROOT / "fulltrain_launcher_lock"):
        try:
            launch()
        except Exception as exc:
            status("failed", error_type=type(exc).__name__, retry_enabled=True)
            print("Retry launcher stopped; inspect stage logs. Error type:", type(exc).__name__, flush=True)
            raise SystemExit(1) from None


if __name__ == "__main__":
    main()
