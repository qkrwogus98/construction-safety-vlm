"""Compare uninterrupted and interrupted GPU profiles before permitting a pilot."""
import argparse
import json
from pathlib import Path


def equal_trees(a, b):
    """Compare optimizer/RNG trees including tensor and NumPy values exactly."""
    import numpy as np
    import torch
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a.cpu(), b.cpu())
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and np.array_equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(equal_trees(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return type(a) is type(b) and len(a) == len(b) and all(equal_trees(x, y) for x, y in zip(a, b))
    return a == b


def main():
    """Fail closed unless adapter, optimizer, RNG, rewards and sampled texts reproduce."""
    import torch
    from safetensors.torch import load_file
    p = argparse.ArgumentParser()
    p.add_argument("--continuous", required=True)
    p.add_argument("--resumed", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args()
    roots = [Path(args.continuous), Path(args.resumed)]
    reports = [json.loads((r / "REPORT.json").read_text()) for r in roots]
    if not all(r["completed"] for r in reports) or reports[0]["identity"] != reports[1]["identity"]:
        raise ValueError("Profiles incomplete or identities differ")
    step = reports[0]["step"]
    if step != reports[1]["step"]:
        raise ValueError("Different horizons")
    ckpts = [r / f"checkpoint-{step}" for r in roots]
    adapters = [load_file(str(p / "adapter_model.safetensors")) for p in ckpts]
    states = [torch.load(p / "state.pt", map_location="cpu", weights_only=False) for p in ckpts]
    checks = dict(adapter_bitwise=equal_trees(*adapters), state_bitwise=equal_trees(*states))
    for i in range(1, step + 1):
        pair = [json.loads((r / "steps" / f"step-{i:06d}.json").read_text()) for r in roots]
        checks[f"step_{i}_rollouts"] = pair[0]["records"] == pair[1]["records"]
        for key in ("mean_sft_ce", "mean_rl_loss", "gradient_norm"):
            checks[f"step_{i}_{key}"] = pair[0][key] == pair[1][key]
    report = dict(passed=all(checks.values()), checks=checks, identity=reports[0]["identity"],
                  scope="same single GPU, installed packages, code, data and configuration")
    Path(args.out).write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(dict(event="grpo_resume_verified", passed=report["passed"], checks=checks)), flush=True)
    if not report["passed"]:
        raise SystemExit("Exact resume validation failed; do not start pilot")


if __name__ == "__main__":
    main()
