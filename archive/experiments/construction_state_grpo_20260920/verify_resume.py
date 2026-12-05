"""Compare continuous versus stop/resume profile runs, excluding wall-clock time."""
import argparse
import json
from pathlib import Path

from bootstrap import ROOT
from evidence_grpo.io_utils import read_json, sha256, write_json_atomic


def equal(a, b):
    """Compare nested optimizer and RNG state including exact tensors/arrays."""
    import torch
    import numpy as np
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and torch.equal(a, b)
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and np.array_equal(a, b)
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(equal(a[k], b[k]) for k in a)
    if isinstance(a, (tuple, list)):
        return type(a) is type(b) and len(a) == len(b) and all(equal(x, y) for x, y in zip(a, b))
    return a == b


def main():
    """Write a comparison report and exit nonzero if deterministic replay fails."""
    import torch
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--continuous", type=Path, required=True)
    p.add_argument("--resumed", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    a, b = args.continuous, args.resumed
    checks = {"identity": read_json(a / "identity.json") == read_json(b / "identity.json")}
    ca, cb = (p / read_json(p / "LATEST.json")["checkpoint"] for p in (a, b))
    checks["latest_step"] = ca.name == cb.name
    checks["adapter_bitwise"] = sha256(ca / "adapter_model.safetensors") == sha256(cb / "adapter_model.safetensors")
    checks["state_bitwise"] = equal(torch.load(ca / "state.pt", map_location="cpu", weights_only=False),
                                   torch.load(cb / "state.pt", map_location="cpu", weights_only=False))
    files_a, files_b = sorted((a / "steps").glob("*.json")), sorted((b / "steps").glob("*.json"))
    checks["step_files"] = [p.name for p in files_a] == [p.name for p in files_b]
    for pa, pb in zip(files_a, files_b):
        left, right = read_json(pa), read_json(pb)
        for key in ("records", "loss", "gradient_norm", "dual_update", "components"):
            checks[f"{pa.stem}_{key}"] = left[key] == right[key]
    result = {"passed": all(checks.values()), "checks": checks,
              "scope": "Same hardware, packages, frozen inputs and config; not a cross-platform guarantee."}
    write_json_atomic(args.output, result)
    print(json.dumps(result, indent=2))
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
