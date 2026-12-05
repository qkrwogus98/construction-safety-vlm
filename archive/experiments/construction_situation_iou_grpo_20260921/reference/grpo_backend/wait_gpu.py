"""Wait for other GPU-0 jobs without stopping them or changing their settings."""
import argparse
from datetime import datetime, timezone
import json
import subprocess
import time


def main():
    """Require three idle snapshots before profiling; fail on query errors or timeout."""
    p = argparse.ArgumentParser()
    p.add_argument("--timeout-hours", type=float, default=24)
    args = p.parse_args()
    start, idle, last_log = time.monotonic(), 0, 0
    while time.monotonic() - start < args.timeout_hours * 3600:
        result = subprocess.run(["nvidia-smi", "-i", "0", "--query-compute-apps=pid",
                                 "--format=csv,noheader,nounits"], capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(result.stderr.strip() or result.stdout.strip())
        lines = [s.strip() for s in result.stdout.splitlines() if s.strip()]
        if any(not s.isdigit() for s in lines):
            raise RuntimeError(f"Unexpected GPU process query: {lines}")
        pids = [int(s) for s in lines]
        idle = idle + 1 if not pids else 0
        now = time.monotonic()
        if now - last_log >= 300 or idle == 3:
            print(json.dumps(dict(time=datetime.now(timezone.utc).isoformat(),
                event="gpu_available" if idle == 3 else "waiting_for_existing_gpu_jobs",
                pids=pids, waited_seconds=round(now - start))), flush=True)
            last_log = now
        if idle == 3:
            return
        time.sleep(30)
    raise TimeoutError("GPU remained occupied for the bounded queue window")


if __name__ == "__main__":
    main()
