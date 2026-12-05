"""Run deterministic correctness tests; this is not a GPU resource/replay probe."""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import importlib.util
import json
from pathlib import Path
import platform
import sys
import time
import unittest


def emit(event: str, **values) -> None:
    """Print timestamped verification progress without external tracking services."""
    print(json.dumps(dict(time=datetime.now(timezone.utc).isoformat(), event=event, **values)), flush=True)


def main() -> None:
    """Require actual CPU autograd tests and persist a hash-bound verification result."""
    started = time.perf_counter()
    emit('cpu_verification_started', python=sys.executable)
    if importlib.util.find_spec('torch') is None:
        emit('cpu_verification_failed', reason='PyTorch is required; gradient tests must not be silently skipped')
        raise SystemExit(2)
    import torch
    root = Path(__file__).resolve().parent
    suite = unittest.defaultTestLoader.discover(str(root / 'tests'), pattern='test_*.py')
    result = unittest.TextTestRunner(verbosity=2).run(suite)
    success = result.wasSuccessful() and not result.skipped and result.testsRun > 0
    sources = sorted(root.glob('*.py')) + sorted((root / 'baseline').glob('*.py')) + sorted((root / 'tests').rglob('*.py')) + sorted((root / 'configs').glob('*.json'))
    report = dict(time=datetime.now(timezone.utc).isoformat(), success=success,
                  tests=result.testsRun, failures=len(result.failures), errors=len(result.errors),
                  skipped=len(result.skipped), seconds=time.perf_counter() - started,
                  python=platform.python_version(), torch=torch.__version__,
                  cuda_initialized=torch.cuda.is_initialized(), gpu_profile_executed=False,
                  gpu_process_resume_verified=False,
                  dependency_sha256={name: hashlib.sha256(Path(sys.modules[name].__file__).read_bytes()).hexdigest()
                                     for name in ('rewards', 'object_matching_v2', 'focus_contract',
                                                  'situation_prompt_v5', 'situation_prompt_v4')
                                     if name in sys.modules},
                  source_sha256={str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in sources})
    folder = root / 'verification'
    folder.mkdir(exist_ok=True)
    path = folder / 'CPU_VERIFIED.json'
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(report, indent=2) + '\n')
    temporary.replace(path)
    emit('cpu_verification_complete', **{k: v for k, v in report.items() if k not in ('source_sha256', 'time')}, report=str(path))
    if not success:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
