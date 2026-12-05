"""Owned subprocess bridge: HF autograd stays in .venv, vLLM stays in conda."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import select
import shutil
import subprocess
import time

from core import rollout_seed

CLIENT = None


def file_hash(path):
    """Hash local assets to prevent stale adapters or changed image inputs."""
    digest = hashlib.sha256()
    with Path(path).open('rb') as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_python(settings):
    """Resolve an existing interpreter only; never install or mutate an environment."""
    explicit = settings.get('python')
    if explicit:
        path = Path(explicit).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f'vLLM Python missing: {path}')
        return str(path)
    for home in ('anaconda3', 'miniconda3', 'miniforge3'):
        path = Path.home()/home/'envs'/settings.get('conda_env', 'vllm')/'bin/python'
        if path.is_file():
            return str(path.resolve())
    raise FileNotFoundError('Existing vLLM environment not found; set vllm.python')


def probe_environment(settings):
    """Inspect worker packages/API without initializing CUDA or downloading models."""
    python = resolve_python(settings)
    worker = Path(__file__).with_name('vllm_worker.py')
    result = subprocess.run([python, str(worker), '--probe'], text=True,
                            capture_output=True, timeout=90, check=True)
    data = json.loads(result.stdout)
    if Path(data['python']).resolve() != Path(python).resolve():
        raise ValueError('Environment probe used an unexpected Python interpreter')
    return data


def validate_settings(config):
    """Reject unsafe resource defaults and ambiguous generation configurations."""
    v = config['vllm']
    for key in ('validation_batch_size', 'max_num_seqs', 'max_num_batched_tokens',
                'max_lora_rank', 'request_timeout_seconds'):
        if type(v.get(key)) is not int or v[key] <= 0:
            raise ValueError(f'Positive integer vllm.{key} required')
    fraction = v.get('gpu_memory_utilization')
    if isinstance(fraction, bool) or not isinstance(fraction, (int, float)) or not 0 < fraction < 1:
        raise ValueError('Explicit fractional vLLM memory budget required')
    if fraction + config['cuda_memory_fraction'] > .90:
        raise ValueError('Trainer and vLLM configured fractions leave less than 10% headroom')
    if v.get('enable_prefix_caching') is not False or v.get('enforce_eager') is not True:
        raise ValueError('Initial verified path requires no prefix cache and eager execution')
    if v['max_num_seqs'] < max(config['prompts_per_step'] * config['num_generations'],
                               v['validation_batch_size']):
        raise ValueError('Worker sequence budget must cover one complete requested batch')


def validate_outputs(requests, outputs, eos_ids):
    """Enforce exact identity, behavior-token alignment, finite probabilities and EOS."""
    expected = [r['key'] for r in requests]
    if len(set(expected)) != len(expected) or [x['key'] for x in outputs] != expected:
        raise ValueError('Reordered, missing or duplicate vLLM outputs')
    eos = set(eos_ids if isinstance(eos_ids, (list, tuple)) else [eos_ids])
    for request, item in zip(requests, outputs):
        ids, probs = item['token_ids'], item['logprobs']
        if not ids or len(ids) != len(probs) or len(ids) > request['max_tokens']:
            raise ValueError('Invalid generated-token/logprob lengths')
        if any(type(token) is not int or token < 0 for token in ids):
            raise ValueError('Invalid generated token ID')
        if any(not math.isfinite(p) or p > 1e-5 for p in probs):
            raise ValueError('Invalid behavior log probability')
        if item['prompt_token_ids'] != request['expected_prompt_ids']:
            raise ValueError('HF/vLLM prompt tokens differ after image expansion')
        if any(t in eos for t in ids[:-1]):
            raise ValueError('vLLM returned tokens after EOS')
        if item['finish_reason'] not in ('stop', 'length'):
            raise ValueError('Unexpected engine finish reason')
        if item['finish_reason'] == 'stop' and ids[-1] not in eos:
            raise ValueError('Stop without returned EOS; do not fabricate an unscored token')


class VLLMClient:
    """Sequential authenticated-by-pipes RPC to this trainer's private worker."""

    def __init__(self, config, source, output, log):
        """Start only the owned worker and initialize a bounded inference model."""
        validate_settings(config)
        self.config, self.source, self.output, self.log = config, source, Path(output), log
        self.version, self.seq, self.buffer = None, 0, b''
        self.closed = False
        self.snapshots = self.output/'rollout_adapters'
        self.snapshots.mkdir(exist_ok=True)
        self.stderr = (self.output/'vllm_worker.log').open('ab')
        env = os.environ.copy()
        env.update(VLLM_ENABLE_V1_MULTIPROCESSING='0', TOKENIZERS_PARALLELISM='false',
                   VLLM_WORKER_MULTIPROC_METHOD='spawn', HF_HUB_OFFLINE='1',
                   TRANSFORMERS_OFFLINE='1')
        command = [resolve_python(config['vllm']), '-u', str(Path(__file__).with_name('vllm_worker.py'))]
        self.child = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                      stderr=self.stderr, env=env, bufsize=0)
        self.log('vllm_worker_started', python=command[0], log=str(self.output/'vllm_worker.log'))
        try:
            info = self.rpc('init', dict(engine=config['vllm'], source=source, seed=config['seed']))
            self.eos_ids = info['eos_ids']
        except BaseException:
            self.close()
            raise

    def rpc(self, action, payload):
        """Use bounded reads and sequence checks; never retry an ambiguous operation."""
        if self.closed or self.child.poll() is not None:
            raise RuntimeError('Owned vLLM worker is unavailable; see vllm_worker.log')
        self.seq += 1
        request = dict(seq=self.seq, action=action, payload=payload)
        self.child.stdin.write((json.dumps(request, allow_nan=False)+'\n').encode())
        self.child.stdin.flush()
        deadline = time.monotonic() + self.config['vllm']['request_timeout_seconds']
        while b'\n' not in self.buffer:
            remaining = deadline-time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f'vLLM {action} timed out; no update committed')
            ready, _, _ = select.select([self.child.stdout], [], [], min(remaining, 1.))
            if ready:
                chunk = os.read(self.child.stdout.fileno(), 65536)
                if not chunk:
                    raise RuntimeError('vLLM worker closed output; see worker log')
                self.buffer += chunk
        line, self.buffer = self.buffer.split(b'\n', 1)
        response = json.loads(line)
        if response.get('seq') != self.seq or response.get('ok') is not True:
            raise RuntimeError(f'vLLM {action} failed: {response}')
        return response['result']

    def sync(self, model, step):
        """Publish a fresh immutable LoRA version before each generation phase."""
        if self.version == step:
            return
        import torch
        started = time.perf_counter()
        adapter = self.snapshots/f'step-{step:08d}'
        # Resume may have left a snapshot of an uncommitted update. Never reuse it.
        if adapter.exists():
            prior = self.snapshots/f'prior-{step:08d}-{time.time_ns()}'
            adapter.rename(prior)
        with torch.no_grad():
            model.save_pretrained(str(adapter), safe_serialization=True)
        hashes = {name:file_hash(adapter/name) for name in ('adapter_config.json', 'adapter_model.safetensors')}
        ack = self.rpc('sync', dict(adapter_path=str(adapter), adapter_id=step+1, hashes=hashes))
        if ack.get('adapter_id') != step+1 or ack.get('hashes') != hashes:
            raise ValueError('Worker failed to acknowledge exact current LoRA weights')
        self.version = step
        self.log('vllm_adapter_synced', step=step, hashes=hashes, seconds=time.perf_counter()-started)
        # Only own disposable snapshots, never training checkpoints or source SFT.
        for old in self.snapshots.iterdir():
            if old.is_dir() and old != adapter and (old.name.startswith('step-') or old.name.startswith('prior-')):
                shutil.rmtree(old)

    def generate(self, rows, processor, backend, source_config, step, count, greedy, expected_version):
        """Batch all prompts/candidates with independent stable per-request seeds."""
        if self.version != expected_version:
            raise ValueError('Stale worker adapter: sync required before generation')
        import torch
        from common import chat
        requests = []
        for row in rows:
            if file_hash(row['image']) != row['image_sha256']:
                raise ValueError('Changed rollout image')
            prefix = backend.prompt_inputs(processor, row)
            ids = prefix['input_ids'][0].tolist()
            audits = {key:dict(shape=list(value.shape), dtype=str(value.dtype),
                sha256=hashlib.sha256(value.detach().cpu().contiguous().numpy().tobytes()).hexdigest())
                for key, value in prefix.items()}
            if len(ids)+self.config['max_new_tokens'] > source_config['max_length']:
                raise ValueError('Prompt plus generation exceeds model length')
            prompt = processor.apply_chat_template(chat(row, False), tokenize=False, add_generation_prompt=True)
            for candidate in range(count):
                requests.append(dict(key=f'{row["id"]}:{candidate}', id=row['id'], image=row['image'],
                    image_sha256=row['image_sha256'], prompt=prompt, expected_prompt_ids=ids,
                    expected_tensor_audits=audits,
                    seed=rollout_seed(self.config['seed'], step, row['id'], candidate),
                    greedy=greedy, max_tokens=self.config['max_new_tokens']))
            del prefix
        outputs = self.rpc('generate', dict(requests=requests, adapter_id=expected_version+1))['outputs']
        validate_outputs(requests, outputs, self.eos_ids)
        grouped = []
        for start in range(0, len(outputs), count):
            group = []
            for item, request in zip(outputs[start:start+count], requests[start:start+count]):
                ids = torch.tensor(item['token_ids'], dtype=torch.long)
                group.append(dict(ids=ids, answer=processor.tokenizer.decode(ids, skip_special_tokens=True),
                    terminated=item['finish_reason']=='stop', old_logps=torch.tensor(item['logprobs'],dtype=torch.float32),
                    seed=request['seed']))
            grouped.append(group)
        return grouped

    def close(self):
        """Close owned input so the worker exits at a request boundary; never kill a PID."""
        if self.closed:
            return
        self.closed = True
        try:
            self.child.stdin.close()
        except (BrokenPipeError, OSError):
            pass
        try:
            self.child.wait(timeout=30)
        except subprocess.TimeoutExpired:
            self.log('vllm_worker_draining', note='stdin closed; worker exits after current request; no PID kill')
        self.stderr.close()


def start_client(config, source, output, log):
    """Create exactly one engine owned by this trainer process."""
    global CLIENT
    if CLIENT is not None:
        raise RuntimeError('Worker already exists')
    CLIENT = VLLMClient(config, source, output, log)
    return CLIENT


def get_client():
    """Retrieve an initialized worker rather than silently creating another model."""
    if CLIENT is None:
        raise RuntimeError('vLLM client not initialized')
    return CLIENT


def close_client():
    """Finish the private worker on normal, failed or cooperative trainer exit."""
    global CLIENT
    if CLIENT is not None:
        CLIENT.close()
        CLIENT = None
