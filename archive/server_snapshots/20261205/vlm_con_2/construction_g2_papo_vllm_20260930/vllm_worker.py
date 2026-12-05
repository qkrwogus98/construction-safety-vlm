"""Private line-JSON vLLM subprocess; imports CUDA libraries only for ``init``.

Each input is {"seq": ..., "action": ..., "payload": {...}}. Responses
are {"seq": ..., "ok": bool, "result": ...} or an explicit error. stdout
is exclusively protocol; library/worker diagnostics are redirected to stderr.
No engine API is called by ``probe``. Generation never changes model weights.
"""
from __future__ import annotations

import ast
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time
import traceback


def log(event, **fields):
    """Emit auditable timestamps to stderr without contaminating JSON replies."""
    print(json.dumps(dict(time=datetime.now(timezone.utc).isoformat(), event=event,
                          **fields), ensure_ascii=False), file=sys.stderr, flush=True)


def sha256(path):
    """Hash a file without loading a whole adapter into CPU memory."""
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def tensor_digest(tensor):
    """Hash contiguous tensor bytes; dtype and shape are separate audit fields."""
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def _source_signatures(path, class_name):
    """Read installed API definitions using AST, without importing vLLM or torch."""
    if not path.is_file():
        return {}
    tree = ast.parse(path.read_text())
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == class_name:
            return {item.name: ast.unparse(item.args) for item in node.body
                    if isinstance(item, (ast.FunctionDef, ast.AsyncFunctionDef))}
    return {}


def probe():
    """Report installed versions and API source signatures without a CUDA import."""
    packages = {}
    for name in ('vllm', 'torch', 'transformers', 'safetensors', 'Pillow'):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    torch_module = sys.modules.get('torch')
    cuda_initialized = bool(torch_module and torch_module.cuda.is_initialized())
    result = dict(python=sys.executable, versions=packages, cuda_initialized=cuda_initialized,
                  note='Metadata/AST only; GPU compatibility is not verified.')
    if packages['vllm']:
        # Editable installations may store only .dist-info in site-packages.
        # Finding the top-level spec locates source without executing vllm.
        spec = importlib.util.find_spec('vllm')
        if spec is None or not spec.origin:
            raise RuntimeError('vLLM metadata exists but source cannot be located')
        base = Path(spec.origin).parent
        files = {'llm': ('entrypoints/llm.py', 'LLM'),
                 'engine_v1': ('v1/engine/llm_engine.py', 'LLMEngine'),
                 'engine_args': ('engine/arg_utils.py', 'EngineArgs')}
        result['source_root'] = str(base)
        result['apis'] = {key: _source_signatures(base / rel, cls)
                          for key, (rel, cls) in files.items()}
        result['source_hashes'] = {rel: sha256(base / rel) for rel, _ in files.values()
                                   if (base / rel).is_file()}
    return result


def validate_adapter(path, expected_hashes):
    """Require an immutable safetensors adapter with all supplied hashes checked."""
    path = Path(path).resolve(strict=True)
    required = {'adapter_config.json', 'adapter_model.safetensors'}
    if not isinstance(expected_hashes, dict) or not required <= set(expected_hashes):
        raise ValueError('Adapter hashes must include config and safetensors weights')
    for name, expected in expected_hashes.items():
        relative = Path(name)
        if relative.is_absolute() or '..' in relative.parts:
            raise ValueError('Adapter hash keys must be relative contained file names')
        file = (path / name).resolve(strict=True)
        if not file.is_relative_to(path) or sha256(file) != expected:
            raise ValueError(f'Adapter hash mismatch or escaping path: {name}')
    config = json.loads((path / 'adapter_config.json').read_text())
    if config.get('peft_type') != 'LORA' or config.get('bias', 'none') != 'none':
        raise ValueError('Only bias-free PEFT LoRA adapters are supported')
    if config.get('modules_to_save') or config.get('use_dora', False):
        raise ValueError('modules_to_save and DoRA are not supported by this bridge')
    targets = config.get('target_modules', [])
    if not isinstance(targets, list) or not targets:
        raise ValueError('Explicit target_modules list is required')
    if any(any(part in name.lower() for part in ('visual', 'vision', 'merger'))
           for name in targets):
        raise ValueError('This bridge supports language-only LoRA')
    return path, config


def completion_record(request, output, eos_ids):
    """Validate exact generated tokens/logprobs, retaining the real EOS token."""
    prompt_ids = list(output.prompt_token_ids or [])
    if prompt_ids != request['expected_prompt_ids']:
        raise ValueError(f"vLLM expanded prompt differs from HF: {request['key']}")
    if len(output.outputs) != 1:
        raise ValueError('Each candidate request must return exactly one completion')
    completion = output.outputs[0]
    ids = [int(token) for token in completion.token_ids]
    if not ids or len(ids) > request['max_tokens']:
        raise ValueError('Empty completion or output exceeds requested budget')
    table = completion.logprobs
    if table is None or len(table) != len(ids):
        raise ValueError('Chosen-token logprobs must align with every generated token')
    chosen = []
    for token, entries in zip(ids, table):
        if entries is None or token not in entries:
            raise ValueError(f'Missing behavior logprob for generated token {token}')
        value = float(entries[token].logprob)
        if not math.isfinite(value) or value > 1e-5:
            raise ValueError('Invalid chosen-token behavior logprob')
        chosen.append(value)
    eos_positions = [index for index, token in enumerate(ids) if token in eos_ids]
    if eos_positions and eos_positions != [len(ids) - 1]:
        raise ValueError('EOS inside completion or ambiguous trailing EOS/padding')
    reason = completion.finish_reason
    if reason not in ('stop', 'length'):
        raise ValueError(f'Unexpected finish reason: {reason}')
    if reason == 'stop' and not eos_positions:
        raise ValueError('Stopped completion is missing its terminal EOS token')
    if reason == 'length' and len(ids) != request['max_tokens']:
        raise ValueError('Length termination occurred before the explicit token budget')
    return dict(key=request['key'], id=request['id'], token_ids=ids,
                logprobs=chosen, finish_reason=reason, stop_reason=completion.stop_reason,
                prompt_token_ids=prompt_ids, terminated=bool(eos_positions),
                hit_token_budget=len(ids) >= request['max_tokens'])


class Worker:
    """Own one offline engine and one immutable adapter version at a time."""

    def __init__(self):
        """Keep module import and metadata probing free of CUDA side effects."""
        self.llm = None
        self.adapter = None
        self.adapter_path = None
        self.adapter_hashes = None
        self.seen_adapters = {}
        self.seen_paths = {}

    def initialize(self, payload):
        """Construct the requested local engine with explicit conservative settings."""
        if self.llm is not None:
            raise RuntimeError('Worker has already been initialized')
        from transformers import AutoProcessor, GenerationConfig
        from vllm import LLM, SamplingParams
        from vllm.lora.request import LoRARequest
        source = payload['source']
        engine = dict(payload.get('engine', {}))
        allowed = {'gpu_memory_utilization', 'max_num_seqs', 'max_num_batched_tokens',
                   'max_lora_rank', 'mm_processor_cache_gb',
                   'python', 'conda_env', 'validation_batch_size',
                   'request_timeout_seconds', 'enforce_eager', 'enable_prefix_caching'}
        if set(engine) - allowed:
            raise ValueError(f'Unexpected engine options: {sorted(set(engine)-allowed)}')
        if engine.get('enforce_eager', True) is not True:
            raise ValueError('This verified bridge requires enforce_eager=True')
        if engine.get('enable_prefix_caching', False) is not False:
            raise ValueError('This bridge requires enable_prefix_caching=False')
        fraction = float(engine.get('gpu_memory_utilization', .20))
        if not 0 < fraction <= 1:
            raise ValueError('gpu_memory_utilization must be in (0, 1]')
        self.source = source
        self.SamplingParams = SamplingParams
        self.LoRARequest = LoRARequest
        self.max_lora_rank = int(engine.get('max_lora_rank', 64))
        self.max_num_seqs = int(engine.get('max_num_seqs', 8))
        self.processor = AutoProcessor.from_pretrained(source['model_path'],
                min_pixels=source['min_pixels'], max_pixels=source['max_pixels'],
                local_files_only=True)
        # Qwen3-VL's Transformers 5.x fast processor stores pixel budgets as size;
        # legacy constructor kwargs alone may leave default resize bounds active.
        self.processor.image_processor.size = {
                'shortest_edge': int(source['min_pixels']),
                'longest_edge': int(source['max_pixels'])}
        generation = GenerationConfig.from_pretrained(source['model_path'], local_files_only=True)
        eos = generation.eos_token_id
        self.eos_ids = set(eos if isinstance(eos, list) else [eos])
        if not self.eos_ids or any(type(value) is not int for value in self.eos_ids):
            raise ValueError('Explicit integer model EOS IDs are required')
        started = time.monotonic()
        log('vllm_initializing', source=source, engine=engine, seed=payload['seed'])
        self.llm = LLM(model=source['model_path'], tokenizer=source['model_path'],
                dtype='bfloat16', tensor_parallel_size=1, seed=int(payload['seed']),
                max_model_len=int(source['max_length']), enable_lora=True,
                max_loras=1, max_cpu_loras=1, max_lora_rank=self.max_lora_rank,
                enforce_eager=True, enable_prefix_caching=False,
                gpu_memory_utilization=fraction, max_num_seqs=self.max_num_seqs,
                max_num_batched_tokens=int(engine.get('max_num_batched_tokens', 8192)),
                limit_mm_per_prompt={'image': 1}, generation_config='vllm',
                logprobs_mode='raw_logprobs',
                mm_processor_kwargs={'min_pixels': source['min_pixels'],
                                     'max_pixels': source['max_pixels'],
                                     'size': {'shortest_edge': int(source['min_pixels']),
                                              'longest_edge': int(source['max_pixels'])}},
                **({'mm_processor_cache_gb': engine['mm_processor_cache_gb']}
                   if 'mm_processor_cache_gb' in engine else {}))
        for method in ('add_lora', 'remove_lora', 'list_loras'):
            if not callable(getattr(self.llm.llm_engine, method, None)):
                raise RuntimeError(f'Installed engine lacks required API: {method}')
        result = dict(versions=probe()['versions'], seconds=time.monotonic()-started,
                      eos_ids=sorted(self.eos_ids), max_num_seqs=self.max_num_seqs)
        log('vllm_initialized', **result)
        return result

    def sync(self, payload):
        """Remove cached old LoRA and explicitly register a new immutable version."""
        if self.llm is None:
            raise RuntimeError('Initialize before adapter sync')
        adapter_id = payload['adapter_id']
        if type(adapter_id) is not int or adapter_id < 1:
            raise ValueError('adapter_id must be a positive integer')
        path, config = validate_adapter(payload['adapter_path'], payload['hashes'])
        if str(path) in self.seen_paths and self.seen_paths[str(path)] != payload['hashes']:
            raise ValueError('An exported adapter directory cannot be overwritten')
        if int(config['r']) > self.max_lora_rank:
            raise ValueError('Adapter rank exceeds engine max_lora_rank')
        from safetensors import safe_open
        with safe_open(path / 'adapter_model.safetensors', framework='np') as weights:
            keys = list(weights.keys())
        if not keys or any('.language_model.' not in key for key in keys):
            raise ValueError('Adapter weights must exclusively target the language model')
        identity = (str(path), dict(payload['hashes']))
        if adapter_id in self.seen_adapters:
            if self.seen_adapters[adapter_id] != identity:
                raise ValueError('Adapter ID cannot be reused for different weights')
            if self.adapter and self.adapter.lora_int_id == adapter_id:
                return dict(adapter_id=adapter_id, already_loaded=True,
                            hashes=dict(self.adapter_hashes))
            raise ValueError('Retired adapter IDs must not be reused in this process')
        started = time.monotonic()
        if self.adapter is not None:
            old = self.adapter.lora_int_id
            if not self.llm.llm_engine.remove_lora(old):
                raise RuntimeError(f'Could not remove previous adapter {old}')
            if old in self.llm.llm_engine.list_loras():
                raise RuntimeError('Previous adapter remains cached after removal')
            self.adapter = None
        request = self.LoRARequest(f'policy-{adapter_id}', adapter_id, str(path))
        if not self.llm.llm_engine.add_lora(request):
            raise RuntimeError('Engine did not acknowledge adapter registration')
        if set(self.llm.llm_engine.list_loras()) != {adapter_id}:
            raise RuntimeError('Engine adapter inventory differs from requested policy')
        validate_adapter(path, payload['hashes'])
        self.adapter, self.adapter_path = request, path
        self.adapter_hashes = dict(payload['hashes'])
        self.seen_adapters[adapter_id] = identity
        self.seen_paths[str(path)] = dict(payload['hashes'])
        result = dict(adapter_id=adapter_id, seconds=time.monotonic()-started,
                      hashes=self.adapter_hashes)
        log('vllm_adapter_synced', **result)
        return result

    def generate(self, payload):
        """Batch independently seeded candidates and return behavior token logprobs."""
        if self.llm is None or self.adapter is None:
            raise RuntimeError('Initialize and sync an adapter before generation')
        if payload['adapter_id'] != self.adapter.lora_int_id:
            raise ValueError('Requested generation adapter is not the synced policy')
        from PIL import Image
        requests = payload['requests']
        if not requests or len({item['key'] for item in requests}) != len(requests):
            raise ValueError('Requests must be nonempty and have unique keys')
        sampling_keys = [(item['id'], item['seed']) for item in requests if not item['greedy']]
        if len(set(sampling_keys)) != len(sampling_keys):
            raise ValueError('Candidates for a prompt must have independent explicit seeds')
        validate_adapter(self.adapter_path, self.adapter_hashes)
        prompts, params, images = [], [], []
        input_audits = {}
        started = time.monotonic()
        try:
            for request in requests:
                if not isinstance(request['greedy'], bool):
                    raise ValueError('greedy must be boolean')
                if type(request['seed']) is not int or request['seed'] < 0:
                    raise ValueError('Every request needs an explicit nonnegative seed')
                expected = request['expected_prompt_ids']
                if not expected or any(type(token) is not int for token in expected):
                    raise ValueError('Expected HF prompt token IDs are required')
                if type(request['max_tokens']) is not int or request['max_tokens'] < 1:
                    raise ValueError('max_tokens must be a positive integer')
                if len(expected) + request['max_tokens'] > self.source['max_length']:
                    raise ValueError('Prompt plus output budget exceeds model context')
                image_path = Path(request['image']).resolve(strict=True)
                if sha256(image_path) != request['image_sha256']:
                    raise ValueError(f"Image hash mismatch: {request['key']}")
                with Image.open(image_path) as opened:
                    image = opened.convert('RGB')
                images.append(image)
                inputs = self.processor(text=[request['prompt']], images=[image],
                                        return_tensors='pt')
                if inputs['input_ids'][0].tolist() != expected:
                    raise ValueError(f"Worker HF processor differs: {request['key']}")
                audit = {name: dict(shape=list(value.shape), dtype=str(value.dtype),
                                   sha256=tensor_digest(value))
                         for name, value in inputs.items()}
                for name, expected_audit in request.get('expected_tensor_audits', {}).items():
                    if audit.get(name) != expected_audit:
                        raise ValueError(f'Worker HF input tensor mismatch: {name}')
                input_audits[request['key']] = audit
                del inputs
                prompts.append({'prompt': request['prompt'],
                                'multi_modal_data': {'image': image}})
                params.append(self.SamplingParams(n=1, temperature=0.0 if request['greedy'] else 1.0,
                        top_p=1.0, top_k=-1, min_p=0.0, repetition_penalty=1.0,
                        presence_penalty=0.0, frequency_penalty=0.0,
                        seed=request['seed'], max_tokens=request['max_tokens'],
                        logprobs=0, stop=[], stop_token_ids=sorted(self.eos_ids),
                        ignore_eos=False, skip_special_tokens=False))
            outputs = self.llm.generate(prompts, params, lora_request=self.adapter,
                                        use_tqdm=False)
            if len(outputs) != len(requests):
                raise ValueError('Engine returned a different number of requests')
            result = [completion_record(request, output, self.eos_ids)
                      for request, output in zip(requests, outputs)]
            validate_adapter(self.adapter_path, self.adapter_hashes)
            seconds = time.monotonic()-started
            log('vllm_generation_complete', adapter_id=self.adapter.lora_int_id,
                requests=len(requests), tokens=sum(len(item['token_ids']) for item in result),
                seconds=seconds)
            return dict(outputs=result, seconds=seconds, adapter_id=self.adapter.lora_int_id,
                        input_audits=input_audits)
        finally:
            for image in images:
                image.close()


def main():
    """Serve trusted parent requests; any error fails closed and exits the worker."""
    if sys.argv[1:] == ['--probe']:
        print(json.dumps(probe(), ensure_ascii=False, allow_nan=False), flush=True)
        return 0
    if sys.argv[1:]:
        raise ValueError('Only --probe or no command-line arguments are supported')
    # OS-level fd redirection also catches native libraries and inherited worker
    # stdout. The duplicated fd is private to our one-line JSON protocol writer.
    sys.stdout.flush()
    protocol = os.fdopen(os.dup(sys.stdout.fileno()), 'w', buffering=1)
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    worker = Worker()
    log('vllm_worker_started', pid=os.getpid(), python=sys.executable)
    for line in sys.stdin:
        seq = None
        try:
            request = json.loads(line)
            seq = request['seq']
            action = request['action']
            payload = request.get('payload', {})
            if action == 'probe':
                result = probe()
            elif action == 'init':
                result = worker.initialize(payload)
            elif action == 'sync':
                result = worker.sync(payload)
            elif action == 'generate':
                result = worker.generate(payload)
            elif action == 'shutdown':
                result = {'shutdown': True}
            else:
                raise ValueError(f'Unknown action: {action}')
            protocol.write(json.dumps(dict(seq=seq, ok=True, result=result),
                                      ensure_ascii=False, allow_nan=False) + '\n')
            protocol.flush()
            if action == 'shutdown':
                break
        except Exception as error:
            log('vllm_worker_failed', seq=seq, error=type(error).__name__,
                message=str(error))
            traceback.print_exc(file=sys.stderr)
            protocol.write(json.dumps(dict(seq=seq, ok=False,
                    error=type(error).__name__, message=str(error)), ensure_ascii=False) + '\n')
            protocol.flush()
            return 1
    log('vllm_worker_stopped')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
