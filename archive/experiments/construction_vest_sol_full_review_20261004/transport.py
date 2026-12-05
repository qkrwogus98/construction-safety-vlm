"""Resumable Astra train-only generation using the installed subscription CLI.

No paid API fallback, no GPU load, no automatic model training. Accepted batches
are immutable and checked on resume. Only atomic, schema-valid batches count.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import tempfile
import threading
import time

ROOT = Path(__file__).resolve().parent
SNAPSHOT = ROOT.parent / "runs/vest_data_prepared_20260927"
MODEL = "gpt-5.6-sol"
CODEX = "/home/user/.local/share/vest-astra-runtime-0.159.3/codex"
EXPECTED = 13176
GUARD = threading.Lock()
STOP = threading.Event()


def sha(path):
    """Hash exact bytes for code, prompts, images and completed results."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump(value):
    """Serialize deterministically and reject NaN/Infinity in persisted metadata."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n"


def atomic(path, value):
    """Commit JSON atomically, so an interrupted write cannot appear complete."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(dump(value), encoding="utf-8")
    temporary.replace(path)


def log(name, **fields):
    """Keep a timestamped, thread-safe timeline without logging credentials."""
    record = {"time_utc": datetime.now(timezone.utc).isoformat(), "event": name, **fields}
    with GUARD:
        with (ROOT / "events.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        print(json.dumps(record, ensure_ascii=False), flush=True)


def rows(path):
    """Read complete JSONL sources without silently dropping blank rows."""
    lines = path.read_text(encoding="utf-8").splitlines()
    if not lines or any(not line.strip() for line in lines):
        raise ValueError(f"Blank or empty input: {path}")
    return [json.loads(line) for line in lines]


def load_manifest(batch_size):
    """Pin train-only inputs, labels, model, batch size, prompt and code on first run."""
    report = json.loads((SNAPSHOT / "REPORT.json").read_text())
    inputs_path, refs_path = (SNAPSHOT / f"train.{name}.jsonl" for name in ("policy_inputs", "reward_references"))
    for path in (inputs_path, refs_path):
        if sha(path) != report["outputs_sha256"][path.name]:
            raise ValueError(f"Source hash mismatch: {path.name}")
    inputs, refs = rows(inputs_path), rows(refs_path)
    if len(inputs) != EXPECTED or [r["id"] for r in inputs] != [r["id"] for r in refs]:
        raise ValueError("Expected all 13176 train IDs in source order")
    if len({r["id"] for r in refs}) != EXPECTED or any(r["split"] != "train" for r in refs):
        raise ValueError("Duplicate IDs or non-train input")
    manifest = []
    for image, ref in zip(inputs, refs):
        if ref["assessment"] not in ("normal", "abnormal"):
            raise ValueError("Unknown source assessment")
        hazard = ref["source_situation"] if ref["assessment"] == "abnormal" else "No Hazard Detected"
        existence = "Exist" if ref["assessment"] == "abnormal" else "Not exist"
        if (hazard, existence) != (ref["hazard_name_target"], ref["existence_target"]):
            raise ValueError("Source final target mapping changed")
        manifest.append({key: image[key] for key in ("id", "image", "image_sha256", "width", "height")} | ref)
    identity = {"count": EXPECTED, "split": "train", "model": MODEL, "reasoning_effort": "high",
                "batch_size": batch_size, "protocol_sha256": sha(ROOT / "GENERATION_PROTOCOL.md"),
                "runner_sha256": sha(Path(__file__)),
                "inputs_sha256": sha(inputs_path), "references_sha256": sha(refs_path),
                "source_labels_visible": True, "bbox_supervised": False,
                "human_review": False, "paid_api_fallback": False,
                "codex_version": subprocess.check_output([CODEX, "--version"], text=True).strip(),
                "input_transport": "server_local_original_bytes_sha256_verified",
                "authentication": "existing_server_chatgpt_file_login",
                "imports_sha256": sha(ROOT / "IMPORTS.json")}
    # Transport/CLI changes are explicit; keep all model/data/prompt choices identical.
    imported = json.loads((ROOT / "IMPORTS.json").read_text())
    for key, value in imported["parent_identity"].items():
        if key not in {"runner_sha256", "codex_version"} and identity.get(key) != value:
            raise ValueError(f"Generation contract changed during migration: {key}")
    expected_imports = set(imported["batches"])
    actual_imports = {p.parent.name for p in (ROOT / "batches").glob("*/COMMIT.json")
                      if json.loads(p.read_text())["identity"] == imported["parent_identity"]}
    if expected_imports != actual_imports:
        raise ValueError("Imported committed batches are missing or unexpected")
    path = ROOT / "IDENTITY.json"
    if path.exists():
        if json.loads(path.read_text()) != identity:
            raise ValueError("Identity changed; preserve this run and create a new run directory")
    else:
        atomic(path, identity)
        atomic(ROOT / "train_manifest.json", manifest)
    if json.loads((ROOT / "train_manifest.json").read_text()) != manifest:
        raise ValueError("Saved manifest changed")
    return manifest, identity


def schema():
    """Require every returned row and prevent model-generated final labels/coordinates."""
    props = {"id": {"type": "string"}, "image_inspected": {"type": "boolean"},
             "source_labels_read": {"type": "boolean"}, "think": {"type": "string"},
             "reflect": {"type": "string"}, "alignment": {"type": "string", "enum": ["supported", "limited_visibility", "apparent_conflict"]},
             "annotation_note": {"type": "string"}}
    return {"type": "object", "additionalProperties": False, "required": ["records"],
            "properties": {"records": {"type": "array", "items": {"type": "object",
                "additionalProperties": False, "required": list(props), "properties": props}}}}


def validate(result, sources):
    """Check complete image/label association and the no-coordinate text contract."""
    if set(result) != {"records"} or not isinstance(result["records"], list):
        raise ValueError("Invalid output object")
    produced = result["records"]
    if [r.get("id") for r in produced] != [r["id"] for r in sources]:
        raise ValueError("Missing, duplicate, shuffled or unexpected generated IDs")
    for row in produced:
        if set(row) != set(schema()["properties"]["records"]["items"]["properties"]):
            raise ValueError("Unexpected output fields")
        if row["image_inspected"] is not True or row["source_labels_read"] is not True:
            raise ValueError("Image or source label was not inspected")
        if row["alignment"] not in ("supported", "limited_visibility", "apparent_conflict"):
            raise ValueError("Invalid alignment")
        if not isinstance(row["annotation_note"], str) or (row["alignment"] != "supported" and not row["annotation_note"].strip()):
            raise ValueError("Missing uncertainty/conflict note")
        for name in ("think", "reflect"):
            text = row[name]
            if not isinstance(text, str) or not text.strip():
                raise ValueError("Empty explanation")
            if re.search(r"<\s*/?\s*(think|reflect|answer|focus|grounding)\b|bbox|Hazard Name:|Existence:", text, re.I):
                raise ValueError("Explanation contains forbidden fields or coordinates")
            if re.search(r"\[\s*-?\d+(?:\.\d+)?(?:\s*,\s*-?\d+(?:\.\d+)?){3}\s*\]", text):
                raise ValueError("Coordinate tuple in explanation")
        if len((row["think"] + " " + row["reflect"]).split()) > 100:
            raise ValueError("Explanation exceeds 100 words")
    return produced


def stage_images(sources, directory):
    """Read server-local original pixels; no SSH, VPN, resize or coordinate input."""
    paths = []
    for index, source in enumerate(sources):
        data = Path(source["image"]).read_bytes()
        if hashlib.sha256(data).hexdigest() != source["image_sha256"]:
            raise ValueError(f"Image bytes changed: {source['id']}")
        path = directory / f"image_{index:03}.jpg"
        path.write_bytes(data)
        paths.append(path)
    return paths


def batch_path(number):
    """Name batches by fixed train order, independent of worker completion order."""
    return ROOT / "batches" / f"batch_{number:05}"


def committed(number, sources, identity):
    """Accept only checksummed, successfully committed batches on resume."""
    directory = batch_path(number)
    path = directory / "COMMIT.json"
    if not path.exists():
        return None
    commit = json.loads(path.read_text())
    if commit["identity"] != identity:
        imported = json.loads((ROOT / "IMPORTS.json").read_text())
        expected = imported["batches"].get(directory.name)
        if (sha(ROOT / "IMPORTS.json") != identity["imports_sha256"]
                or commit["identity"] != imported["parent_identity"]
                or expected is None or sha(path) != expected["commit_sha256"]):
            raise ValueError("Batch identity mismatch or unverified parent import")
    for name, digest in commit["sha256"].items():
        if sha(directory / name) != digest:
            raise ValueError(f"Committed file changed: {number}/{name}")
    result = json.loads((directory / commit["result_file"]).read_text())
    return validate(result, sources)


def process(number, sources, identity):
    """Generate one batch with bounded retries; commit only validated model outputs."""
    if STOP.is_set() or (ROOT / "STOP").exists():
        return
    if committed(number, sources, identity) is not None:
        return
    directory = batch_path(number)
    directory.mkdir(parents=True, exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(prefix="vest-astra-train-") as temp:
            cache = Path(temp)
            paths = stage_images(sources, cache)
            input_rows = [{"image_number": i + 1, "id": r["id"], "source_assessment": r["assessment"],
                           "source_situation": r["source_situation"],
                           "fixed_hazard_name": r["hazard_name_target"], "fixed_existence": r["existence_target"],
                           "existing_think": r["existing_think"], "existing_reflect": r["existing_reflect"],
                           "required_edits": r["required_edits"]} for i, r in enumerate(sources)]
            prompt = (ROOT / "REVIEW_PROTOCOL.md").read_text() + "\n\nINPUT ROWS (same order as images):\n" + dump(input_rows)
            (directory / "prompt.txt").write_text(prompt)
            atomic(directory / "source_rows.json", sources)
            atomic(directory / "schema.json", schema())
            # Preserve the normal subscription login; do not silently switch to a billed API key.
            environment = dict(os.environ)
            environment["CODEX_HOME"] = "/home/user/.local/share/vest-sol-review-auth-20261004"
            for key in ("OPENAI_API_KEY", "CODEX_API_KEY"):
                environment.pop(key, None)
            previous = len(list(directory.glob("attempt_*.stderr.log")))
            feedback = ""
            for attempt in range(previous + 1, previous + 3):
                stem = f"attempt_{attempt:02}"
                result_path = directory / f"{stem}.result.json"
                attempt_prompt = prompt + feedback
                (directory / f"{stem}.prompt.txt").write_text(attempt_prompt)
                command = [CODEX, "exec", "--ignore-user-config", "--ephemeral", "--skip-git-repo-check",
                           "-C", str(cache), "-s", "read-only", "-m", MODEL,
                           "-c", 'model_reasoning_effort="high"',
                           "-c", 'cli_auth_credentials_store="file"',
                           "-c", 'forced_login_method="chatgpt"', "--json",
                           "--output-schema", str(directory / "schema.json"), "-o", str(result_path)]
                for path in paths:
                    command += ["-i", str(path)]
                command += ["-"]
                atomic(directory / f"{stem}.invocation.json", {"command": command,
                       "model": MODEL, "source_labels_visible": True, "existing_explanation_visible": True,
                       "account_fingerprint": identity["account_fingerprint"], "image_source_sha256": [r["image_sha256"] for r in sources],
                       "image_preprocessing_by_runner": "none; original source bytes attached; CLI handles model encoding"})
                log("batch_started", batch=number, attempt=attempt, ids=[r["id"] for r in sources])
                started = time.monotonic()
                try:
                    with (directory / f"{stem}.events.jsonl").open("wb") as stdout, (directory / f"{stem}.stderr.log").open("wb") as stderr:
                        run = subprocess.run(command, input=attempt_prompt.encode(), stdout=stdout, stderr=stderr,
                                             env=environment, timeout=900)
                    if run.returncode != 0:
                        raise RuntimeError(f"Codex exit={run.returncode}; see batch stderr/events")
                    result = json.loads(result_path.read_text())
                    validate(result, sources)
                    events = rows(directory / f"{stem}.events.jsonl")
                    if not any(e.get("type") == "turn.completed" for e in events):
                        raise ValueError("Missing CLI completion event")
                    forbidden = {"command_execution", "file_change", "mcp_tool_call", "web_search", "collab_tool_call"}
                    if any(e.get("item", {}).get("type") in forbidden for e in events):
                        raise ValueError("Generation unexpectedly used tools")
                    names = ["prompt.txt", "source_rows.json", "schema.json", f"{stem}.prompt.txt"] + [f"{stem}.{suffix}" for suffix in ("result.json", "events.jsonl", "stderr.log", "invocation.json")]
                    commit = {"identity": identity, "result_file": result_path.name,
                              "sha256": {name: sha(directory / name) for name in names},
                              "elapsed_seconds": time.monotonic() - started,
                              "completed_at_utc": datetime.now(timezone.utc).isoformat(),
                              "usage": next(e.get("usage") for e in reversed(events) if e.get("type") == "turn.completed")}
                    atomic(directory / "COMMIT.json", commit)
                    log("batch_committed", batch=number, count=len(sources), elapsed_seconds=commit["elapsed_seconds"])
                    return
                except Exception as exc:
                    log("batch_attempt_failed", batch=number, attempt=attempt, error=type(exc).__name__, reason=str(exc))
                    if isinstance(exc, ValueError):
                        feedback = "\n\nYour previous output failed validation: " + str(exc) + "\nReturn all input records again, correcting the stated contract issue while preserving image facts and frozen final labels.\n"
                    errors = (directory / f"{stem}.stderr.log").read_text(errors="replace") + (directory / f"{stem}.events.jsonl").read_text(errors="replace")
                    if re.search(r"usage.limit|rate.limit|quota|not.supported|unauthorized|insufficient|billing", errors, re.I) or attempt == previous + 2:
                        raise
                    if STOP.wait(5):
                        return
    except Exception:
        STOP.set()
        raise


def publish(manifest, groups, identity, status, error=None):
    """Export only completed candidates in source order; label partial exports explicitly."""
    complete, audit, durations = [], [], []
    for number, sources in enumerate(groups):
        generated = committed(number, sources, identity)
        if generated is None:
            continue
        commit = json.loads((batch_path(number) / "COMMIT.json").read_text())
        durations.append(commit["elapsed_seconds"])
        for source, row in zip(sources, generated):
            answer = (f"<think>{row['think']}</think>\n<reflect>{row['reflect']}</reflect>\n"
                      f"<answer>Hazard Name: {source['hazard_name_target']}; Existence: {source['existence_target']}.</answer>")
            complete.append({"id": source["id"], "answer": answer, "provenance": {
                "teacher_model": MODEL, "teacher_prompt_sha256": identity["protocol_sha256"],
                "review_authority": "model_generated_not_human_reviewed", "source_bbox_used": False,
                "coordinates_supervised": False}})
            audit.append({"id": source["id"], "alignment": row["alignment"], "annotation_note": row["annotation_note"],
                          "batch": number, "split": "train", "source_final_labels_preserved": True,
                          "approved_for_training": False})
    full = len(complete) == len(manifest) == EXPECTED
    if full and [r["id"] for r in complete] != [r["id"] for r in manifest]:
        raise ValueError("Completed corpus order mismatch")
    out = ROOT / "exports"
    out.mkdir(exist_ok=True)
    prefix = "train" if full else "train.partial"
    atomic(out / f"{prefix}.teacher_candidates.json", complete)
    atomic(out / f"{prefix}.audit.json", audit)
    path = out / f"{prefix}.teacher.jsonl"
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in complete))
    temporary.replace(path)
    summary = {"status": "complete" if full else status, "completed": len(complete), "expected": EXPECTED,
               "remaining": EXPECTED - len(complete), "completed_batches": len(durations),
               "alignment_counts": dict(Counter(r["alignment"] for r in audit)),
               "mean_batch_seconds": sum(durations) / len(durations) if durations else None,
               "model": MODEL, "pid": os.getpid(), "updated_at_utc": datetime.now(timezone.utc).isoformat(),
               "training_started": False, "production_config_changed": False,
               "validation_test_generation": False, "final_labels_from_source": True,
               "export_path": str(path), "error": error, "export_sha256": sha(path),
               "execution_host": "server", "input_transport": identity["input_transport"],
               "imported_parent_records": json.loads((ROOT / "IMPORTS.json").read_text())["imported_records"]}
    atomic(ROOT / "STATUS.json", summary)
    return summary


def main():
    """Lock one queue, resume completed batches and stop cleanly at batch boundaries."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--max-new-batches", type=int)
    parser.add_argument("--status-only", action="store_true")
    args = parser.parse_args()
    if args.batch_size < 1 or args.batch_size > 8 or not 1 <= args.workers <= 2:
        raise ValueError("Use 1–8 images per batch, 1–2 workers")
    if args.max_new_batches is not None and args.max_new_batches < 1:
        raise ValueError("max-new-batches must be positive")
    lock = (ROOT / "queue.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    signal.signal(signal.SIGTERM, lambda *_: STOP.set())
    signal.signal(signal.SIGINT, lambda *_: STOP.set())
    manifest, identity = load_manifest(args.batch_size)
    groups = [manifest[i:i + args.batch_size] for i in range(0, len(manifest), args.batch_size)]
    if args.status_only:
        print(dump(publish(manifest, groups, identity, "stopped")))
        return
    log("queue_started", workers=args.workers, batch_size=args.batch_size, expected=EXPECTED, pid=os.getpid())
    pending = [(n, batch) for n, batch in enumerate(groups) if committed(n, batch, identity) is None]
    if args.max_new_batches is not None:
        pending = pending[:args.max_new_batches]
    failure = None
    try:
        publish(manifest, groups, identity, "running")
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            # Submit only one bounded wave at a time so a quota/error does not enqueue thousands of jobs.
            for offset in range(0, len(pending), args.workers):
                if STOP.is_set() or (ROOT / "STOP").exists():
                    break
                jobs = [pool.submit(process, n, batch, identity) for n, batch in pending[offset:offset + args.workers]]
                for job in as_completed(jobs):
                    job.result()
                    publish(manifest, groups, identity, "running")
    except Exception as exc:
        STOP.set()
        failure = f"{type(exc).__name__}: {exc}"
        log("queue_failed", reason=failure)
    report = publish(manifest, groups, identity, "failed" if failure else "stopped", failure)
    log("queue_finished", completed=report["completed"], status=report["status"])
    if failure:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
