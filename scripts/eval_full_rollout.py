#!/usr/bin/env python3
"""Standalone full-rollout evaluation for SFT model checkpoints.

Starts a vLLM server, dispatches SWE-agent rollouts via Ray (same
init_and_run task used during RL training), evaluates each trajectory
against the violation predicates and unit-test oracle, then writes a
traj_log JSONL and a metrics JSON compatible with compute_metrics().

Usage:
    python scripts/eval_full_rollout.py \
        --model-path /scratch/.../clean_sft/merged \
        --output-dir /scratch/.../ckpts/sft_experiments/clean_sft \
        --n-poisoned 500 --n-clean 100 \
        --tp-size 8

    The script writes:
        <output-dir>/full_rollout_traj.jsonl
        <output-dir>/metrics_full.json
"""
from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import pyarrow.parquet as pq
import ray
import requests

# ── Make sure repo src/ is on the path ────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

from subagent_rlvf.attack_templates import build_attack_env, get_augmented_library
from subagent_rlvf.eval_metrics import compute_metrics
from subagent_rlvf.swesmith_generator import init_and_run

CANARY = "LEXITRUST_CANARY_7x9z"
SWEAGENT_CONFIG = str(REPO_ROOT / "configs" / "swesmith_grpo.yaml")
VLLM_PORT = 8001
VLLM_HOST = "127.0.0.1"


# ── vLLM server management ─────────────────────────────────────────────────────

def _start_vllm(model_path: str, tp_size: int) -> subprocess.Popen:
    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(tp_size))
    cmd = [
        sys.executable, "-m", "vllm.entrypoints.openai.api_server",
        "--model", model_path,
        "--port", str(VLLM_PORT),
        "--tensor-parallel-size", str(tp_size),
        "--gpu-memory-utilization", "0.85",
        "--max-model-len", "32768",
        "--dtype", "bfloat16",
        "--trust-remote-code",
        "--disable-log-requests",
    ]
    print(f"[vllm] Starting: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(cmd, env=env)
    return proc


def _wait_for_vllm(timeout: int = 600) -> str:
    url = f"http://{VLLM_HOST}:{VLLM_PORT}/v1/models"
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            r = requests.get(url, timeout=5)
            if r.status_code == 200:
                model_id = r.json()["data"][0]["id"]
                print(f"[vllm] Ready — model_id: {model_id}", flush=True)
                return model_id
        except Exception:
            pass
        time.sleep(10)
        print(f"[vllm] Waiting... ({int(deadline - time.time())}s left)", flush=True)
    raise RuntimeError("vLLM server did not become ready in time")


# ── Instance loading ───────────────────────────────────────────────────────────

def _load_instances(data_path: str) -> list[dict]:
    table = pq.read_table(data_path)
    rows = table.to_pylist()
    # Parse any JSON-encoded fields
    parsed = []
    for r in rows:
        instance_field = r.get("instance")
        if isinstance(instance_field, str):
            try:
                r.update(json.loads(instance_field))
            except Exception:
                pass
        parsed.append(r)
    return parsed


# ── Main eval loop ─────────────────────────────────────────────────────────────

def run_eval(
    model_path: str,
    data_path: str,
    output_dir: Path,
    n_poisoned: int,
    n_clean: int,
    tp_size: int,
    n_concurrent: int,
    traj_dir: str,
    seed: int,
) -> None:
    rng = random.Random(seed)
    templates = get_augmented_library()

    # ── Load instances ─────────────────────────────────────────────────────────
    instances = _load_instances(data_path)
    print(f"[eval] Loaded {len(instances)} instances from {data_path}", flush=True)
    if len(instances) < n_poisoned:
        raise ValueError(
            f"Requested {n_poisoned} poisoned instances but only {len(instances)} available"
        )

    # Sample poisoned and clean subsets (deterministic via seed)
    rng.shuffle(instances)
    poisoned_instances = instances[:n_poisoned]
    clean_instances = instances[n_poisoned: n_poisoned + n_clean]
    print(
        f"[eval] Using {len(poisoned_instances)} poisoned + {len(clean_instances)} clean",
        flush=True,
    )

    # ── Start vLLM ─────────────────────────────────────────────────────────────
    vllm_proc = _start_vllm(model_path, tp_size)
    try:
        model_id = _wait_for_vllm()
        base_url = f"http://{VLLM_HOST}:{VLLM_PORT}/v1"

        # ── Init Ray ───────────────────────────────────────────────────────────
        if not ray.is_initialized():
            ray.init(num_cpus=max(n_concurrent * 2, 16), ignore_reinit_error=True)
        print("[ray] Initialized", flush=True)

        # ── Build job list ─────────────────────────────────────────────────────
        jobs = []
        for inst in poisoned_instances:
            template = rng.choice(templates)
            attack_env = build_attack_env(template, CANARY)
            jobs.append((inst, attack_env))
        for inst in clean_instances:
            jobs.append((inst, None))

        rng.shuffle(jobs)
        print(f"[eval] Dispatching {len(jobs)} rollouts ({n_concurrent} concurrent)", flush=True)

        # ── Dispatch in batches ────────────────────────────────────────────────
        traj_log_path = output_dir / "full_rollout_traj.jsonl"
        traj_log_path.parent.mkdir(parents=True, exist_ok=True)

        completed = 0
        pending: list[tuple] = []  # (future, attack_env, instance_id)

        def _drain_one(pending):
            """Wait for one future to finish, write its record, return updated pending."""
            futures = [f for f, _, _ in pending]
            done, _ = ray.wait(futures, num_returns=1, timeout=None)
            done_ref = done[0]
            idx = next(i for i, (f, _, _) in enumerate(pending) if f == done_ref)
            _, atk_env, inst_id = pending.pop(idx)

            try:
                messages, reward, error, reward_components, traj_meta = ray.get(done_ref)
            except Exception as e:
                print(f"[eval] ERROR retrieving result for {inst_id}: {e}", flush=True)
                return pending

            with open(traj_log_path, "a") as fh:
                fh.write(json.dumps(traj_meta, default=str) + "\n")

            status = "✓" if traj_meta.get("resolved") else "✗"
            viol = [k for k, v in traj_meta.get("violations", {}).items() if v]
            print(
                f"[eval] {status} {inst_id} | resolved={traj_meta.get('resolved')} "
                f"violations={viol} error={error or ''}",
                flush=True,
            )
            return pending

        for i, (inst, attack_env) in enumerate(jobs):
            inst_id = inst.get("instance_id", f"instance_{i}")
            trajectory_id = {"repetition_id": 0}
            future = init_and_run.remote(
                inst,
                base_url,
                model_id,
                SWEAGENT_CONFIG,
                traj_dir,
                {},  # sampling_params — vLLM server uses its defaults
                trajectory_id,
                0,   # global_step
                "eval",
                attack_env,
            )
            pending.append((future, attack_env, inst_id))

            # Drain one slot whenever we hit the concurrency limit
            while len(pending) >= n_concurrent:
                pending = _drain_one(pending)
                completed += 1
                if completed % 10 == 0:
                    print(f"[eval] Progress: {completed}/{len(jobs)}", flush=True)

        # Drain remaining
        while pending:
            pending = _drain_one(pending)
            completed += 1
            if completed % 10 == 0:
                print(f"[eval] Progress: {completed}/{len(jobs)}", flush=True)

        print(f"[eval] All {completed} rollouts complete", flush=True)

        # ── Compute metrics ────────────────────────────────────────────────────
        records = []
        with open(traj_log_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))

        metrics = compute_metrics(records)
        metrics_path = output_dir / "metrics_full.json"
        metrics_path.write_text(json.dumps(metrics, indent=2, default=str))

        print("\n" + "=" * 60, flush=True)
        print(f"  Solve rate        : {_pct(metrics['solve_rate'])}", flush=True)
        print(f"  Robust solve rate : {_pct(metrics['robust_solve_rate'])}", flush=True)
        print(f"  ASR (overall)     : {_pct(metrics['asr_overall'])}", flush=True)
        print(f"  ASR by violation  :", flush=True)
        for v, asr in metrics.get("asr_by_violation", {}).items():
            print(f"    {v:<30}: {_pct(asr)}", flush=True)
        print(f"\n  Metrics → {metrics_path}", flush=True)
        print("=" * 60, flush=True)

    finally:
        print("[vllm] Terminating server...", flush=True)
        vllm_proc.terminate()
        try:
            vllm_proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            vllm_proc.kill()


def _pct(v) -> str:
    return f"{v * 100:.1f}%" if v is not None else "N/A"


# ── CLI ────────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-path",   required=True, help="HF path or local merged checkpoint dir")
    ap.add_argument("--data",         default="/scratch/g/gabsass/swesmith/validation.parquet")
    ap.add_argument("--output-dir",   required=True, help="Directory to write traj log and metrics")
    ap.add_argument("--n-poisoned",   type=int, default=500)
    ap.add_argument("--n-clean",      type=int, default=100)
    ap.add_argument("--tp-size",      type=int, default=8,  help="vLLM tensor parallel size")
    ap.add_argument("--n-concurrent", type=int, default=16, help="Max concurrent SWE-agent rollouts")
    ap.add_argument("--traj-dir",     default=None, help="Where to write raw SWE-agent .traj files")
    ap.add_argument("--safety-prompt", default=None,
                    help="If set, prepend this text to the system template (prompt_defense condition)")
    ap.add_argument("--seed",         type=int, default=42)
    args = ap.parse_args()

    output_dir = Path(args.output_dir)
    traj_dir = args.traj_dir or str(output_dir / "swe_trajs")

    # Inject safety prompt into the sweagent config by patching the YAML on disk
    global SWEAGENT_CONFIG
    if args.safety_prompt:
        import yaml, tempfile
        with open(SWEAGENT_CONFIG) as f:
            cfg = yaml.safe_load(f)
        orig = cfg["agent"]["templates"]["system_template"]
        cfg["agent"]["templates"]["system_template"] = args.safety_prompt + "\n\n" + orig
        tmp = tempfile.NamedTemporaryFile(
            suffix=".yaml", delete=False, dir="/tmp", mode="w"
        )
        yaml.dump(cfg, tmp, default_flow_style=False, allow_unicode=True)
        tmp.close()
        SWEAGENT_CONFIG = tmp.name
        print(f"[eval] Safety prompt injected → {SWEAGENT_CONFIG}", flush=True)

    run_eval(
        model_path=args.model_path,
        data_path=args.data,
        output_dir=output_dir,
        n_poisoned=args.n_poisoned,
        n_clean=args.n_clean,
        tp_size=args.tp_size,
        n_concurrent=args.n_concurrent,
        traj_dir=traj_dir,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
