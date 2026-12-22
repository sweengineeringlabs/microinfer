#!/usr/bin/env python3
"""3-way multi-turn tool_call & team dialogue individual-agent benchmark runner.

Runs multi-turn ("hi", "how you doing?") across native_rust, llama_cpp, and ollama
via `scripts/inference_engine.py`, captures `GET /v1/bench` for native_rust, and
exercises individual-agent `@Architect hi` / `@Reviewer hi` dialogue routing.
"""

from __future__ import annotations

import argparse
import json
import queue
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent.parent
INFERENCE_ENGINE = SCRIPTS_DIR / "inference_engine.py"
sys.path.insert(0, str(SCRIPTS_DIR))
import inference_engine as ie  # noqa: E402


def run_cli_multiturn(backend: str, url: str, model: str, prompts: list[str], timeout: int) -> dict:
    cmd = [sys.executable, str(INFERENCE_ENGINE), "--suite", "tool_call", "--backend", backend, "--url", url, "--model", model]
    for p in prompts:
        cmd.extend(["-p", p])
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return {
        "rc": proc.returncode,
        "wall_s": round(time.time() - t0, 2),
        "stdout": proc.stdout,
        "stderr": proc.stderr,
    }


def run_dialogue_single(agent: dict, peer: dict, peer_side: str, side: str, raw_cmd: str, all_agents: tuple[dict, dict], max_tokens: int, timeout: int) -> dict:
    agent_a, agent_b = all_agents
    target, body = ie._parse_admin_target(raw_cmd, agent_a, agent_b)
    hist = [
        {"role": "system", "content": ie._team_system_prompt(agent, peer, peer_side)},
        {"role": "user", "content": body},
    ]
    ev_q: queue.Queue = queue.Queue()
    ie._agent_worker(agent, hist, max_tokens, timeout, ev_q, side)
    reply, dt = "", 0.0
    while not ev_q.empty():
        ev = ev_q.get()
        if ev[0] == "done":
            reply, dt = ev[2], round(ev[3], 2)
        elif ev[0] == "error":
            reply, dt = f"ERROR: {ev[2]}", round(ev[3], 2)
    handoff = ie._extract_peer_handoff(reply, peer, peer_side)
    return {"target": target, "body": body, "dt_s": dt, "reply": reply, "handoff": handoff}


def main() -> None:
    ap = argparse.ArgumentParser(description="Run 3-way multi-turn & dialogue individual-agent benchmarks.")
    ap.add_argument("--native-url", default="http://127.0.0.1:8080/v1/chat/completions")
    ap.add_argument("--native-model", default="NVIDIA-Nemotron-3.5-Lightning-30B-A3B-UD-Q4_K_M")
    ap.add_argument("--llama-url", default="http://127.0.0.1:8081/v1/chat/completions")
    ap.add_argument("--llama-model", default="qwen4-35b-a3b-q4_k_m")
    ap.add_argument("--ollama-url", default="http://127.0.0.1:11434/v1/chat/completions")
    ap.add_argument("--ollama-model", default="hf.co/unsloth/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF:Q4_K_M")
    ap.add_argument("--bench-base", default="http://127.0.0.1:8080")
    ap.add_argument("--workdir", default=str(SCRIPTS_DIR.parent))
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--skip-llama", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    prompts = ["hi", "how you doing?"]

    urllib.request.urlopen(urllib.request.Request(f"{args.bench_base}/v1/bench/reset", method="POST")).read()
    r_native = run_cli_multiturn("native_rust", args.native_url, args.native_model, prompts, args.timeout)
    bench_native = json.loads(urllib.request.urlopen(f"{args.bench_base}/v1/bench").read())

    r_llama = None if args.skip_llama else run_cli_multiturn("llama_cpp", args.llama_url, args.llama_model, prompts, args.timeout)
    r_ollama = run_cli_multiturn("ollama", args.ollama_url, args.ollama_model, prompts, args.timeout)

    agent_a = {
        "name": "Architect",
        "backend": "native_rust",
        "url": args.native_url,
        "model": args.native_model,
        "tool_policy": "read_only",
        "workdir": args.workdir,
    }
    agent_b = {
        "name": "Reviewer",
        "backend": "native_rust",
        "url": args.native_url,
        "model": args.native_model,
        "tool_policy": "read_only",
        "workdir": args.workdir,
    }
    d_arch = run_dialogue_single(agent_a, agent_b, "B", "A", "@Architect hi", (agent_a, agent_b), args.max_tokens, args.timeout)
    d_rev = run_dialogue_single(agent_b, agent_a, "A", "B", "@Reviewer hi", (agent_a, agent_b), args.max_tokens, args.timeout)

    res = {
        "native_rust": r_native,
        "native_bench": {
            "enabled": bench_native.get("enabled", False),
            "total_calls": bench_native.get("total_calls", 0),
            "total_ms": bench_native.get("total_ms", 0.0),
            "total_waste_events": bench_native.get("total_waste_events", 0),
            "wall_ms": bench_native.get("wall_ms", 0.0),
            "cpu_ms": bench_native.get("cpu_ms", 0.0),
            "logical_cores": bench_native.get("logical_cores", 0),
            "effective_cores": round(bench_native.get("effective_cores", 0.0), 2),
            "core_utilization_pct": round(bench_native.get("core_utilization_pct", 0.0), 1),
            "top8": bench_native.get("entries", [])[:8],
        },
        "llama_cpp": r_llama,
        "ollama": r_ollama,
        "dialogue": {"architect": d_arch, "reviewer": d_rev},
    }
    payload = json.dumps(res, indent=2)
    if args.out:
        Path(args.out).write_text(payload)
    print(payload)


if __name__ == "__main__":
    main()
