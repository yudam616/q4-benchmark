from __future__ import annotations

import argparse
import asyncio
import json
import statistics
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx
import matplotlib.pyplot as plt


DEFAULT_PROMPTS = [
    "Summarize the following technical incident in three bullet points.",
    "Write a Python function that validates an email address without external packages.",
    "Explain the difference between prefill latency and decode latency in LLM serving.",
    "Given a failing API request, list the first five debugging checks.",
    "Convert this natural-language request into a JSON tool call with arguments.",
]


@dataclass
class RequestResult:
    engine: str
    ok: bool
    latency_s: float
    input_tokens: int
    output_tokens: int
    error: str | None = None


def percentile(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    k = (len(ordered) - 1) * p
    lower = int(k)
    upper = min(lower + 1, len(ordered) - 1)
    frac = k - lower
    return ordered[lower] * (1 - frac) + ordered[upper] * frac


def load_prompts(path: str | None) -> list[str]:
    if not path:
        return DEFAULT_PROMPTS
    p = Path(path)
    if p.suffix == ".jsonl":
        prompts = []
        for line in p.read_text().splitlines():
            if line.strip():
                obj = json.loads(line)
                prompts.append(obj["prompt"])
        return prompts
    return [x.strip() for x in p.read_text().splitlines() if x.strip()]


async def call_endpoint(
    client: httpx.AsyncClient,
    *,
    engine: str,
    base_url: str,
    api_key: str,
    model: str,
    prompt: str,
    max_tokens: int,
) -> RequestResult:
    payload: dict[str, Any] = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    url = base_url.rstrip("/") + "/v1/chat/completions"
    start = time.perf_counter()
    try:
        resp = await client.post(url, headers=headers, json=payload)
        latency = time.perf_counter() - start
        resp.raise_for_status()
        data = resp.json()
        usage = data.get("usage", {})
        return RequestResult(
            engine=engine,
            ok=True,
            latency_s=latency,
            input_tokens=int(usage.get("prompt_tokens", 0) or 0),
            output_tokens=int(usage.get("completion_tokens", 0) or 0),
        )
    except Exception as exc:  # Keep benchmark running and count failures.
        return RequestResult(
            engine=engine,
            ok=False,
            latency_s=time.perf_counter() - start,
            input_tokens=0,
            output_tokens=0,
            error=str(exc),
        )


async def run_engine(
    *,
    engine: str,
    base_url: str,
    api_key: str,
    model: str,
    prompts: list[str],
    requests_per_prompt: int,
    concurrency: int,
    max_tokens: int,
) -> list[RequestResult]:
    sem = asyncio.Semaphore(concurrency)
    tasks = []
    async with httpx.AsyncClient(timeout=120.0) as client:
        async def one(prompt: str) -> RequestResult:
            async with sem:
                return await call_endpoint(
                    client,
                    engine=engine,
                    base_url=base_url,
                    api_key=api_key,
                    model=model,
                    prompt=prompt,
                    max_tokens=max_tokens,
                )

        for prompt in prompts:
            for _ in range(requests_per_prompt):
                tasks.append(asyncio.create_task(one(prompt)))
        return await asyncio.gather(*tasks)


def summarize(results: list[RequestResult], slo_s: float) -> dict[str, Any]:
    ok = [r for r in results if r.ok]
    latencies = [r.latency_s for r in ok]
    output_tokens = sum(r.output_tokens for r in ok)
    total_time = sum(latencies) if latencies else 0.0
    good = [r for r in ok if r.latency_s <= slo_s]
    return {
        "requests": len(results),
        "success_rate": len(ok) / len(results) if results else 0.0,
        "p50_latency_s": percentile(latencies, 0.50),
        "p95_latency_s": percentile(latencies, 0.95),
        "mean_latency_s": statistics.mean(latencies) if latencies else 0.0,
        "output_tokens": output_tokens,
        "output_tokens_per_s": output_tokens / total_time if total_time else 0.0,
        "goodput_rps": len(good) / total_time if total_time else 0.0,
        "slo_s": slo_s,
        "errors": [r.error for r in results if r.error][:5],
    }


def write_graph(summary: dict[str, dict[str, Any]], out_path: str) -> None:
    engines = list(summary)
    values = [summary[e]["goodput_rps"] for e in engines]
    colors = ["#8A96A0", "#00A98F"]
    fig, ax = plt.subplots(figsize=(7.0, 4.2))
    bars = ax.bar(engines, values, color=colors[: len(engines)])
    ax.set_ylabel("Goodput (requests/sec within latency SLO)")
    ax.set_title("Inference efficiency under the same workload")
    ax.grid(axis="y", alpha=0.25)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(), f"{value:.2f}", ha="center", va="bottom")
    fig.tight_layout()
    fig.savefig(out_path, dpi=180)


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--vllm-url", required=True)
    parser.add_argument("--friendli-url", required=True)
    parser.add_argument("--vllm-key", required=True)
    parser.add_argument("--friendli-key", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompts")
    parser.add_argument("--requests-per-prompt", type=int, default=10)
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--latency-slo", type=float, default=8.0)
    parser.add_argument("--out-json", default="results.json")
    parser.add_argument("--out-graph", default="goodput_comparison.png")
    args = parser.parse_args()

    prompts = load_prompts(args.prompts)
    vllm = await run_engine(
        engine="vLLM",
        base_url=args.vllm_url,
        api_key=args.vllm_key,
        model=args.model,
        prompts=prompts,
        requests_per_prompt=args.requests_per_prompt,
        concurrency=args.concurrency,
        max_tokens=args.max_tokens,
    )
    friendli = await run_engine(
        engine="Friendli Engine",
        base_url=args.friendli_url,
        api_key=args.friendli_key,
        model=args.model,
        prompts=prompts,
        requests_per_prompt=args.requests_per_prompt,
        concurrency=args.concurrency,
        max_tokens=args.max_tokens,
    )
    summary = {
        "vLLM": summarize(vllm, args.latency_slo),
        "Friendli Engine": summarize(friendli, args.latency_slo),
    }
    Path(args.out_json).write_text(json.dumps(summary, indent=2))
    write_graph(summary, args.out_graph)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
