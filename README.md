# Friendli Engine vs vLLM Benchmark

This repository contains a reproducible benchmark script for comparing an
open-source inference engine such as vLLM with Friendli Engine.

The script assumes both engines are already deployed and expose an
OpenAI-compatible `/v1/chat/completions` endpoint.

## Metric

The main graph uses **goodput under a latency SLO**:

```text
goodput = successful requests completed within the latency SLO / total measured latency
```

This is better than raw throughput alone because interactive inference must be
fast and useful. A system that handles many requests but misses the latency SLO
is not efficient for chat or agentic workflows.

The script also records:

- success rate
- P50 latency
- P95 latency
- mean latency
- output tokens/sec
- total output tokens
- sample errors

## Run

```bash
python -m venv .venv
source .venv/bin/activate
pip install httpx matplotlib

python benchmark_inference.py \
  --vllm-url https://YOUR_VLLM_ENDPOINT \
  --friendli-url https://YOUR_FRIENDLI_ENDPOINT \
  --vllm-key "$VLLM_API_KEY" \
  --friendli-key "$FRIENDLI_API_KEY" \
  --model YOUR_MODEL_NAME \
  --requests-per-prompt 20 \
  --concurrency 8 \
  --latency-slo 8.0 \
  --out-json results.json \
  --out-graph goodput_comparison.png
```

## Fairness controls

- Same model name
- Same prompt set
- Same request count
- Same max output tokens
- Same temperature
- Same concurrency
- Same latency SLO
- Same OpenAI-compatible chat API shape

## Output

The script writes:

- `results.json`
- `goodput_comparison.png`

The graph is a single bar chart comparing goodput between vLLM and Friendli
Engine. The intent is to show the performance gap in one decision-friendly
figure.
