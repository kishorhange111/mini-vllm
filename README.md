# mini-vllm

[![CI](https://github.com/kishorhange111/mini-vllm/actions/workflows/ci.yml/badge.svg)](https://github.com/kishorhange111/mini-vllm/actions/workflows/ci.yml)

A small LLM serving engine written from scratch, built around the ideas that make vLLM
fast: **paged KV memory**, **continuous batching** with chunked prefill and preemption,
and **automatic prefix caching**. It serves GPT-2 from a hand-written forward pass. Its
output is checked to be **token-for-token identical to plain sequential decoding**,
including under memory pressure that forces preemption.

## How it works

- **Memory** ([`blocks.py`](src/minivllm/blocks.py)). The KV cache is a pool of fixed-size,
  reference-counted blocks. A sequence grows one block at a time instead of reserving its
  maximum length. Full blocks are keyed by a hash of their tokens and everything before them,
  so a later prompt with the same prefix reuses them.
- **Scheduling** ([`scheduler.py`](src/minivllm/scheduler.py)). Each step gives every running
  sequence the tokens it still has to compute, within a token budget, so prompt chunks and
  decode tokens share a batch. If memory runs out, the newest sequence is preempted and
  recomputed later. `policy="static"` is the baseline: a full batch is admitted only when the
  previous one has finished.
- **Model** ([`model.py`](src/minivllm/model.py)). The new tokens of all sequences are
  flattened into one matrix, so each projection and MLP is a single matmul. Attention gathers
  each sequence's context through its block table.
- **Serving loop** ([`engine.py`](src/minivllm/engine.py)). Runs the steps, for a list of
  requests (`generate`) or for live traffic (`serve`).

```python
from minivllm import Engine, PagedGPT2

engine = Engine(PagedGPT2.from_pretrained("gpt2"), num_blocks=4096, max_seqs=32)
outputs = engine.generate([(prompt_token_ids, 64)])
```

## Results (Tesla T4, Colab)

![Slot timeline of static and continuous batching](results/suite-T4/slots.gif)

GPT-2 (124M), fp16. Each workload has 256 requests with prompts of 16–512 tokens and
outputs of 16–256. Throughput rows are means over 5 random workloads with all requests
waiting at the start, ± 95% confidence intervals.

| config | tok/s | mean batch | mean latency (s) | preemptions |
|---|---|---|---|---|
| static, 32 slots | 1305 ± 15 | 17.7 | 13.7 | 0 |
| continuous, 32 slots | 1574 ± 34 | 28.7 | 11.6 | 0 |
| continuous, 128 slots | **2035 ± 24** | 81.0 | 10.7 | 0 |
| continuous, 128 slots, 4× smaller KV pool | 1744 ± 16 | 39.9 | 10.9 | 86 |
| shared 256-token prompt, prefix cache off | 1599 ± 24 | 74.8 | 13.4 | 21 |
| shared 256-token prompt, prefix cache on | 1798 ± 39 | 78.9 | 11.7 | 0 |

- **Continuous batching gives 1.21× ± 0.02 the throughput of static batching at 32 slots.**
  It needs 38% fewer steps, because slot occupancy rises from 55% to 90%, but each fuller
  step takes 35% longer.
- **The larger gain is time to first token.** With Poisson arrivals at 75% of static
  capacity (7.2 requests/s), p99 falls from 3.34 s to 0.04 s, since a new request no longer
  waits for a batch to drain. The cost is p99 inter-token latency: 18 ms becomes 22 ms.
- **Prefix caching computes 46% fewer tokens and raises throughput 12%.**
- **A 4× smaller KV pool** causes 86 preemptions on average and costs 14% of throughput.
- **Against vLLM 0.35.0**, with the same requests and limits, mini-vllm reaches 73 ± 2% of
  the throughput at 32 slots and 85 ± 4% at 128.
- **The token budget** (256 to 4,096) made little difference at the load tested.

All tables are in [`summary.md`](results/suite-T4/summary.md), and the raw rows, with every
request's timings, in [`runs.jsonl.gz`](results/suite-T4/runs.jsonl.gz).

### Correction

An earlier version of this README said continuous batching was 4.1× faster. The static
baseline behind that number was too weak: the token budget meant for chunked prefill also
capped admission, so batches started with about 7 requests instead of 32 and averaged 4.1
running. `policy="static-capped"` reproduces it (364 tok/s). Those results are kept in
[`results/first-run`](results/first-run).

### Limits of these numbers

- One small model on one GPU, with synthetic prompts and fixed output lengths.
- Live-traffic percentiles pool 3 workloads (768 requests per point).
- In the first workload at 50% load, steps ran about 4× slower than usual for both policies,
  probably a temporary slowdown of the Colab machine. It inflates that row's p99 values.

## Run it

```
pip install -e ".[dev]"
pytest
```

The tests need no GPU. They use a tiny random GPT-2 in float64 and check that the engine
produces the same tokens as sequential decoding with ample memory, with a pool small enough to
force preemption, with static batching, and without the prefix cache. They also rebuild the
published tables from the raw data.

The benchmarks need a GPU. Run them in Colab with
[`benchmark_suite_colab.ipynb`](notebooks/benchmark_suite_colab.ipynb), or with:

```
python -m minivllm.benchmarks fair live budget report --out results/my-run
```

Interrupted runs resume where they stopped. Live traffic is set relative to the static
throughput measured on the same GPU, and the headline load was chosen before the run.
