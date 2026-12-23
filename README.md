# mini-vllm

[![CI](https://github.com/kishorhange111/mini-vllm/actions/workflows/ci.yml/badge.svg)](https://github.com/kishorhange111/mini-vllm/actions/workflows/ci.yml)

A small LLM serving engine written from scratch, built around the ideas that make vLLM
fast: **paged KV memory**, **continuous batching** with chunked prefill and preemption,
and **automatic prefix caching**. It serves GPT-2 from a hand-written forward pass. Its
output is checked to be **token-for-token identical to plain sequential decoding**,
including under memory pressure that forces preemption.

## Pieces

| file | what it does |
|---|---|
| [`blocks.py`](src/minivllm/blocks.py) | KV memory as a pool of fixed-size blocks with reference counts. Each sequence has a block table, so memory grows one block at a time instead of reserving `max_len`. Full blocks are keyed by a hash of their tokens chained with the parent block's hash; a later prompt with the same prefix **reuses** them. Freed cached blocks are evicted LRU-first, and only after every uncached free block is gone |
| [`model.py`](src/minivllm/model.py) | GPT-2 on a **ragged batch**. All new tokens of all sequences (prefill chunks and single decode tokens) are flattened into one matrix, so the projections and MLP are one large matmul per layer. K/V are written straight into pool slots. Attention gathers each sequence's context through its block table, with decode and prefill sequences attended as separate groups so short queries aren't padded to long ones |
| [`engine.py`](src/minivllm/engine.py) | The scheduler. Each step gives every sequence `len(tokens) − n_cached` tokens, capped by a token budget, which treats prefill and decode alike as in vLLM V1 / Sarathi. Running sequences go first. If one needs a block and none is free, the *newest* running sequence is **preempted** (blocks freed, recomputed later, often from the prefix cache). Then waiting sequences are admitted FCFS. `policy="static"` is the baseline: a batch is admitted only when the previous one has finished entirely, and it may fill every slot |

## Tests

They run on CPU, with a random GPT-2 in float64. They check:
- paged, chunked prefill plus decode equals a plain causal forward;
- **engine output equals sequential greedy decoding for 20 mixed requests** under four
  configurations: ample memory, a pool small enough to force preemption and chunking (the
  test asserts preemption happened), static batching, and prefix caching off;
- a shared 32-token prompt is computed once: four later requests take 128 tokens from the
  prefix cache, and the saving in computed tokens is exactly that;
- with one long request among short ones, continuous batching needs fewer steps than
  static batching;
- allocator reference counts, LRU eviction order and the free/used invariant;
- a static batch fills every slot whatever the token budget, and the next batch waits for it;
- live serving produces the same tokens, with consistent timestamps;
- a request larger than the whole pool raises instead of hanging.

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

Open [`notebooks/benchmark_suite_colab.ipynb`](notebooks/benchmark_suite_colab.ipynb) in
Colab and run all cells, or:

```
pytest -q                                                     # CPU
python -m minivllm.suite fair live budget report --out results/my-run   # GPU, resumable
```

[`suite.py`](src/minivllm/suite.py) describes each benchmark. Live-traffic rates are set from
the static capacity measured on the same GPU, and the headline load was fixed before the run.
