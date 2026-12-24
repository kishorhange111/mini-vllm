"""Does one long prompt freeze everyone who is already streaming, and does chunking fix it?

One request in five gets a long prompt, the others 16-128 tokens. Every token budget sees the
same requests at the same times. The largest budget fits any prompt in one step: no chunking.

    python -m minivllm.benchmarks.long_prompts --out results/long-prompts
"""

from __future__ import annotations

import random
import sys

import numpy as np

from .harness import itl_ms, main, requests_per_second, time_requests
from .report import table
from .workloads import VOCAB, WARMUP_SEED

LENGTHS = (512, 1024, 2048, 4096)
NO_CHUNKING = 8192
BUDGETS = (256, 512, 1024, NO_CHUNKING)
SEEDS = (0, 1, 2)
LOAD = 0.6  # of capacity, which is measured separately for each prompt length
OPTIONS = dict(max_seqs=32, num_blocks=9216, block_size=16)


def mixed_requests(n: int, seed: int, length: int):
    rng = random.Random(seed)
    long = set(rng.sample(range(n), round(n / 5)))
    # drawn before the tokens, so that changing the length changes nothing else
    shapes = [(rng.randint(16, 128), rng.randint(16, 256)) for _ in range(n)]
    return [
        ([rng.randrange(VOCAB) for _ in range(length if i in long else short)], out)
        for i, (short, out) in enumerate(shapes)
    ]


def jobs() -> list[tuple]:
    """(length, budget, seed). Without a budget it's a capacity run, needed by the others."""
    return [(n, b, seed) for n in LENGTHS for b in (None, *BUDGETS) for seed in SEEDS]


def key(row: dict) -> tuple:
    return row["length"], row["budget"], row["seed"]


def select(rows: list[dict], length: int, budget: int | None) -> list[dict]:
    return [r for r in rows if (r["length"], r["budget"]) == (length, budget)]


def measure(model, job: tuple, rows: list[dict], n: int = 256) -> dict:
    length, budget, seed = job
    rps = LOAD * requests_per_second(select(rows, length, None)) if budget else None
    options = OPTIONS | {"max_tokens": budget or 2048}
    requests, warmup = mixed_requests(n, seed, length), mixed_requests(5, WARMUP_SEED, length)
    row = time_requests(model, requests, warmup, options, rps, seed)
    return {"length": length, "budget": budget, **row}


def build_report(rows: list[dict]) -> str:
    lines = [f"# Long prompts ({rows[0]['device']})", ""]
    header = ["tokens per step", "ITL p50", "ITL p99", "ITL p99.9", "longest gap"]
    header += ["short requests stalled > 100 ms", "short: TTFT p99", "long: TTFT p50"]
    for length in LENGTHS:
        body = []
        for budget in BUDGETS:
            runs = select(rows, length, budget)
            # (prompt length, time to first token, longest gap) of every request
            requests = [
                (prompt, 1000 * ttft, max(gaps))
                for r in runs
                for prompt, ttft, gaps in zip(
                    r["prompt_tokens"], r["ttft"], r["itl_ms"], strict=True
                )
            ]
            short = np.array([r for r in requests if r[0] != length])
            long = np.array([r for r in requests if r[0] == length])
            times = [itl_ms(runs, q) for q in (50, 99, 99.9, 100)]
            waits = [np.percentile(short[:, 1], 99), np.percentile(long[:, 1], 50)]
            stalled = f"{np.mean(short[:, 2] > 100):.0%}"
            name = "no chunking" if budget == NO_CHUNKING else budget
            body.append([name, *(f"{t:.0f}" for t in times), stalled, *(f"{t:.0f}" for t in waits)])
        lines += [f"## {length:,}-token prompts, {runs[0]['rps']:.1f} requests/s", ""]
        lines += [*table(header, body), ""]
    return "\n".join([*lines, "Times are in ms, over the 768 requests of 3 workloads.", ""])


if __name__ == "__main__":
    main(sys.modules[__name__], positions=max(LENGTHS) + 256)
