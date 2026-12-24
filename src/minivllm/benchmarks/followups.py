"""Three questions the main suite left open, all with 32 slots.

skew    how much does continuous batching gain when a few outputs are much longer?
load    when does the queue build up, as traffic nears what continuous batching can sustain?
prefix  does prefix caching help under live traffic, and not just when everything is queued?

    python -m minivllm.benchmarks.followups --out results/followups
"""

from __future__ import annotations

import random
import sys

import numpy as np

from .harness import itl_ms, main, requests_per_second, time_requests, ttft_ms
from .report import table, with_interval
from .workloads import VOCAB, WARMUP_SEED, requests_for

OUTPUTS = ("equal", "uniform", "skewed")
LOADS = (0.8, 0.95)
PREFIX_LOADS = (0.75, 0.95)
SEEDS = (0, 1, 2)
OPTIONS = dict(max_seqs=32, num_blocks=4096, block_size=16, max_tokens=2048)
LONGEST_OUTPUT = 1024


def requests_with(outputs: str, n: int, seed: int):
    """Prompts of 16-512 tokens. Outputs average about 136 tokens, however they are spread."""
    prompts, lengths = random.Random(seed), random.Random(1000 + seed)

    def output():
        if outputs == "equal":
            return 136
        if outputs == "uniform":
            return lengths.randint(16, 256)
        # log-normal: half are under 65 tokens, a few run to 1,000
        return min(LONGEST_OUTPUT, max(4, round(lengths.lognormvariate(4.17, 1.25))))

    return [
        ([prompts.randrange(VOCAB) for _ in range(prompts.randint(16, 512))], output())
        for _ in range(n)
    ]


def jobs() -> list[tuple]:
    """(part, case, config, seed). Loads need the capacity measured by the runs before them."""
    return [
        *(("skew", o, p, s) for s in SEEDS for o in OUTPUTS for p in ("static", "continuous")),
        *(("load", x, "continuous", s) for s in SEEDS for x in LOADS),
        *(("prefix", "all at once", "cache off", s) for s in SEEDS),
        *(
            ("prefix", x, f"cache {c}", s)
            for s in SEEDS
            for x in PREFIX_LOADS
            for c in ("off", "on")
        ),
    ]


def key(row: dict) -> tuple:
    return row["part"], row["case"], row["config"], row["seed"]


def select(rows: list[dict], *job) -> list[dict]:
    return [r for r in rows if key(r)[:3] == job]


def measure(model, job: tuple, rows: list[dict], n: int | None = None) -> dict:
    part, case, config, seed = job
    options, rps = dict(OPTIONS), None
    if part == "skew":
        options["policy"] = config
        requests = requests_with(case, n or 256, seed)
    elif part == "load":
        rps = case * requests_per_second(select(rows, "skew", "uniform", "continuous"))
        requests = requests_with("uniform", n or 512, seed)
    else:
        options["prefix_caching"] = config == "cache on"
        requests = requests_for("shared-prefix", seed, n or 256)
        if case != "all at once":
            rps = case * requests_per_second(select(rows, "prefix", "all at once", "cache off"))
    warmup = requests_with("uniform", 4, WARMUP_SEED)
    row = time_requests(model, requests, warmup, options, rps, seed)
    row["mean_batch"] = float(np.mean([step[0] for step in row["log"]]))
    row["computed_tokens"] = sum(step[1] for step in row["log"])
    return {"part": part, "case": case, "config": config, **row}


def build_report(rows: list[dict]) -> str:
    skew = []
    for outputs in OUTPUTS:
        static = select(rows, "skew", outputs, "static")
        continuous = select(rows, "skew", outputs, "continuous")
        a, b = ([r["gen_tok_per_s"] for r in runs] for runs in (static, continuous))
        speedups = [y / x for x, y in zip(a, b, strict=True)]
        slots = [f"{np.mean([r['mean_batch'] for r in runs]):.1f}" for runs in (static, continuous)]
        each = ", ".join(f"{x:.2f}" for x in speedups)
        mean = f"{np.mean(speedups):.2f}x"
        skew.append([outputs, with_interval(a), with_interval(b), *slots, mean, each])

    load = []
    for x in LOADS:
        runs = select(rows, "load", x, "continuous")
        each = ", ".join(f"{ttft_ms([r], 99):.0f}" for r in runs)
        load.append([f"{x:.0%}", f"{runs[0]['rps']:.1f}", *latencies(runs), each])

    prefix = []
    for x in PREFIX_LOADS:
        for config in ("cache off", "cache on"):
            runs = select(rows, "prefix", x, config)
            tokens = f"{np.mean([r['computed_tokens'] for r in runs]):,.0f}"
            prefix.append([f"{x:.0%}", f"{runs[0]['rps']:.1f}", config, tokens, *latencies(runs)])

    latency = ["TTFT p50 (ms)", "TTFT p99 (ms)", "ITL p50 (ms)", "ITL p99 (ms)"]
    skew_header = ["outputs", "static tok/s", "continuous tok/s", "static batch"]
    skew_header += ["continuous batch", "speedup", "in each run"]
    return "\n".join(
        [
            f"# Follow-ups ({rows[0]['device']})",
            "",
            "## Output lengths, all requests at once",
            "",
            *table(skew_header, skew),
            "",
            "## Load, relative to continuous batching",
            "",
            *table(["load", "requests/s", *latency, "TTFT p99 in each run"], load),
            "",
            "## Shared 256-token prefix, live traffic",
            "",
            *table(["load", "requests/s", "config", "tokens computed", *latency], prefix),
            "",
        ]
    )


def latencies(runs: list[dict]) -> list[str]:
    times = [ttft_ms(runs, 50), ttft_ms(runs, 99), itl_ms(runs, 50), itl_ms(runs, 99)]
    return [f"{t:,.0f}" for t in times]


if __name__ == "__main__":
    main(sys.modules[__name__], positions=512 + LONGEST_OUTPUT)
