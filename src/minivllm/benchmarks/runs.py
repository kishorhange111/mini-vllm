"""What to run, and how one run is measured."""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import pairwise

import numpy as np

from ..engine import Engine
from .workloads import WARMUP_SEED, poisson_arrivals, requests_for

SEEDS = (0, 1, 2, 3, 4)
LIVE_SEEDS = (0, 1, 2)
# Live traffic is set relative to what static batching sustains on the same GPU, so a T4 and
# an A100 are loaded equally hard. The headline load was chosen before any GPU run.
LOADS = (0.5, 0.75, 1.0, 1.25)
HEADLINE_LOAD = 0.75
BUDGETS = (256, 512, 1024, 2048, 4096)
BUDGET_LOAD = 1.0

DEFAULTS = dict(policy="continuous", max_seqs=32, num_blocks=4096, max_tokens=2048, block_size=16)


@dataclass(frozen=True)
class Job:
    part: str
    name: str
    seed: int
    rate: float | None = None  # multiple of static capacity; None: all requests at once
    load: str = "random"
    options: dict = field(default_factory=dict)  # Engine arguments that differ from DEFAULTS

    @property
    def key(self) -> tuple:
        return self.part, self.name, self.seed, self.rate


def row_key(row: dict) -> tuple:
    return row["part"], row["name"], row["seed"], row["rate"]


def fair_jobs() -> list[Job]:
    configs = [
        ("static 32", "random", dict(policy="static")),
        ("continuous 32", "random", {}),
        ("continuous 128", "random", dict(max_seqs=128)),
        ("continuous 128, small pool", "random", dict(max_seqs=128, num_blocks=1024)),
        ("prefix cache off", "shared-prefix", dict(max_seqs=128, prefix_caching=False)),
        ("prefix cache on", "shared-prefix", dict(max_seqs=128)),
    ]
    capped = Job("fair", "static-capped", 0, options=dict(policy="static-capped"))
    return [capped] + [
        Job("fair", name, seed, load=load, options=options)
        for seed in SEEDS
        for name, load, options in configs
    ]


def live_jobs() -> list[Job]:
    configs = [("static 32", dict(policy="static")), ("continuous 32", {})]
    return [
        Job("live", name, seed, rate, options=options)
        for seed in LIVE_SEEDS
        for rate in LOADS
        for name, options in configs
    ]


def budget_jobs() -> list[Job]:
    return [
        Job("budget", f"budget {b}", seed, BUDGET_LOAD, options=dict(max_seqs=128, max_tokens=b))
        for seed in LIVE_SEEDS
        for b in BUDGETS
    ]


PARTS = {"fair": fair_jobs, "live": live_jobs, "budget": budget_jobs}


def static_capacity(rows: list[dict]) -> float:
    """Requests per second that static batching completes when all of them are waiting."""
    runs = [r for r in rows if (r["part"], r["name"]) == ("fair", "static 32")]
    if len(runs) < len(SEEDS):
        raise SystemExit("run the 'fair' part first: live rates are set from its static runs")
    return float(np.mean([r["requests"] / r["seconds"] for r in runs]))


def measure(model, job: Job, n: int = 256, capacity: float | None = None) -> dict:
    options = {**DEFAULTS, **job.options}
    Engine(model, **options).generate(requests_for(job.load, WARMUP_SEED, 4))

    rps = None if job.rate is None else job.rate * capacity
    arrivals = [0.0] * n if rps is None else poisson_arrivals(n, rps, job.seed)
    engine = Engine(model, **options)
    seqs = engine.serve(requests_for(job.load, job.seed, n), arrivals)

    start = seqs[0].arrival - arrivals[0]
    seconds = max(s.finish_time for s in seqs) - start
    generated = sum(len(s.out) for s in seqs)
    stats, scheduler = engine.stats, engine.scheduler
    return {
        "part": job.part,
        "name": job.name,
        "load": job.load,
        "seed": job.seed,
        "rate": job.rate,
        **options,
        "rps": rps,
        "requests": n,
        "seconds": seconds,
        "gen_tokens": generated,
        "gen_tok_per_s": generated / seconds,
        "latency_mean": float(np.mean([s.finish_time - s.arrival for s in seqs])),
        "steps": len(stats.steps),
        "mean_batch": float(np.mean(stats.batch_sizes)),
        "max_batch": max(stats.batch_sizes),
        "preemptions": scheduler.preemptions,
        "computed_tokens": stats.computed_tokens,
        "prefix_hit_tokens": scheduler.prefix_hit_tokens,
        "time_parts": stats.seconds,
        "ttft": [round(s.first_token_time - s.arrival, 5) for s in seqs],
        "itl_ms": [round(1000 * (b - a), 2) for s in seqs for a, b in pairwise(s.token_times)],
        "spans": [[round(s.start_time - start, 4), round(s.finish_time - start, 4)] for s in seqs],
        "log": [[*counts, round(t, 6)] for *counts, t in stats.steps],
    }
