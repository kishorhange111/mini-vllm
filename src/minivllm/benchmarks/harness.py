"""Shared by the follow-up tests: time one run, resume a list of runs, write the summary."""

from __future__ import annotations

import argparse
from itertools import pairwise
from pathlib import Path

import numpy as np

from ..engine import Engine
from .storage import append_row, read_rows, write_rows
from .workloads import poisson_arrivals


def time_requests(model, requests, warmup, options: dict, rps: float | None, seed: int) -> dict:
    """Serve ``requests`` at ``rps`` per second, or all at once if it is None."""
    Engine(model, **options).generate(warmup)
    engine = Engine(model, **options)
    arrivals = poisson_arrivals(len(requests), rps, seed) if rps else [0.0] * len(requests)
    seqs = engine.serve(requests, arrivals)

    start = seqs[0].arrival - arrivals[0]
    seconds = max(s.finish_time for s in seqs) - start
    return {
        "seed": seed,
        "rps": rps,
        "requests": len(requests),
        "seconds": seconds,
        "gen_tok_per_s": sum(len(s.out) for s in seqs) / seconds,
        "preemptions": engine.scheduler.preemptions,
        "prompt_tokens": [len(s.prompt) for s in seqs],
        "ttft": [round(s.first_token_time - s.arrival, 5) for s in seqs],
        "itl_ms": [[round(1000 * (b - a), 2) for a, b in pairwise(s.token_times)] for s in seqs],
        "log": [[*counts, round(t, 6)] for *counts, t in engine.stats.steps],
    }


def requests_per_second(runs: list[dict]) -> float:
    return float(np.mean([r["requests"] / r["seconds"] for r in runs]))


def ttft_ms(runs: list[dict], q: float) -> float:
    return 1000 * np.percentile([t for r in runs for t in r["ttft"]], q)


def itl_ms(runs: list[dict], q: float) -> float:
    return np.percentile([gap for r in runs for gaps in r["itl_ms"] for gap in gaps], q)


def stretch_positions(model, positions: int):
    """Let GPT-2 take prompts beyond its 1,024 positions by repeating the embeddings.

    The text it generates is then meaningless, but each token costs the same to compute.
    """
    model.wpe = model.wpe.repeat(-(-positions // len(model.wpe)), 1)


def main(module, positions: int):
    """Run the jobs of ``module`` that aren't in the results folder yet, then report."""
    parser = argparse.ArgumentParser(description=module.__doc__)
    parser.add_argument("--out", type=Path, required=True, help="results folder")
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=True)

    path = out / "runs.jsonl"
    rows = read_rows(path)
    done = {module.key(r) for r in rows}
    todo = [job for job in module.jobs() if job not in done]
    if todo:
        import torch

        from ..model import PagedGPT2

        write_rows(path, rows)  # drops a half-written last line
        model = PagedGPT2.from_pretrained("gpt2")
        stretch_positions(model, positions)
        for i, job in enumerate(todo, 1):
            row = module.measure(model, job, rows) | {"device": torch.cuda.get_device_name()}
            append_row(path, row)
            rows.append(row)
            print(f"[{i}/{len(todo)}] {job}: {row['gen_tok_per_s']:.0f} tok/s", flush=True)

    summary = module.build_report(rows)
    (out / "summary.md").write_text(summary, encoding="utf-8")
    print(summary)
