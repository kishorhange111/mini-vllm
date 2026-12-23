"""Command line for the benchmarks. Finished runs are skipped, so it can be restarted.

fair     256 requests at once, on 5 random workloads: static and continuous batching, a
         larger batch, a smaller KV pool, and prefix caching
live     Poisson arrivals at several loads: time to first token and inter-token latency
budget   the token budget per step, under live traffic
report   write summary.md from the results
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from .report import build_report
from .runs import PARTS, measure, row_key, static_capacity
from .storage import append_row, read_rows, write_rows


def run(parts: list[str], out: Path, model_name: str):
    import torch

    from ..model import PagedGPT2

    path = out / "runs.jsonl"
    rows = read_rows(path)
    done = {row_key(r) for r in rows}
    jobs = [job for part in parts for job in PARTS[part]() if job.key not in done]
    if not jobs:
        return
    write_rows(path, rows)  # drops a half-written last line, which appending would corrupt

    model = PagedGPT2.from_pretrained(model_name)
    device = {"device": torch.cuda.get_device_name(), "torch": torch.__version__}
    for i, job in enumerate(jobs, 1):
        capacity = None if job.rate is None else static_capacity(rows)
        row = measure(model, job, capacity=capacity) | device
        append_row(path, row)
        rows.append(row)
        print(f"[{i}/{len(jobs)}] {describe(row)}", flush=True)


def describe(row: dict) -> str:
    load = "" if row["rps"] is None else f" at {row['rps']:.1f} requests/s"
    return (
        f"{row['part']}: {row['name']}{load}, seed {row['seed']}: "
        f"{row['gen_tok_per_s']:.0f} tok/s, mean batch {row['mean_batch']:.1f}, "
        f"p99 TTFT {np.percentile(row['ttft'], 99):.2f} s"
    )


def write_report(out: Path):
    text = build_report(read_rows(out / "runs.jsonl"), read_rows(out / "vllm.jsonl"))
    (out / "summary.md").write_text(text, encoding="utf-8")
    print(text)


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(
        prog="python -m minivllm.benchmarks",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("parts", nargs="+", choices=[*PARTS, "report"])
    parser.add_argument("--out", type=Path, required=True, help="results folder")
    parser.add_argument("--model", default="gpt2")
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    parts = [p for p in PARTS if p in args.parts]
    if parts:
        run(parts, args.out, args.model)
    if "report" in args.parts:
        write_report(args.out)


if __name__ == "__main__":
    main()
