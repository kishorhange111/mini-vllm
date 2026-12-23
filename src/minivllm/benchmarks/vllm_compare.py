"""The ``fair`` workloads on vLLM, with the same limits as mini-vllm.

vLLM usually needs its own environment, because it pins a torch version:

    PYTHONPATH=src python -m minivllm.benchmarks.vllm_compare --max-seqs 32 --out results/my-run
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

from .runs import SEEDS
from .storage import append_row, read_rows
from .workloads import WARMUP_SEED, requests_for


def timed_generate(llm, requests) -> float:
    from vllm import SamplingParams

    prompts = [{"prompt_token_ids": prompt} for prompt, _ in requests]
    params = [SamplingParams(temperature=0, max_tokens=n, ignore_eos=True) for _, n in requests]
    start = time.perf_counter()
    outputs = llm.generate(prompts, params, use_tqdm=False)
    seconds = time.perf_counter() - start
    if any(len(o.outputs[0].token_ids) != n for o, (_, n) in zip(outputs, requests, strict=True)):
        raise RuntimeError("vLLM stopped early, so it did less work than mini-vllm")
    return seconds


def main(argv: list[str] | None = None):
    parser = argparse.ArgumentParser(description="Run the fair workloads on vLLM.")
    parser.add_argument("--max-seqs", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True, help="results folder")
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "vllm.jsonl"
    done = {(r["max_seqs"], r["seed"]) for r in read_rows(path)}
    seeds = [seed for seed in SEEDS if (args.max_seqs, seed) not in done]
    if not seeds:
        return

    import vllm

    llm = vllm.LLM(
        "gpt2",
        dtype="float16",
        max_model_len=1024,
        max_num_seqs=args.max_seqs,
        max_num_batched_tokens=2048,
        gpu_memory_utilization=0.8,
    )
    timed_generate(llm, requests_for("random", WARMUP_SEED, 32))
    for seed in seeds:
        requests = requests_for("random", seed)
        seconds = timed_generate(llm, requests)
        generated = sum(n for _, n in requests)
        row = {
            "max_seqs": args.max_seqs,
            "seed": seed,
            "seconds": seconds,
            "gen_tokens": generated,
            "gen_tok_per_s": generated / seconds,
            "vllm": vllm.__version__,
        }
        append_row(path, row)
        rate = row["gen_tok_per_s"]
        print(f"vLLM, {args.max_seqs} slots, seed {seed}: {rate:.0f} tok/s", flush=True)


if __name__ == "__main__":
    main()
