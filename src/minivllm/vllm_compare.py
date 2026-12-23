"""The ``fair`` workloads on real vLLM, with the same limits as mini-vllm.

Run it in an environment that has vLLM (its torch version usually differs from the notebook's):

    PYTHONPATH=src python -m minivllm.vllm_compare --max-seqs 32 --out results/suite
"""

from __future__ import annotations

import argparse
import json
import os
import time

from .suite import SEEDS, load, requests_for


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-seqs", type=int, required=True)
    ap.add_argument("--out", default="results/suite")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "vllm.jsonl")
    done = {(r["max_seqs"], r["seed"]) for r in load(path)}
    todo = [s for s in SEEDS if (a.max_seqs, s) not in done]
    if not todo:
        return
    import vllm
    from vllm import LLM, SamplingParams

    llm = LLM(
        "gpt2",
        dtype="float16",
        max_model_len=1024,
        max_num_seqs=a.max_seqs,
        max_num_batched_tokens=2048,
        gpu_memory_utilization=0.8,
    )

    def generate(reqs):
        prompts = [{"prompt_token_ids": p} for p, _ in reqs]
        params = [SamplingParams(temperature=0, max_tokens=n, ignore_eos=True) for _, n in reqs]
        t0 = time.perf_counter()
        outs = llm.generate(prompts, params, use_tqdm=False)
        return time.perf_counter() - t0, sum(len(o.outputs[0].token_ids) for o in outs)

    generate(requests_for("random", 999, 32))  # warm-up
    for seed in todo:
        reqs = requests_for("random", seed)
        seconds, gen = generate(reqs)
        if gen != sum(n for _, n in reqs):
            raise RuntimeError(f"vLLM generated {gen} tokens, not the same work as mini-vllm")
        row = dict(max_seqs=a.max_seqs, seed=seed, seconds=seconds, gen_tokens=gen)
        row |= dict(gen_tok_per_s=gen / seconds, vllm=vllm.__version__)
        with open(path, "a") as f:
            f.write(json.dumps(row) + "\n")
        print(f"vLLM, {a.max_seqs} slots, seed {seed}: {gen / seconds:.0f} tok/s", flush=True)


if __name__ == "__main__":
    main()
