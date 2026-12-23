"""Five benchmarks for the claims a throughput number alone can't support.

    python -m minivllm.suite fair live budget --out results/suite   # GPU, resumable
    python -m minivllm.suite report --out results/suite

fair       All 256 requests arrive at once, on 5 random workloads. Static batching gets full
           ``max_seqs`` batches. The speedup is computed per workload, then averaged, with a
           95% t-interval. Also: 128 sequences, a 4x smaller KV pool, and prefix caching.
live       Requests arrive as a Poisson process. Reports p50/p99 time to first token (TTFT)
           and inter-token latency (ITL, the gap between two tokens of one request).
budget     The per-step token budget from 256 to 4,096 under live traffic: large prompt
           chunks delay the tokens of requests that are already streaming.
breakdown  Where a step's time goes, from the ``fair`` runs, and a least-squares fit of model
           time on steps, new tokens and context tokens. (Part of ``report``.)
vllm       vLLM on the same requests and limits, from ``vllm_compare.py``.

Live rates are fractions of the request rate static batching sustains in ``fair`` on the same
GPU, so a T4 and an A100 are loaded equally hard. The headline fraction is fixed here, before
any GPU run, so it can't be picked afterwards.
"""

from __future__ import annotations

import argparse
import json
import os
import random

import numpy as np

from .bench import workload
from .engine import Engine

SEEDS = (0, 1, 2, 3, 4)
LIVE_SEEDS = (0, 1, 2)
RATES = (0.5, 0.75, 1.0, 1.25)  # x static capacity
HEADLINE_RATE = 0.75
BUDGETS = (256, 512, 1024, 2048, 4096)
BUDGET_RATE = 1.0
T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}  # two-sided 95% t, by sample size

BASE = dict(policy="continuous", max_seqs=32, num_blocks=4096, max_tokens=2048, block_size=16)


def requests_for(load: str, seed: int, n: int = 256):
    if load == "shared-prefix":
        return workload(n, shared=256, seed=100 + seed, max_prompt=384)
    return workload(n, seed=seed)


def poisson_arrivals(n: int, rate: float, seed: int) -> list[float]:
    rng, t, out = random.Random(10_000 + seed), 0.0, []
    for _ in range(n):
        t += rng.expovariate(rate)
        out.append(t)
    return out


def plan(parts) -> list[dict]:
    """Every run, as {part, name, load, seed, rate, kw}."""
    jobs = []
    if "fair" in parts:
        jobs.append(("fair", "static-capped", "random", 0, None, dict(policy="static-capped")))
        for s in SEEDS:
            jobs += [
                ("fair", "static 32", "random", s, None, dict(policy="static")),
                ("fair", "continuous 32", "random", s, None, {}),
                ("fair", "continuous 128", "random", s, None, dict(max_seqs=128)),
                (
                    "fair",
                    "continuous 128, small pool",
                    "random",
                    s,
                    None,
                    dict(max_seqs=128, num_blocks=1024),
                ),
                (
                    "fair",
                    "prefix cache off",
                    "shared-prefix",
                    s,
                    None,
                    dict(max_seqs=128, prefix_caching=False),
                ),
                ("fair", "prefix cache on", "shared-prefix", s, None, dict(max_seqs=128)),
            ]
    if "live" in parts:
        for s in LIVE_SEEDS:
            for r in RATES:
                jobs.append(("live", "static 32", "random", s, r, dict(policy="static")))
                jobs.append(("live", "continuous 32", "random", s, r, {}))
    if "budget" in parts:
        for s in LIVE_SEEDS:
            for b in BUDGETS:
                kw = dict(max_seqs=128, max_tokens=b)
                jobs.append(("budget", f"budget {b}", "random", s, BUDGET_RATE, kw))
    keys = ("part", "name", "load", "seed", "rate", "kw")
    return [dict(zip(keys, j, strict=True)) for j in jobs]


def static_capacity(rows) -> float:
    """Requests/s static batching completes when all requests are waiting."""
    rs = [r for r in rows if (r["part"], r["name"]) == ("fair", "static 32")]
    if len(rs) < len(SEEDS):
        raise SystemExit("run the 'fair' part first: live rates are set from its static runs")
    return float(np.mean([r["requests"] / r["seconds"] for r in rs]))


def measure(model, job: dict, n: int = 256, capacity: float | None = None) -> dict:
    kw = {**BASE, **job["kw"]}
    reqs = requests_for(job["load"], job["seed"], n)
    Engine(model, **kw).generate(requests_for(job["load"], 999, 4))  # warm-up
    e = Engine(model, **kw)
    rps = None if job["rate"] is None else job["rate"] * capacity
    arrivals = [0.0] * n if rps is None else poisson_arrivals(n, rps, job["seed"])
    seqs = e.serve(reqs, arrivals)
    t0 = min(s.arrival for s in seqs) - arrivals[0]
    wall = max(s.finish_time for s in seqs) - t0
    gen = sum(len(s.out) for s in seqs)
    st = e.stats
    return {
        **{k: job[k] for k in ("part", "name", "load", "seed", "rate")},
        **kw,
        "rps": rps,
        "requests": n,
        "seconds": wall,
        "gen_tokens": gen,
        "gen_tok_per_s": gen / wall,
        "latency_mean": float(np.mean([s.finish_time - s.arrival for s in seqs])),
        "steps": st.steps,
        "mean_batch": float(np.mean(st.batch_sizes)),
        "max_batch": max(st.batch_sizes),
        "preemptions": st.preemptions,
        "computed_tokens": st.computed_tokens,
        "prefix_hit_tokens": st.prefix_hit_tokens,
        "time_parts": st.seconds,
        "ttft": [round(s.first_token_time - s.arrival, 5) for s in seqs],
        "itl_ms": [
            round(1000 * (b - a), 2)
            for s in seqs
            for a, b in zip(s.token_times, s.token_times[1:], strict=False)
        ],
        "spans": [[round(s.start_time - t0, 4), round(s.finish_time - t0, 4)] for s in seqs],
        "log": [[a, b, c, round(d, 6)] for a, b, c, d in st.log],
    }


def key(r) -> tuple:
    return (r["part"], r["name"], r["seed"], r["rate"])


def load(path) -> list[dict]:
    if not os.path.exists(path):
        return []
    rows = []
    with open(path) as f:
        for line in f:
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:  # a line cut off by a disconnect: run it again
                print("skipping an incomplete row")
    return rows


# ------------------------------------------------------------------------------ analysis
def interval(xs) -> tuple[float, float]:
    """Mean and 95% half-width (t-interval)."""
    xs = np.asarray(xs, float)
    if len(xs) < 2:
        return float(xs.mean()), float("nan")
    return float(xs.mean()), float(T95[len(xs)] * xs.std(ddof=1) / len(xs) ** 0.5)


def paired(rows, a, b, part="fair", field="gen_tok_per_s"):
    """Ratio a/b on each seed both have."""
    get = lambda n: {r["seed"]: r[field] for r in rows if (r["part"], r["name"]) == (part, n)}
    x, y = get(a), get(b)
    return [x[s] / y[s] for s in sorted(x.keys() & y.keys())]


def pooled(rows, part, name, rate, field, q):
    v = [
        x for r in rows if (r["part"], r["name"], r["rate"]) == (part, name, rate) for x in r[field]
    ]
    return float(np.percentile(v, q)) if v else float("nan")


def fit_step_time(rows):
    """model seconds ~ a + b * new tokens + c * context tokens, over every step in rows."""
    log = np.array([x for r in rows for x in r["log"]], float)
    X = np.column_stack([np.ones(len(log)), log[:, 1], log[:, 2]])
    coef, *_ = np.linalg.lstsq(X, log[:, 3], rcond=None)
    resid = log[:, 3] - X @ coef
    r2 = 1 - resid.var() / log[:, 3].var()
    return coef, float(r2), log


def table(head, body) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + [
        "| " + " | ".join(map(str, b)) + " |" for b in body
    ]


def pm(xs, digits=0) -> str:
    m, h = interval(xs)
    return f"{m:.{digits}f}" if np.isnan(h) else f"{m:.{digits}f} ± {h:.{digits}f}"


def report(rows, vllm_rows=()) -> tuple[str, dict]:
    out, post = [], {}
    fair = [r for r in rows if r["part"] == "fair"]
    names = list(dict.fromkeys(r["name"] for r in fair))
    if fair:
        out += ["## 1. Fair baseline (all requests at once)", ""]
        body = []
        for n in names:
            rs = [r for r in fair if r["name"] == n]
            body.append(
                [n, len(rs), pm([r["gen_tok_per_s"] for r in rs])]
                + [f"{np.mean([r[k] for r in rs]):.1f}" for k in ("mean_batch", "latency_mean")]
                + [
                    f"{np.mean([r[k] for r in rs]):,.0f}"
                    for k in ("preemptions", "computed_tokens")
                ]
            )
        head = ["config", "runs", "tok/s (95% CI)", "mean batch", "mean latency (s)"]
        out += table(head + ["preemptions", "tokens through the model"], body) + [""]
        sp = paired(fair, "continuous 32", "static 32")
        if sp:
            post["speedup"], post["speedup_ci"] = interval(sp)
            out += [f"Continuous over static, both with 32 slots: **{pm(sp, 2)}x**", ""]
        px = paired(fair, "prefix cache on", "prefix cache off")
        if px:
            tk = paired(fair, "prefix cache on", "prefix cache off", field="computed_tokens")
            out += [f"Prefix cache: {pm(px, 2)}x throughput, {pm(tk, 2)}x the tokens computed", ""]
    live = [r for r in rows if r["part"] == "live"]
    lat_head = ["TTFT p50 (s)", "TTFT p99 (s)", "ITL p50 (ms)", "ITL p99 (ms)", "tok/s"]

    def lat(part, name, rate):
        q = [pooled(rows, part, name, rate, "ttft", p) for p in (50, 99)]
        i = [pooled(rows, part, name, rate, "itl_ms", p) for p in (50, 99)]
        t = [
            r["gen_tok_per_s"]
            for r in rows
            if (r["part"], r["name"], r["rate"]) == (part, name, rate)
        ]
        return [f"{x:.2f}" for x in q] + [f"{x:.0f}" for x in i] + [f"{np.mean(t):.0f}"]

    if live:
        out += ["## 2. Live traffic (Poisson arrivals, 32 slots)", ""]
        cells = sorted({(r["rate"], r["name"]) for r in live}, key=lambda c: (c[0], c[1][0] != "s"))
        rps = {r["rate"]: r["rps"] for r in live}
        out += table(
            ["load (x static capacity)", "requests/s", "config"] + lat_head,
            [[c, f"{rps[c]:.1f}", n] + lat("live", n, c) for c, n in cells],
        )
        out += [""]
        if HEADLINE_RATE in rps:
            post["rate"] = rps[HEADLINE_RATE]
        for n in ("static 32", "continuous 32"):
            post[f"ttft_p99 {n}"] = pooled(rows, "live", n, HEADLINE_RATE, "ttft", 99)
    if any(r["part"] == "budget" for r in rows):
        out += [f"## 3. Token budget per step ({BUDGET_RATE:g}x static capacity, 128 slots)", ""]
        have = [b for b in BUDGETS if any(r["name"] == f"budget {b}" for r in rows)]
        body = [[b] + lat("budget", f"budget {b}", BUDGET_RATE) for b in have]
        out += table(["budget"] + lat_head, body) + [""]
    if vllm_rows:
        out += ["## 4. Against vLLM", ""]
        body = []
        for m in sorted({r["max_seqs"] for r in vllm_rows}):
            v = {r["seed"]: r["gen_tok_per_s"] for r in vllm_rows if r["max_seqs"] == m}
            o = {r["seed"]: r["gen_tok_per_s"] for r in fair if r["name"] == f"continuous {m}"}
            share = [100 * o[s] / v[s] for s in sorted(o.keys() & v.keys())]
            body.append([m, pm(list(v.values())), pm(list(o.values())) if o else "-"])
            body[-1].append(pm(share) + "%" if share else "-")
            if share:
                post[f"vllm_share {m}"] = interval(share)[0]
        out += table(["slots", "vLLM tok/s", "mini-vllm tok/s", "mini-vllm / vLLM"], body) + [""]
        out += [f"vLLM {vllm_rows[0]['vllm']}, same requests, token budget and precision.", ""]
    if fair:
        out += ["## 5. Where the time goes", ""]
        parts = ("schedule", "batch", "model", "update")
        body = []
        for n in names:
            rs = [r for r in fair if r["name"] == n]
            tot = {p: sum(r["time_parts"][p] for r in rs) for p in parts}
            steps, s = sum(r["steps"] for r in rs), sum(tot.values())
            body.append(
                [n, f"{1000 * s / steps:.1f}"] + [f"{100 * tot[p] / s:.0f}%" for p in parts]
            )
        out += table(["config", "ms per step", *parts], body) + [""]
        (a, b, c), r2, _ = fit_step_time(fair)
        out += [
            f"Fit over all steps: model time = {1e3 * a:.1f} ms + {1e6 * b:.1f} us per new token "
            f"+ {1e6 * c:.2f} us per context token (R² = {r2:.2f}).",
            "",
        ]
    return "\n".join(out), post


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("parts", nargs="+", choices=["fair", "live", "budget", "report"])
    ap.add_argument("--out", default="results/suite")
    ap.add_argument("--model", default="gpt2")
    a = ap.parse_args(argv)
    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "runs.jsonl")
    rows = load(path)
    if rows:  # rewrite, dropping any half-written line
        with open(path, "w") as f:
            f.writelines(json.dumps(r) + "\n" for r in rows)
    done = {key(r) for r in rows}
    todo = [j for j in plan(a.parts) if key(j) not in done]
    if todo:
        import torch

        from .model import PagedGPT2

        model = PagedGPT2.from_pretrained(a.model)
        for i, job in enumerate(todo, 1):
            cap = None if job["rate"] is None else static_capacity(rows)
            r = measure(model, job, capacity=cap)
            r |= {"device": torch.cuda.get_device_name(), "torch": torch.__version__}
            with open(path, "a") as f:
                f.write(json.dumps(r) + "\n")
            rows.append(r)
            at = "" if job["rate"] is None else f" @ {r['rps']:.1f} requests/s"
            print(
                f"[{i}/{len(todo)}] {job['part']}: {job['name']}{at}, seed {job['seed']}: "
                f"{r['gen_tok_per_s']:.0f} tok/s, mean batch {r['mean_batch']:.1f}, "
                f"p99 TTFT {np.percentile(r['ttft'], 99):.2f} s",
                flush=True,
            )
    if "report" in a.parts:
        text, post = report(rows, load(os.path.join(a.out, "vllm.jsonl")))
        with open(os.path.join(a.out, "summary.md"), "w", encoding="utf-8") as f:
            f.write(text)
        with open(os.path.join(a.out, "post.json"), "w") as f:
            json.dump(post, f, indent=2)
        print(text)


if __name__ == "__main__":
    main()
