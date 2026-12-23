"""Turns result rows into the tables of ``summary.md``."""

from __future__ import annotations

import numpy as np

from .runs import BUDGET_LOAD, BUDGETS

T95 = {2: 12.706, 3: 4.303, 4: 3.182, 5: 2.776}  # two-sided 95% t value by sample size
PHASES = ("schedule", "batch", "model", "update")
LATENCY_COLUMNS = ["TTFT p50 (s)", "TTFT p99 (s)", "ITL p50 (ms)", "ITL p99 (ms)", "tok/s"]


def build_report(rows: list[dict], vllm_rows: list[dict] = ()) -> str:
    sections = [
        ("Fair baseline (all requests at once)", fair_section(rows)),
        ("Live traffic (Poisson arrivals, 32 slots)", live_section(rows)),
        (
            f"Token budget per step ({BUDGET_LOAD:g}x static capacity, 128 slots)",
            budget_section(rows),
        ),
        ("Against vLLM", vllm_section(rows, vllm_rows)),
        ("Where the time goes", time_section(rows)),
    ]
    lines = []
    for number, (title, body) in enumerate(sections, 1):
        if body:
            lines += [f"## {number}. {title}", "", *body, ""]
    return "\n".join(lines)


def fair_section(rows: list[dict]) -> list[str]:
    body = []
    for name, runs in by_name(rows, "fair").items():
        mean = {
            k: np.mean([r[k] for r in runs])
            for k in ("mean_batch", "latency_mean", "preemptions", "computed_tokens")
        }
        body.append(
            [
                name,
                len(runs),
                with_interval([r["gen_tok_per_s"] for r in runs]),
                f"{mean['mean_batch']:.1f}",
                f"{mean['latency_mean']:.1f}",
                f"{mean['preemptions']:,.0f}",
                f"{mean['computed_tokens']:,.0f}",
            ]
        )
    if not body:
        return []
    header = ["config", "runs", "tok/s (95% CI)", "mean batch", "mean latency (s)"]
    lines = table(header + ["preemptions", "tokens through the model"], body)

    speedup = paired_ratio(rows, "continuous 32", "static 32")
    if speedup:
        ratio = with_interval(speedup, 2)
        lines += ["", f"Continuous over static, both with 32 slots: **{ratio}x**"]
    throughput = paired_ratio(rows, "prefix cache on", "prefix cache off")
    if throughput:
        tokens = paired_ratio(rows, "prefix cache on", "prefix cache off", "computed_tokens")
        lines += [
            "",
            f"Prefix cache: {with_interval(throughput, 2)}x throughput, "
            f"{with_interval(tokens, 2)}x the tokens computed",
        ]
    return lines


def live_section(rows: list[dict]) -> list[str]:
    body = []
    rps = {r["rate"]: r["rps"] for r in rows if r["part"] == "live"}
    for load in sorted(rps):
        for name in ("static 32", "continuous 32"):
            runs = select(rows, "live", name, load)
            if runs:
                body.append([load, f"{rps[load]:.1f}", name, *latency_cells(runs)])
    header = ["load (x static capacity)", "requests/s", "config", *LATENCY_COLUMNS]
    return table(header, body) if body else []


def budget_section(rows: list[dict]) -> list[str]:
    runs = {b: select(rows, "budget", f"budget {b}", BUDGET_LOAD) for b in BUDGETS}
    body = [[b, *latency_cells(rs)] for b, rs in runs.items() if rs]
    return table(["budget", *LATENCY_COLUMNS], body) if body else []


def vllm_section(rows: list[dict], vllm_rows: list[dict]) -> list[str]:
    body = []
    for slots in sorted({r["max_seqs"] for r in vllm_rows}):
        theirs = {r["seed"]: r["gen_tok_per_s"] for r in vllm_rows if r["max_seqs"] == slots}
        ours = {r["seed"]: r["gen_tok_per_s"] for r in select(rows, "fair", f"continuous {slots}")}
        share = [100 * ours[seed] / theirs[seed] for seed in sorted(ours.keys() & theirs.keys())]
        body.append(
            [
                slots,
                with_interval(list(theirs.values())),
                with_interval(list(ours.values())) if ours else "-",
                with_interval(share) + "%" if share else "-",
            ]
        )
    if not body:
        return []
    version = vllm_rows[0]["vllm"]
    return [
        *table(["slots", "vLLM tok/s", "mini-vllm tok/s", "mini-vllm / vLLM"], body),
        "",
        f"vLLM {version}, same requests, token budget and precision.",
    ]


def time_section(rows: list[dict]) -> list[str]:
    body, fair = [], by_name(rows, "fair")
    for name, runs in fair.items():
        seconds = {p: sum(r["time_parts"][p] for r in runs) for p in PHASES}
        total, steps = sum(seconds.values()), sum(r["steps"] for r in runs)
        shares = [f"{100 * seconds[p] / total:.0f}%" for p in PHASES]
        body.append([name, f"{1000 * total / steps:.1f}", *shares])
    if not body:
        return []
    (fixed, per_new, per_context), r2 = fit_step_time([r for runs in fair.values() for r in runs])
    return [
        *table(["config", "ms per step", *PHASES], body),
        "",
        f"Fit over all steps: model time = {1e3 * fixed:.1f} ms + {1e6 * per_new:.1f} us per "
        f"new token + {1e6 * per_context:.2f} us per context token (R² = {r2:.2f}).",
    ]


def select(rows: list[dict], part: str, name: str, rate: float | None = None) -> list[dict]:
    return [r for r in rows if (r["part"], r["name"], r["rate"]) == (part, name, rate)]


def by_name(rows: list[dict], part: str) -> dict[str, list[dict]]:
    groups = {}
    for r in rows:
        if r["part"] == part:
            groups.setdefault(r["name"], []).append(r)
    return groups


def interval(values) -> tuple[float, float]:
    """Mean and 95% half-width of a t interval."""
    values = np.asarray(values, float)
    n = len(values)
    if n < 2:
        return float(values.mean()), float("nan")
    return float(values.mean()), float(T95[n] * values.std(ddof=1) / n**0.5)


def paired_ratio(rows, name: str, baseline: str, metric: str = "gen_tok_per_s") -> list[float]:
    """``name`` over ``baseline`` in the fair runs, on each seed that has both."""
    a = {r["seed"]: r[metric] for r in select(rows, "fair", name)}
    b = {r["seed"]: r[metric] for r in select(rows, "fair", baseline)}
    return [a[seed] / b[seed] for seed in sorted(a.keys() & b.keys())]


def pooled_percentile(runs: list[dict], metric: str, q: float) -> float:
    return float(np.percentile([x for r in runs for x in r[metric]], q))


def fit_step_time(rows: list[dict]) -> tuple[np.ndarray, float]:
    """Least squares over every step: seconds = a + b * new tokens + c * context tokens."""
    log = np.array([step for r in rows for step in r["log"]], float)
    _, new, context, seconds = log.T
    X = np.column_stack([np.ones(len(log)), new, context])
    coef, *_ = np.linalg.lstsq(X, seconds, rcond=None)
    r2 = 1 - (seconds - X @ coef).var() / seconds.var()
    return coef, float(r2)


def latency_cells(runs: list[dict]) -> list[str]:
    ttft = [f"{pooled_percentile(runs, 'ttft', q):.2f}" for q in (50, 99)]
    itl = [f"{pooled_percentile(runs, 'itl_ms', q):.0f}" for q in (50, 99)]
    return [*ttft, *itl, f"{np.mean([r['gen_tok_per_s'] for r in runs]):.0f}"]


def with_interval(values, digits: int = 0) -> str:
    mean, half_width = interval(values)
    text = f"{mean:.{digits}f}"
    return text if np.isnan(half_width) else f"{text} ± {half_width:.{digits}f}"


def table(header: list, body: list[list]) -> list[str]:
    def line(cells):
        return "| " + " | ".join(map(str, cells)) + " |"

    return [line(header), "|" + "---|" * len(header), *map(line, body)]
