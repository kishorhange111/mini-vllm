"""The figure in ``charts.png``. Needs matplotlib."""

from __future__ import annotations

import numpy as np

from .report import pooled_percentile, select
from .runs import BUDGET_LOAD, BUDGETS

COLORS = {"static 32": "#f5a623", "continuous 32": "#3b9ede"}


def plot(rows: list[dict]):
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    plot_slots(axes[0], rows)
    plot_ttft(axes[1], rows)
    plot_budget(axes[2], rows)
    for ax in axes:
        ax.legend()
        ax.grid(alpha=0.3)
    fig.tight_layout()
    return fig


def plot_slots(ax, rows):
    """Requests running over time, on the first workload."""
    for name, color in COLORS.items():
        spans = np.array(select(rows, "fair", name)[0]["spans"])
        times = np.sort(spans.ravel())
        started = np.searchsorted(np.sort(spans[:, 0]), times, side="right")
        finished = np.searchsorted(np.sort(spans[:, 1]), times, side="right")
        ax.step(times, started - finished, where="post", color=color, label=name)
    ax.set(title="Slots in use", xlabel="seconds", ylabel="requests running")


def plot_ttft(ax, rows):
    rps = {r["rate"]: r["rps"] for r in rows if r["part"] == "live"}
    loads = sorted(rps)
    for name, color in COLORS.items():
        p99 = [pooled_percentile(select(rows, "live", name, x), "ttft", 99) for x in loads]
        ax.plot([rps[x] for x in loads], p99, "o-", color=color, label=name)
    ax.set(title="p99 time to first token", xlabel="requests/s", ylabel="seconds", yscale="log")


def plot_budget(ax, rows):
    runs = {b: select(rows, "budget", f"budget {b}", BUDGET_LOAD) for b in BUDGETS}
    for q, style in ((50, "o--"), (99, "o-")):
        gaps = [pooled_percentile(rs, "itl_ms", q) for rs in runs.values()]
        ax.plot(BUDGETS, gaps, style, color=COLORS["continuous 32"], label=f"p{q}")
    ax.set(title="Gap between tokens", xlabel="token budget per step", ylabel="ms", xscale="log")
    ax.set_xticks(BUDGETS, BUDGETS)
    ax.minorticks_off()
