import json
from pathlib import Path

import numpy as np
import pytest

from minivllm.benchmarks import runs
from minivllm.benchmarks.report import build_report, fit_step_time, interval, paired_ratio
from minivllm.benchmarks.storage import append_row, read_rows, write_rows
from minivllm.benchmarks.workloads import poisson_arrivals

PUBLISHED = Path(__file__).parents[1] / "results" / "suite-T4"


def test_published_summary_matches_the_raw_data():
    rows = read_rows(PUBLISHED / "runs.jsonl")
    report = build_report(rows, read_rows(PUBLISHED / "vllm.jsonl"))
    assert report == (PUBLISHED / "summary.md").read_text(encoding="utf-8")


def test_every_job_can_be_measured_and_reported(model, make_requests, monkeypatch):
    monkeypatch.setattr(runs, "requests_for", lambda load, seed, n: make_requests(n, seed))
    monkeypatch.setitem(runs.DEFAULTS, "block_size", 4)
    jobs = [job for make_jobs in runs.PARTS.values() for job in make_jobs()]
    assert len({job.key for job in jobs}) == len(jobs)

    rows = [runs.measure(model, job, n=6, capacity=1000) for job in jobs if job.seed < 2]
    rows = json.loads(json.dumps(rows))
    assert {runs.row_key(r) for r in rows} == {job.key for job in jobs if job.seed < 2}
    vllm = [dict(max_seqs=32, seed=s, gen_tok_per_s=1e6, vllm="test") for s in (0, 1)]
    report = build_report(rows, vllm)
    assert [line[3] for line in report.splitlines() if line.startswith("## ")] == list("12345")
    assert "nan" not in report


def test_speedup_is_paired_by_seed():
    def row(name, seed, speed):
        return dict(part="fair", name=name, seed=seed, rate=None, gen_tok_per_s=speed)

    rows = [row("a", 0, 30), row("a", 1, 80), row("a", 2, 1), row("b", 1, 20), row("b", 0, 10)]
    assert paired_ratio(rows, "a", "b") == [3, 4]


def test_interval_is_a_t_interval():
    assert interval([1, 2, 3]) == pytest.approx((2, 4.303 / 3**0.5))


def test_step_time_fit_recovers_a_known_cost():
    sizes = np.random.default_rng(0).integers(1, 9999, (50, 2)).tolist()
    log = [[1, new, context, 0.01 + 2e-6 * new + 3e-7 * context] for new, context in sizes]
    coef, r2 = fit_step_time([{"log": log}])
    assert coef == pytest.approx([0.01, 2e-6, 3e-7])
    assert r2 == pytest.approx(1)


def test_poisson_arrivals_have_the_requested_rate():
    arrivals = poisson_arrivals(20_000, rate=8, seed=0)
    assert arrivals == sorted(arrivals)
    assert len(arrivals) / arrivals[-1] == pytest.approx(8, rel=0.03)


def test_interrupted_results_can_be_resumed(tmp_path):
    path = tmp_path / "runs.jsonl"
    path.write_text('{"a": 1}\n{"a": ')
    rows = read_rows(path)
    write_rows(path, rows)
    append_row(path, {"a": 2})
    assert read_rows(path) == [{"a": 1}, {"a": 2}]


def test_live_rates_need_the_static_runs():
    rows = [dict(part="fair", name="static 32", requests=256, seconds=32.0) for _ in runs.SEEDS]
    assert runs.static_capacity(rows) == 8
    with pytest.raises(SystemExit):
        runs.static_capacity(rows[1:])
