import json
import random

import numpy as np
import pytest

from minivllm import suite
from minivllm.engine import Engine
from minivllm.model import random_gpt2


@pytest.fixture(scope="module")
def model():
    return random_gpt2()


def _requests(n, lo=10, hi=30, seed=0):
    rng = random.Random(seed)
    return [
        ([rng.randrange(64) for _ in range(rng.randint(lo, hi))], rng.randint(2, 12))
        for _ in range(n)
    ]


def test_static_batch_fills_every_slot_whatever_the_token_budget(model):
    reqs = _requests(16)
    kw = dict(num_blocks=400, block_size=4, max_seqs=8, max_tokens=40)
    fair = Engine(model, policy="static", **kw)
    capped = Engine(model, policy="static-capped", **kw)
    assert fair.generate(reqs) == capped.generate(reqs)
    assert fair.stats.batch_sizes[0] == 8
    assert capped.stats.batch_sizes[0] < 8  # the bug behind the first published baseline
    assert fair.stats.steps < capped.stats.steps


def test_static_admits_nothing_until_the_batch_is_done(model):
    e = Engine(model, num_blocks=400, block_size=4, max_seqs=4, policy="static")
    seqs = e.serve(_requests(12), [0.0] * 12)
    for i in range(4, 12, 4):
        assert min(s.start_time for s in seqs[i : i + 4]) >= max(
            s.finish_time for s in seqs[i - 4 : i]
        )


@pytest.mark.parametrize("policy", ["static", "continuous"])
def test_serve_gives_the_same_tokens_and_consistent_times(model, policy):
    reqs = _requests(10)
    kw = dict(num_blocks=400, block_size=4, max_seqs=4, policy=policy)
    seqs = Engine(model, **kw).serve(reqs, suite.poisson_arrivals(10, 50, 0))
    assert [s.out for s in seqs] == Engine(model, **kw).generate(reqs)
    for s in seqs:
        assert s.arrival <= s.start_time < s.first_token_time == s.token_times[0]
        assert s.token_times == sorted(s.token_times) and len(s.token_times) == s.max_new
        assert s.finish_time == s.token_times[-1]


def test_unknown_policy_and_bad_arrivals_are_rejected(model):
    with pytest.raises(ValueError):
        Engine(model, num_blocks=8, policy="statik")
    with pytest.raises(ValueError):
        Engine(model, num_blocks=8).serve(_requests(2), [1.0, 0.5])


def test_poisson_arrivals_have_the_requested_rate():
    a = suite.poisson_arrivals(20_000, 8, 0)
    assert a == sorted(a) and len(a) / a[-1] == pytest.approx(8, rel=0.03)


def test_fit_recovers_a_known_cost_model():
    rng = np.random.default_rng(0)
    log = [
        [1, int(n), int(c), 0.01 + 2e-6 * n + 3e-7 * c] for n, c in rng.integers(1, 9999, (50, 2))
    ]
    coef, r2, _ = suite.fit_step_time([{"log": log}])
    assert coef == pytest.approx([0.01, 2e-6, 3e-7]) and r2 == pytest.approx(1)


def test_measure_and_report_cover_every_part(model, monkeypatch):
    monkeypatch.setattr(suite, "requests_for", lambda load, seed, n=256: _requests(n, seed=seed))
    monkeypatch.setitem(suite.BASE, "block_size", 4)
    jobs = suite.plan(["fair", "live", "budget"])
    assert len({suite.key(j) for j in jobs}) == len(jobs)
    rows = [suite.measure(model, j, n=6, capacity=1000) for j in jobs if j["seed"] < 2]
    rows = json.loads(json.dumps(rows))
    vllm_rows = [
        dict(max_seqs=m, seed=s, gen_tok_per_s=1e6, vllm="test") for m in (32, 128) for s in (0, 1)
    ]
    text, post = suite.report(rows, vllm_rows)
    assert all(f"## {i}." in text for i in range(1, 6))
    want = {"speedup", "speedup_ci", "rate", "vllm_share 32", "vllm_share 128"}
    assert want | {"ttft_p99 static 32", "ttft_p99 continuous 32"} == set(post)
    assert all(np.isfinite(v) for v in post.values())
    speedup = [
        next(r["gen_tok_per_s"] for r in rows if suite.key(r) == ("fair", "continuous 32", s, None))
        / next(r["gen_tok_per_s"] for r in rows if suite.key(r) == ("fair", "static 32", s, None))
        for s in (0, 1)
    ]
    assert post["speedup"] == pytest.approx(np.mean(speedup))


def test_half_written_rows_are_skipped(tmp_path):
    p = tmp_path / "runs.jsonl"
    p.write_text('{"a": 1}\n{"a": ')
    assert suite.load(p) == [{"a": 1}]


def test_live_rates_need_the_static_runs_first():
    rows = [dict(part="fair", name="static 32", requests=256, seconds=32.0) for _ in suite.SEEDS]
    assert suite.static_capacity(rows) == 8
    with pytest.raises(SystemExit):
        suite.static_capacity(rows[1:])
