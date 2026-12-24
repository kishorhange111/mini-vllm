import json
from pathlib import Path

import numpy as np
import pytest
import torch
from conftest import VOCAB, random_gpt2

from minivllm.benchmarks import followups, long_prompts
from minivllm.benchmarks.harness import stretch_positions
from minivllm.benchmarks.storage import read_rows

RESULTS = Path(__file__).parents[1] / "results"


@pytest.mark.parametrize(
    "module, folder", [(long_prompts, "long-prompts-T4"), (followups, "followups-T4")]
)
def test_published_summary_matches_the_raw_data(module, folder):
    rows = read_rows(RESULTS / folder / "runs.jsonl")
    assert sorted(map(str, map(module.key, rows))) == sorted(map(str, module.jobs()))
    assert module.build_report(rows) == (RESULTS / folder / "summary.md").read_text("utf-8")


def run_all(module, model, n):
    rows = []
    for job in module.jobs():
        row = module.measure(model, job, rows, n=n) | {"device": "test"}
        rows.append(json.loads(json.dumps(row)))
    assert [module.key(r) for r in rows] == module.jobs()
    assert "nan" not in module.build_report(rows)
    return rows


def test_long_prompt_runs(monkeypatch):
    monkeypatch.setattr(long_prompts, "VOCAB", VOCAB)
    monkeypatch.setattr(long_prompts, "LENGTHS", (300,))
    monkeypatch.setattr(long_prompts, "SEEDS", (0,))
    monkeypatch.setattr(long_prompts, "OPTIONS", dict(max_seqs=4, num_blocks=300, block_size=8))
    model = random_gpt2()
    stretch_positions(model, 600)
    for row in run_all(long_prompts, model, n=5):
        assert max(new for _, new, *_ in row["log"]) <= (row["budget"] or 2048)


def test_followup_runs(monkeypatch, make_requests):
    monkeypatch.setattr(followups, "VOCAB", VOCAB)
    monkeypatch.setattr(followups, "SEEDS", (0, 1))
    monkeypatch.setattr(followups, "LONGEST_OUTPUT", 200)
    prefixed = lambda load, seed, n: make_requests(n, seed, shared=40)
    monkeypatch.setattr(followups, "requests_for", prefixed)
    model = random_gpt2(n_layer=1)
    stretch_positions(model, 800)
    rows = run_all(followups, model, n=3)
    tokens = {r["config"]: r["computed_tokens"] for r in rows if r["case"] == 0.75}
    assert tokens["cache on"] < tokens["cache off"]


def test_only_the_long_prompts_change_with_the_length():
    a, b = (long_prompts.mixed_requests(50, 0, length) for length in (512, 4096))
    assert [out for _, out in a] == [out for _, out in b]
    pairs = [(len(x), len(y)) for (x, _), (y, _) in zip(a, b, strict=True)]
    assert pairs.count((512, 4096)) == 10
    assert all(x == y <= 128 for x, y in pairs if x != 512)


def test_output_lengths_vary_but_not_the_prompts_or_the_mean():
    loads = [followups.requests_with(outputs, 2000, 0) for outputs in followups.OUTPUTS]
    prompts = [[prompt for prompt, _ in load] for load in loads]
    assert prompts[0] == prompts[1] == prompts[2]
    for load in loads:
        assert np.mean([out for _, out in load]) == pytest.approx(136, abs=10)


def test_stretched_positions_repeat_from_the_start():
    model = random_gpt2(positions=8)
    before = model.wpe.clone()
    stretch_positions(model, 20)
    assert torch.equal(model.wpe, before.repeat(3, 1))
