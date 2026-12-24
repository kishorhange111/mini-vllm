import pytest
import torch

from minivllm import Engine


def test_chunked_prefill_and_decode_match_a_plain_forward_pass(model):
    prompt = torch.randint(0, 64, (21,), generator=torch.Generator().manual_seed(0)).tolist()
    engine = Engine(model, num_blocks=8, block_size=4, max_tokens=7)
    out = engine.generate([(prompt, 5)])[0]
    logits = model.reference_logits(prompt + out)
    assert out == logits[len(prompt) - 1 : -1].argmax(-1).tolist()


@pytest.mark.parametrize(
    "options, preempts",
    [
        (dict(num_blocks=200, block_size=4), False),
        (dict(num_blocks=24, block_size=4, max_tokens=16), True),
        (dict(num_blocks=200, block_size=8, policy="static", max_seqs=6), False),
        (dict(num_blocks=60, block_size=4, prefix_caching=False), None),
    ],
    ids=["ample-memory", "tight-memory", "static", "no-prefix-cache"],
)
def test_output_equals_sequential_greedy_decoding(model, greedy, make_requests, options, preempts):
    requests = make_requests(20, seed=1, shared=9)
    engine = Engine(model, **options)
    assert engine.generate(requests) == [greedy(p, n) for p, n in requests]
    if preempts is not None:
        assert (engine.scheduler.preemptions > 0) == preempts
    assert not any(engine.alloc.ref)
    assert engine.alloc.num_free == engine.alloc.num_blocks


def test_shared_prompt_is_computed_once(model):
    shared = list(range(32))
    requests = [(shared + [40 + i], 3) for i in range(5)]
    options = dict(num_blocks=100, block_size=4, max_seqs=1)
    cached = Engine(model, **options)
    uncached = Engine(model, **options, prefix_caching=False)
    assert cached.generate(requests) == uncached.generate(requests)

    saved = 4 * len(shared)  # every request after the first
    assert cached.scheduler.prefix_hit_tokens == saved
    assert uncached.stats.computed_tokens - cached.stats.computed_tokens == saved


def test_continuous_batching_takes_fewer_steps_than_static(model):
    requests = [([1, 2, 3], 40)] + [([4, 5], 2)] * 15
    options = dict(num_blocks=200, block_size=4, max_seqs=4)
    continuous = Engine(model, **options)
    static = Engine(model, **options, policy="static")
    assert continuous.generate(requests) == static.generate(requests)
    assert len(continuous.stats.steps) < len(static.stats.steps)


def test_static_batch_fills_every_slot_whatever_the_token_budget(model, make_requests):
    requests = make_requests(16, prompt=(10, 30))
    options = dict(num_blocks=400, block_size=4, max_seqs=8, max_tokens=40)
    static = Engine(model, **options, policy="static")
    capped = Engine(model, **options, policy="static-capped")
    assert static.generate(requests) == capped.generate(requests)
    assert static.stats.batch_sizes[0] == 8
    assert capped.stats.batch_sizes[0] < 8


def test_static_batch_waits_for_the_previous_one(model, make_requests):
    engine = Engine(model, num_blocks=400, block_size=4, max_seqs=4, policy="static")
    seqs = engine.serve(make_requests(12), [0.0] * 12)
    for i in (4, 8):
        previous, batch = seqs[i - 4 : i], seqs[i : i + 4]
        assert min(s.start_time for s in batch) >= max(s.finish_time for s in previous)


@pytest.mark.parametrize("policy", ["static", "continuous"])
def test_live_serving_gives_the_same_tokens(model, make_requests, policy):
    requests = make_requests(10)
    options = dict(num_blocks=400, block_size=4, max_seqs=4, policy=policy)
    seqs = Engine(model, **options).serve(requests, [0.02 * i for i in range(10)])
    assert [s.out for s in seqs] == Engine(model, **options).generate(requests)
    for s in seqs:
        assert s.arrival <= s.start_time < s.first_token_time
        assert s.token_times == sorted(s.token_times)
        assert len(s.token_times) == s.max_new


def test_request_larger_than_the_pool_is_rejected(model):
    with pytest.raises(MemoryError):
        Engine(model, num_blocks=2, block_size=4).generate([(list(range(20)), 2)])


@pytest.mark.parametrize("api", ["generate", "serve"])
def test_oversized_request_rejects_whole_batch_before_admission(model, greedy, api):
    engine = Engine(model, num_blocks=2, block_size=4)
    prompt = list(range(6))
    requests = [([1], 1), (prompt, 4)]  # the second request needs 9 KV slots
    with pytest.raises(MemoryError, match="a single request does not fit in the KV pool"):
        if api == "generate":
            engine.generate(requests)
        else:
            engine.serve(requests, [0.0, 0.01])

    assert not engine.scheduler.has_work
    assert not engine.stats.steps
    assert engine.alloc.num_free == engine.alloc.num_blocks

    # The last output token needs no KV slot, so this request fits exactly.
    if api == "generate":
        output = engine.generate([(prompt, 3)])[0]
    else:
        output = engine.serve([(prompt, 3)], [0.0])[0].out
    assert output == greedy(prompt, 3)


def test_bad_arguments_are_rejected(model, make_requests):
    with pytest.raises(ValueError, match="statik"):
        Engine(model, num_blocks=8, policy="statik")
    with pytest.raises(ValueError, match="arrival"):
        Engine(model, num_blocks=8).serve(make_requests(2), [1.0, 0.5])
