import random

import pytest
import torch

from minivllm.model import PagedGPT2

VOCAB = 64


def random_gpt2(n_layer=2, n_head=4, d=32, positions=256) -> PagedGPT2:
    """A tiny GPT-2 with random weights, in float64 so that rounding can't change a token."""
    rng = torch.Generator().manual_seed(0)

    def normal(*shape, std=0.2):
        return torch.randn(*shape, generator=rng, dtype=torch.float64) * std

    params = {
        "transformer.wte.weight": normal(VOCAB, d, std=1.0),
        "transformer.wpe.weight": normal(positions, d),
        "transformer.ln_f.weight": 1 + normal(d),
        "transformer.ln_f.bias": normal(d),
    }
    for i in range(n_layer):
        layer = {
            "ln_1.weight": 1 + normal(d),
            "ln_1.bias": normal(d),
            "attn.c_attn.weight": normal(d, 3 * d),
            "attn.c_attn.bias": normal(3 * d),
            "attn.c_proj.weight": normal(d, d),
            "attn.c_proj.bias": normal(d),
            "ln_2.weight": 1 + normal(d),
            "ln_2.bias": normal(d),
            "mlp.c_fc.weight": normal(d, 4 * d),
            "mlp.c_fc.bias": normal(4 * d),
            "mlp.c_proj.weight": normal(4 * d, d),
            "mlp.c_proj.bias": normal(d),
        }
        params |= {f"transformer.h.{i}.{name}": value for name, value in layer.items()}
    return PagedGPT2(params, n_layer, n_head)


@pytest.fixture(scope="session")
def model():
    return random_gpt2()


@pytest.fixture(scope="session")
def greedy(model):
    """Sequential greedy decoding without a cache: what the engine must reproduce."""

    def generate(prompt, n):
        tokens = list(prompt)
        for _ in range(n):
            tokens.append(int(model.reference_logits(tokens)[-1].argmax()))
        return tokens[len(prompt) :]

    return generate


@pytest.fixture
def make_requests():
    def make(n, seed=0, prompt=(1, 30), output=(1, 25), shared=0):
        rng = random.Random(seed)
        prefix = [rng.randrange(VOCAB) for _ in range(shared)]
        return [
            (
                prefix + [rng.randrange(VOCAB) for _ in range(rng.randint(*prompt))],
                rng.randint(*output),
            )
            for _ in range(n)
        ]

    return make
