"""Synthetic requests and arrival times.

Token ids are random because their content doesn't change the cost of a forward pass, and
output lengths are fixed so that every configuration does the same work.
"""

from __future__ import annotations

import random

VOCAB = 50257
WARMUP_SEED = 999


def random_requests(n: int, seed: int, max_prompt: int = 512, shared_prefix: int = 0):
    rng = random.Random(seed)
    prefix = [rng.randrange(VOCAB) for _ in range(shared_prefix)]
    requests = []
    for _ in range(n):
        prompt = [rng.randrange(VOCAB) for _ in range(rng.randint(16, max_prompt))]
        requests.append((prefix + prompt, rng.randint(16, 256)))
    return requests


def requests_for(load: str, seed: int, n: int = 256):
    if load == "shared-prefix":
        # shorter prompts, to stay within GPT-2's 1,024 positions
        return random_requests(n, 100 + seed, max_prompt=384, shared_prefix=256)
    return random_requests(n, seed)


def poisson_arrivals(n: int, rate: float, seed: int) -> list[float]:
    rng = random.Random(10_000 + seed)
    t, arrivals = 0.0, []
    for _ in range(n):
        t += rng.expovariate(rate)
        arrivals.append(t)
    return arrivals
