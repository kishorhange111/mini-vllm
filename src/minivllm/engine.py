"""The serving loop: schedule, run the model, hand out the new tokens."""

from __future__ import annotations

import time
from collections import deque
from dataclasses import dataclass, field

import torch

from .blocks import BlockAllocator
from .model import Batch, PagedGPT2
from .scheduler import Plan, Scheduler, Sequence

Request = tuple[list[int], int]  # prompt, number of tokens to generate


@dataclass
class Stats:
    # one (sequences, new tokens, context tokens, model seconds) row per step
    steps: list[tuple[int, int, int, float]] = field(default_factory=list)
    # total wall time by phase; "model" includes waiting for the GPU
    seconds: dict[str, float] = field(
        default_factory=lambda: dict(schedule=0.0, batch=0.0, model=0.0, update=0.0)
    )

    @property
    def batch_sizes(self) -> list[int]:
        return [seqs for seqs, *_ in self.steps]

    @property
    def computed_tokens(self) -> int:
        return sum(new for _, new, *_ in self.steps)


class Engine:
    def __init__(
        self,
        model: PagedGPT2,
        num_blocks: int,
        block_size: int = 16,
        max_seqs: int = 64,
        max_tokens: int = 2048,
        policy: str = "continuous",
        prefix_caching: bool = True,
    ):
        self.model = model
        self.alloc = BlockAllocator(num_blocks, block_size, prefix_caching)
        self.scheduler = Scheduler(self.alloc, max_seqs, max_tokens, policy)
        self.stats = Stats()
        model.allocate_pool(num_blocks, block_size)

    def _validate_capacity(self, requests: list[Request]):
        capacity = self.alloc.num_blocks * self.alloc.block_size
        for prompt, max_new in requests:
            # The last generated token is returned without being fed back into the model.
            if len(prompt) + max(0, max_new - 1) > capacity:
                raise MemoryError("a single request does not fit in the KV pool")

    def generate(self, requests: list[Request]) -> list[list[int]]:
        """Greedy completions for requests that are all waiting at the start."""
        self._validate_capacity(requests)
        seqs = [Sequence(list(prompt), n) for prompt, n in requests]
        self.scheduler.waiting.extend(seqs)
        while self.scheduler.has_work:
            self.step()
        return [s.out for s in seqs]

    def serve(self, requests: list[Request], arrivals: list[float]) -> list[Sequence]:
        """Live traffic: request i joins the queue ``arrivals[i]`` seconds after the start."""
        if len(arrivals) != len(requests) or list(arrivals) != sorted(arrivals):
            raise ValueError("need one arrival time per request, in order")
        self._validate_capacity(requests)
        start = time.perf_counter()
        seqs = [
            Sequence(list(prompt), n, arrival=start + t)
            for (prompt, n), t in zip(requests, arrivals, strict=True)
        ]
        upcoming = deque(seqs)
        while upcoming or self.scheduler.has_work:
            while upcoming and upcoming[0].arrival <= time.perf_counter():
                self.scheduler.waiting.append(upcoming.popleft())
            if self.scheduler.has_work:
                self.step()
            else:
                time.sleep(max(0.0, upcoming[0].arrival - time.perf_counter()))
        return seqs

    def step(self):
        start = time.perf_counter()
        plan = self.scheduler.schedule()
        if not plan:
            if self.scheduler.waiting:
                raise MemoryError("a single request does not fit in the KV pool")
            return
        scheduled = time.perf_counter()
        batch = build_batch(plan, self.alloc.block_size, self.model.device)
        built = time.perf_counter()
        next_tokens = self.model.forward(batch).argmax(-1).tolist()  # waits for the GPU
        now = time.perf_counter()

        for (seq, n), token in zip(plan, next_tokens, strict=True):
            if seq.start_time is None:
                seq.start_time = start
            self.scheduler.advance(seq, n)
            if seq.n_pending > 0:  # more of the prompt to compute, so no new token yet
                continue
            seq.out.append(token)
            seq.token_times.append(now)
            if seq.done:
                self.scheduler.finish(seq)

        new_tokens = len(batch.tokens)
        self.stats.steps.append((len(plan), new_tokens, sum(batch.ctx_ends), now - built))
        seconds = self.stats.seconds
        seconds["schedule"] += scheduled - start
        seconds["batch"] += built - scheduled
        seconds["model"] += now - built
        seconds["update"] += time.perf_counter() - now


def build_batch(plan: Plan, block_size: int, device) -> Batch:
    """Flatten the new tokens of every planned sequence and find their KV pool slots."""
    tokens, positions, seq_starts, ctx_ends = [], [], [0], []
    for seq, n in plan:
        end = seq.n_cached + n
        tokens += seq.tokens[seq.n_cached : end]
        positions += range(seq.n_cached, end)
        seq_starts.append(seq_starts[-1] + n)
        ctx_ends.append(end)

    width = max(len(seq.table) for seq, _ in plan)
    tables = torch.tensor([seq.table + [0] * (width - len(seq.table)) for seq, _ in plan])
    context = torch.arange(max(ctx_ends))
    ctx_slots = tables[:, context // block_size] * block_size + context % block_size

    positions = torch.tensor(positions)
    owner = torch.repeat_interleave(torch.arange(len(plan)), torch.tensor([n for _, n in plan]))
    slots = tables[owner, positions // block_size] * block_size + positions % block_size
    return Batch(
        tokens=torch.tensor(tokens, device=device),
        positions=positions.to(device),
        slots=slots.to(device),
        seq_starts=seq_starts,
        ctx_slots=ctx_slots.to(device),
        ctx_ends=ctx_ends,
    )
