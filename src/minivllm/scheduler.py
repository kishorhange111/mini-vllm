"""Decides which sequences run in each step, and how many tokens each one computes.

Prefill and decode are not separate phases: a sequence always needs its tokens that are not
in the KV cache yet, which is a prompt chunk at first and one token afterwards. A token
budget per step keeps long prompts from stalling sequences that are already streaming
(Sarathi, vLLM V1).

Running sequences are served first, oldest first. When memory runs out, the newest one is
preempted: its blocks are released and it is recomputed later, often from the prefix cache.
Waiting sequences are then admitted in arrival order.

Policies:
    continuous     admit whenever there is a free slot
    static         admit a full batch only once the previous batch has finished
    static-capped  static, but the token budget also limits the batch. This was the first
                   published baseline; it starts batches far below ``max_seqs`` and is kept
                   only to reproduce those numbers.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from itertools import islice

from .blocks import BlockAllocator, block_hash

POLICIES = ("continuous", "static", "static-capped")


@dataclass(eq=False)
class Sequence:
    prompt: list[int]
    max_new: int
    arrival: float = 0.0
    out: list[int] = field(default_factory=list)
    start_time: float | None = None
    token_times: list[float] = field(default_factory=list)
    # KV cache state: block table, hashes of its full blocks, and tokens already computed
    table: list[int] = field(default_factory=list)
    hashes: list[int] = field(default_factory=list)
    n_cached: int = 0

    @property
    def tokens(self) -> list[int]:
        return self.prompt + self.out

    @property
    def n_pending(self) -> int:
        return len(self.prompt) + len(self.out) - self.n_cached

    @property
    def done(self) -> bool:
        return len(self.out) >= self.max_new

    @property
    def first_token_time(self) -> float:
        return self.token_times[0]

    @property
    def finish_time(self) -> float:
        return self.token_times[-1]


Plan = list[tuple[Sequence, int]]  # sequences to run and the tokens to compute for each


class Scheduler:
    def __init__(self, alloc: BlockAllocator, max_seqs: int, max_tokens: int, policy: str):
        if policy not in POLICIES:
            raise ValueError(f"unknown policy {policy!r}, expected one of {POLICIES}")
        self.alloc = alloc
        self.max_seqs = max_seqs
        self.max_tokens = max_tokens
        self.policy = policy
        self.waiting: deque[Sequence] = deque()
        self.running: list[Sequence] = []
        self.preemptions = 0
        self.prefix_hit_tokens = 0

    @property
    def has_work(self) -> bool:
        return bool(self.waiting or self.running)

    def schedule(self) -> Plan:
        plan = self._continue_running()
        return plan + self._admit(self.max_tokens - sum(n for _, n in plan))

    def advance(self, seq: Sequence, n: int):
        """Record that ``n`` more tokens of ``seq`` are in the KV cache."""
        seq.n_cached += n
        size = self.alloc.block_size
        for i in range(len(seq.hashes), seq.n_cached // size):
            parent = seq.hashes[-1] if seq.hashes else None
            h = block_hash(parent, tuple(seq.tokens[i * size : (i + 1) * size]))
            self.alloc.register(seq.table[i], h)
            seq.hashes.append(h)

    def finish(self, seq: Sequence):
        self._release(seq)
        self.running.remove(seq)

    def _continue_running(self) -> Plan:
        plan, budget = [], self.max_tokens
        while len(plan) < len(self.running) and budget > 0:
            seq = self.running[len(plan)]
            n = min(seq.n_pending, budget)
            if self._reserve(seq, n):
                plan.append((seq, n))
                budget -= n
            else:
                self._preempt_newest()  # possibly seq itself, which ends the loop
        return plan

    def _admit(self, budget: int) -> Plan:
        if self.policy != "continuous" and self.running:
            return []
        if self.policy == "static":
            budget = sum(s.n_pending for s in islice(self.waiting, self.max_seqs))
        plan = []
        while self.waiting and budget > 0 and len(self.running) < self.max_seqs:
            seq = self.waiting[0]
            self._reuse_prefix(seq)
            n = min(seq.n_pending, budget)
            split = n < seq.n_pending
            if (self.policy == "static-capped" and split and plan) or not self._reserve(seq, n):
                self._release(seq)
                break
            self.running.append(self.waiting.popleft())
            self.prefix_hit_tokens += seq.n_cached
            plan.append((seq, n))
            budget -= n
        return plan

    def _reserve(self, seq: Sequence, n: int) -> bool:
        """Allocate the blocks ``n`` more tokens need, or nothing if they don't all fit."""
        blocks = -(-(seq.n_cached + n) // self.alloc.block_size)
        missing = blocks - len(seq.table)
        if missing > self.alloc.num_free:
            return False
        seq.table += [self.alloc.allocate() for _ in range(missing)]
        return True

    def _release(self, seq: Sequence):
        for block in seq.table:
            self.alloc.release(block)
        seq.table, seq.hashes, seq.n_cached = [], [], 0

    def _preempt_newest(self):
        seq = self.running.pop()
        self._release(seq)
        self.waiting.appendleft(seq)
        self.preemptions += 1

    def _reuse_prefix(self, seq: Sequence):
        tokens, size, parent = seq.tokens, self.alloc.block_size, None
        # the last token is always computed, because its logits give the next one
        for i in range((len(tokens) - 1) // size):
            parent = block_hash(parent, tuple(tokens[i * size : (i + 1) * size]))
            block = self.alloc.lookup(parent)
            if block is None:
                break
            seq.table.append(block)
            seq.hashes.append(parent)
        seq.n_cached = len(seq.table) * size
