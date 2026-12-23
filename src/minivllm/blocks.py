"""Paged KV-cache memory with prefix caching (Kwon et al. 2023, "PagedAttention").

The pool is divided into blocks of ``block_size`` token slots. A sequence holds a table of
block ids, so its cache can be scattered and grows one block at a time.

A full block is identified by the hash of its tokens chained with its parent block's hash.
A prompt that starts with the same full blocks reuses them. Released blocks stay cached
until their memory is needed, and are then evicted least recently used first.
"""

from __future__ import annotations

from collections import OrderedDict


def block_hash(parent: int | None, tokens: tuple[int, ...]) -> int:
    return hash((parent, tokens))


class BlockAllocator:
    def __init__(self, num_blocks: int, block_size: int, prefix_caching: bool = True):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.prefix_caching = prefix_caching
        self.ref = [0] * num_blocks
        self.free = list(range(num_blocks - 1, -1, -1))  # blocks with no cached content
        self.cached: dict[int, int] = {}  # hash -> block
        self.hash_of: dict[int, int] = {}  # block -> hash
        self.evictable: OrderedDict[int, None] = OrderedDict()  # cached, unreferenced, LRU first

    @property
    def num_free(self) -> int:
        return len(self.free) + len(self.evictable)

    def allocate(self) -> int:
        if self.free:
            block = self.free.pop()
        elif self.evictable:
            block, _ = self.evictable.popitem(last=False)
            del self.cached[self.hash_of.pop(block)]
        else:
            raise MemoryError("out of KV blocks")
        self.ref[block] = 1
        return block

    def release(self, block: int):
        self.ref[block] -= 1
        if self.ref[block] > 0:
            return
        if block in self.hash_of:
            self.evictable[block] = None
        else:
            self.free.append(block)

    def lookup(self, h: int) -> int | None:
        """Take a reference to the cached block with this hash, if there is one."""
        block = self.cached.get(h)
        if block is None:
            return None
        if self.ref[block] == 0:
            del self.evictable[block]
        self.ref[block] += 1
        return block

    def register(self, block: int, h: int):
        """Make a full block available to later prompts."""
        if self.prefix_caching and h not in self.cached:
            self.cached[h] = block
            self.hash_of[block] = h
