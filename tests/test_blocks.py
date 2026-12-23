import pytest

from minivllm.blocks import BlockAllocator, block_hash


def test_cached_blocks_are_reused_and_evicted_last():
    alloc = BlockAllocator(num_blocks=3, block_size=4)
    cached, other = alloc.allocate(), alloc.allocate()
    h = block_hash(None, (1, 2, 3, 4))
    alloc.register(cached, h)

    alloc.release(cached)
    assert alloc.num_free == 2
    assert alloc.lookup(h) == cached
    assert alloc.ref[cached] == 1

    alloc.release(cached)
    alloc.release(other)
    assert {alloc.allocate(), alloc.allocate()} == {0, 1, 2} - {cached}
    assert alloc.allocate() == cached  # evicted only now that nothing else is free
    assert alloc.lookup(h) is None
    with pytest.raises(MemoryError):
        alloc.allocate()


def test_evicts_least_recently_used_first():
    alloc = BlockAllocator(num_blocks=3, block_size=1)
    blocks = [alloc.allocate() for _ in range(3)]
    for token, block in enumerate(blocks):
        alloc.register(block, block_hash(None, (token,)))
    for i in (1, 0, 2):
        alloc.release(blocks[i])
    assert [alloc.allocate() for _ in range(3)] == [blocks[1], blocks[0], blocks[2]]
