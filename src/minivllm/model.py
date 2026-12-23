"""GPT-2 with its KV cache in a paged pool, run on a ragged batch.

One forward pass takes any mix of prompt chunks and single decode tokens. The new tokens of
all sequences are flattened into one ``(N, d)`` matrix, so each projection and MLP is a single
matmul over the whole batch. Only attention is per sequence: contexts are gathered through the
block tables into a padded tensor and masked.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

LAYER_PARAMS = [
    f"{module}.{kind}"
    for module in ("ln_1", "attn.c_attn", "attn.c_proj", "ln_2", "mlp.c_fc", "mlp.c_proj")
    for kind in ("weight", "bias")
]


@dataclass
class Batch:
    """The N new tokens of S sequences, and where their KV cache lives in the pool."""

    tokens: torch.Tensor  # (N,)
    positions: torch.Tensor  # (N,)
    slots: torch.Tensor  # (N,) pool slot each new token's K and V are written to
    seq_starts: list[int]  # S + 1 offsets of each sequence within the N tokens
    ctx_slots: torch.Tensor  # (S, longest context) pool slots of cached and new tokens
    ctx_ends: list[int]  # S context lengths; the rest of each ctx_slots row is padding


@dataclass
class QueryGroup:
    """Sequences attended together, with their new tokens padded to a rectangle."""

    tokens: torch.Tensor  # indices into the batch's N tokens
    rows: torch.Tensor  # sequence and column of each of those tokens in the rectangle
    cols: torch.Tensor
    width: int
    ctx_slots: torch.Tensor
    mask: torch.Tensor


class PagedGPT2:
    def __init__(self, params: dict, n_layer: int, n_head: int, eps: float = 1e-5):
        self.n_layer, self.n_head, self.eps = n_layer, n_head, eps
        self.wte = params["transformer.wte.weight"]
        self.wpe = params["transformer.wpe.weight"]
        self.ln_f = params["transformer.ln_f.weight"], params["transformer.ln_f.bias"]
        self.layers = [
            {name: params[f"transformer.h.{i}.{name}"] for name in LAYER_PARAMS}
            for i in range(n_layer)
        ]
        self.d = self.wte.shape[1]
        self.d_head = self.d // n_head
        self.device, self.dtype = self.wte.device, self.wte.dtype
        self.k_pool = self.v_pool = None

    @classmethod
    def from_pretrained(cls, name: str, device="cuda", dtype=torch.float16):
        from transformers import GPT2LMHeadModel

        hf = GPT2LMHeadModel.from_pretrained(name).to(device=device, dtype=dtype)
        params = {k: v.detach() for k, v in hf.state_dict().items()}
        return cls(params, hf.config.n_layer, hf.config.n_head, hf.config.layer_norm_epsilon)

    def allocate_pool(self, num_blocks: int, block_size: int):
        shape = (self.n_layer, num_blocks * block_size, self.n_head, self.d_head)
        self.k_pool = torch.zeros(shape, device=self.device, dtype=self.dtype)
        self.v_pool = torch.zeros(shape, device=self.device, dtype=self.dtype)

    @torch.no_grad()
    def forward(self, batch: Batch) -> torch.Tensor:
        """Logits (S, vocab) at the last new token of each sequence."""
        starts = torch.tensor(batch.seq_starts, device=self.device)
        groups = self._group_queries(batch, starts)
        x = self.wte[batch.tokens] + self.wpe[batch.positions]
        for i, layer in enumerate(self.layers):
            q, k, v = self._qkv(layer, x)
            self.k_pool[i, batch.slots] = k
            self.v_pool[i, batch.slots] = v
            y = self._paged_attention(i, q, groups)
            x = x + self._linear(layer, "attn.c_proj", y.reshape(-1, self.d))
            x = x + self._mlp(layer, x)
        return self._logits(x[starts[1:] - 1])

    @torch.no_grad()
    def reference_logits(self, tokens: list[int]) -> torch.Tensor:
        """Logits at every position from a plain causal pass, without the KV pool."""
        x = self.wte[torch.tensor(tokens, device=self.device)] + self.wpe[: len(tokens)]
        for layer in self.layers:
            q, k, v = (t.transpose(0, 1) for t in self._qkv(layer, x))
            y = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(0, 1)
            x = x + self._linear(layer, "attn.c_proj", y.reshape(-1, self.d))
            x = x + self._mlp(layer, x)
        return self._logits(x)

    def _group_queries(self, batch: Batch, starts: torch.Tensor) -> list[QueryGroup]:
        """Separate decode tokens from prompt chunks, so that one long chunk doesn't pad
        every decode query to its length."""
        n_new = torch.diff(starts)
        ctx_ends = torch.tensor(batch.ctx_ends, device=self.device)
        groups = []
        for selected in (n_new == 1, n_new > 1):
            seqs = selected.nonzero()[:, 0]
            if len(seqs) == 0:
                continue
            counts, ends = n_new[seqs], ctx_ends[seqs]
            rows = torch.repeat_interleave(torch.arange(len(seqs), device=self.device), counts)
            group_starts = torch.cumsum(counts, 0) - counts
            cols = torch.arange(len(rows), device=self.device) - group_starts[rows]
            tokens = starts[seqs][rows] + cols
            width = int(counts.max())

            query_pos = torch.zeros(len(seqs), width, dtype=torch.long, device=self.device)
            query_pos[rows, cols] = batch.positions[tokens]
            ctx_slots = batch.ctx_slots[seqs][:, : int(ends.max())]
            key_pos = torch.arange(ctx_slots.shape[1], device=self.device)
            mask = (key_pos <= query_pos[:, :, None]) & (key_pos < ends[:, None, None])
            groups.append(QueryGroup(tokens, rows, cols, width, ctx_slots, mask[:, None]))
        return groups

    def _paged_attention(self, i: int, q: torch.Tensor, groups: list[QueryGroup]):
        y = torch.empty_like(q)
        for g in groups:
            padded = q.new_zeros(int(g.rows.max()) + 1, g.width, self.n_head, self.d_head)
            padded[g.rows, g.cols] = q[g.tokens]
            k = self.k_pool[i][g.ctx_slots].transpose(1, 2)
            v = self.v_pool[i][g.ctx_slots].transpose(1, 2)
            out = F.scaled_dot_product_attention(padded.transpose(1, 2), k, v, attn_mask=g.mask)
            y[g.tokens] = out.transpose(1, 2)[g.rows, g.cols]
        return y

    def _qkv(self, layer: dict, x: torch.Tensor):
        h = self._linear(layer, "attn.c_attn", self._norm(x, *self._params(layer, "ln_1")))
        return (t.view(-1, self.n_head, self.d_head) for t in h.split(self.d, -1))

    def _mlp(self, layer: dict, x: torch.Tensor):
        h = self._linear(layer, "mlp.c_fc", self._norm(x, *self._params(layer, "ln_2")))
        return self._linear(layer, "mlp.c_proj", F.gelu(h, approximate="tanh"))

    def _logits(self, x: torch.Tensor):
        return (self._norm(x, *self.ln_f) @ self.wte.t()).float()

    def _norm(self, x, weight, bias):
        return F.layer_norm(x, (self.d,), weight, bias, self.eps)

    def _linear(self, layer: dict, name: str, x: torch.Tensor):
        weight, bias = self._params(layer, name)
        return x @ weight + bias

    @staticmethod
    def _params(layer: dict, name: str):
        return layer[f"{name}.weight"], layer[f"{name}.bias"]
