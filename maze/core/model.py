"""Plain-torch decoder-only GPT that reproduces the jirpy TransformerLens
architecture EXACTLY (see `maze/core/tl_bridge.py` for weight conversion).

Why: TransformerLens' forward pass is written for introspection, not speed --
per-head einops rearranges, an explicit (batch, head, pos, pos) attention-score
tensor, a hook point on every intermediate. This module is the same maths with
`F.scaled_dot_product_attention` and fused `nn.Linear`s so `torch.compile` and
the flash/mem-efficient kernels can be used for training. All analysis still
happens on the TL side: convert with `tl_bridge.load_as_tl`.

Architecture (read off a real ZanjHookedTransformer, not assumed -- see
`MazeGPTConfig.from_tl_cfg`, which refuses configs whose features are not
implemented here):

  embed        W_E[tokens]                       (no post-embedding LN)
  pos_embed    learned absolute, W_pos           (masked, see below)
  block        pre-LN:  x += attn(ln1(x)); x += mlp(ln2(x))
  ln1/ln2      LayerNorm (biased variance, eps inside the sqrt), eps 1e-5
  attn         fused QKV + out proj, both WITH bias; scores / cfg.attn_scale
               (= sqrt(d_head)); causal
  mlp          d_mlp = 4 * d_model, biases on both layers,
               act_fn "gelu" == exact erf `F.gelu` (TL maps "gelu" -> F.gelu;
               "gelu_new" is the tanh approximation and is a *different* key)
  ln_final     LayerNorm
  unembed      untied W_U + b_U

Right-padding semantics
-----------------------
TL builds an additive mask `causal & attention_mask[key]` and sets everything
else to -inf, i.e. padded KEY positions are masked out for every query. Padded
QUERY rows are *not* fully masked (they still see the real keys at j <= i), so
they produce finite garbage that the loss mask throws away. TL also zeroes the
positional embedding at padded positions and uses `cumsum(mask) - 1` position
ids (identical to `arange` for right padding).

`padding_mode="exact"` (default) reproduces all of that, including the padded
rows. `padding_mode="right"` skips the key mask and uses `is_causal=True`
instead: for RIGHT-padded batches every real query position i < len only
attends to keys j <= i < len, which are all real, so the logits at every real
position are bit-for-bit the same -- only the (ignored) padded rows differ.
That is the fast path for training, where the loss mask
`attn[:, :-1] & attn[:, 1:]` only ever touches real query rows.

Rotary positions (`positional_embedding_type` "rope1d" / "rope2d" / "rope2d-seq")
--------------------------------------------------------------------------------
Everything above describes the "standard" model, which is still the default and
is unchanged.  The rotary types REPLACE the learned absolute table: there is
no `pos_embed`, nothing positional is added to the residual stream, and instead
every attention layer rotates its queries and keys (never the values) before the
dot product, RoPE style.  Each head's d_head dimensions are d_head / 2 pairs;
pair i of a token is turned by the angle `coordinate * frequency_i`, so the
score between a query and a key depends on the DIFFERENCE of their coordinates.

  rope1d       ordinary RoPE (Su et al. 2021): the coordinate is the token's index
               in the sequence, and every pair of a head turns with it.  The model
               knows nothing about maze cells beyond the token embedding, so it
               needs no token coordinates (nothing to hand over, no `tok_rc`).
  rope2d       the coordinate is the token's maze cell (row, col): the first half
               of a head's pairs turn with the row, the second half with the
               column.  Tokens that name no cell (<ADJLIST_START>, <-->, ;,
               <PATH_START>, ...) are not turned at all, i.e. they sit at
               (0, 0).  NOTHING tells the model where a token is in the
               sequence, apart from what causal attention lets it work out.
  rope2d-seq   the same, on half of a head's pairs (a quarter row, a quarter
               column); the other half turn with the token's index in the
               sequence, as in ordinary 1D RoPE.

Frequencies: `base ** (-i / n)` for the n pairs of an axis, with
`rope_grid_base` (100: grids are a handful of cells wide) for rows and columns
and `rope_seq_base` (10000) for the sequence index.

For the two 2D types, which token names which cell comes from the tokenizer, not
from the model, so it has to be handed over once (`set_token_coords`, or
`with_positional`, which train.py uses); it is stored in the state dict
(`tok_rc`), so a checkpoint carries it.  The forward pass refuses to run before
it is set.

TransformerLens has no 2D rotary model.  rope1d computes exactly what TL's own
"rotary" does with rotary_adjacent_pairs=True and rotary_base=10000
(test_rope.py checks it), but this repo has no conversion to it yet: it would
have to go through maze-transformer's config, which does not pass those fields
on.  So for now NO rotary MazeGPT can be converted to TL or saved as .zanj
(`tl_bridge` raises), and the TL analysis stack does not apply to one.  Code that
builds the forward pass by hand must use `resid_in()` and `rotary()` /
`apply_rotary()` (see `maze/paper/curves/eval_ckpts.py::greedy_kv`); reading
`model.pos_embed` on a rotary model raises.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, fields
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

PADDING_MODES = ("exact", "right")
POS_TYPES = ("standard", "rope1d", "rope2d", "rope2d-seq")   # learned absolute table | rotary, see the module docstring
ROPE_TYPES = ("rope1d", "rope2d", "rope2d-seq")
ROPE_CELL_TYPES = ("rope2d", "rope2d-seq")                  # the rotary types that turn by the token's maze cell


def _gelu_new(x: torch.Tensor) -> torch.Tensor:
    """TL's `gelu_new` (the tanh approximation), kept for completeness."""
    return (
        0.5
        * x
        * (
            1.0
            + torch.tanh(
                math.sqrt(2.0 / math.pi) * (x + 0.044715 * torch.pow(x, 3.0))
            )
        )
    )


# TL's ActivationFunctionFactory maps these names to exactly these callables.
ACT_FNS = {
    "gelu": F.gelu,  # exact erf gelu -- NOT gelu_new
    "gelu_new": _gelu_new,
    "gelu_pytorch_tanh": lambda x: F.gelu(x, approximate="tanh"),
    "relu": F.relu,
    "silu": F.silu,
}


@dataclass
class MazeGPTConfig:
    """The subset of HookedTransformerConfig this model implements."""

    d_model: int = 256
    d_head: int = 16
    n_heads: int = 16
    n_layers: int = 12
    d_mlp: int = 1024
    d_vocab: int = 47
    d_vocab_out: int = 47
    n_ctx: int = 512
    act_fn: str = "gelu"
    eps: float = 1e-5
    attn_scale: float = 4.0
    use_attn_scale: bool = True
    normalization_type: str = "LN"
    positional_embedding_type: str = "standard"   # one of POS_TYPES
    rope_grid_base: float = 100.0      # rope2d / rope2d-seq: frequency base of the row / column pairs
    rope_seq_base: float = 10000.0     # rope1d / rope2d-seq: frequency base of the sequence-index pairs

    def __post_init__(self):
        assert self.act_fn in ACT_FNS, f"unsupported act_fn: {self.act_fn}"
        assert self.normalization_type == "LN"
        assert self.positional_embedding_type in POS_TYPES, (
            f"unknown positional_embedding_type {self.positional_embedding_type!r}; pick one of {POS_TYPES}"
        )
        if self.uses_rope:
            need = {"rope1d": 1, "rope2d": 2, "rope2d-seq": 4}[self.positional_embedding_type]
            assert self.d_head % 2 == 0 and self.d_head // 2 >= need, (
                f"{self.positional_embedding_type} needs an even d_head of at least {2 * need}, got {self.d_head}"
            )
            assert self.rope_grid_base > 1.0 and self.rope_seq_base > 1.0
        assert self.d_model == self.n_heads * self.d_head, (
            "this model assumes d_model == n_heads * d_head (fused qkv/out proj "
            f"still works otherwise, but TL's W_O layout does not): "
            f"{self.d_model} != {self.n_heads} * {self.d_head}"
        )

    @property
    def uses_rope(self) -> bool:
        return self.positional_embedding_type in ROPE_TYPES

    @property
    def rope_uses_cells(self) -> bool:
        """Does the rotation depend on the maze cell a token names (and so on the tokenizer)?"""
        return self.positional_embedding_type in ROPE_CELL_TYPES

    def rope_pairs(self) -> tuple[int, int, int]:
        """(row, column, sequence-index) pairs per head; they add up to d_head // 2."""
        n = self.d_head // 2
        n_seq = {"rope1d": n, "rope2d-seq": n // 2}.get(self.positional_embedding_type, 0)
        n_row = (n - n_seq) // 2
        return n_row, n - n_seq - n_row, n_seq

    @classmethod
    def from_tl_cfg(cls, cfg) -> "MazeGPTConfig":
        """Build from a HookedTransformerConfig, refusing anything unsupported.

        Every check below corresponds to a branch in TL's forward pass that this
        module does not implement; failing loudly is the point.
        """
        unsupported = {
            "attn_only": False,
            "parallel_attn_mlp": False,
            "gated_mlp": False,
            "num_experts": None,
            "final_rms": False,
            "use_normalization_before_and_after": False,
            "post_embedding_ln": False,
            "attention_dir": "causal",
            "attn_types": None,
            "use_local_attn": False,
            "window_size": None,
            "scale_attn_by_inverse_layer_idx": False,
            "use_qk_norm": False,
            "n_key_value_heads": None,
            "tie_word_embeddings": False,
            "use_attn_result": False,
            "use_split_qkv_input": False,
            "use_attn_in": False,
            "load_in_4bit": False,
            "n_devices": 1,
            "normalization_type": "LN",
            "positional_embedding_type": "standard",
        }
        for k, want in unsupported.items():
            got = getattr(cfg, k, want)
            assert got == want, f"maze.core.model does not implement cfg.{k}={got!r}"
        assert getattr(cfg, "attn_scores_soft_cap", -1.0) <= 0.0
        assert getattr(cfg, "output_logits_soft_cap", -1.0) <= 0.0
        assert cfg.d_mlp is not None
        return cls(
            d_model=cfg.d_model,
            d_head=cfg.d_head,
            n_heads=cfg.n_heads,
            n_layers=cfg.n_layers,
            d_mlp=cfg.d_mlp,
            d_vocab=cfg.d_vocab,
            d_vocab_out=cfg.d_vocab_out,
            n_ctx=cfg.n_ctx,
            act_fn=cfg.act_fn,
            eps=cfg.eps,
            attn_scale=float(cfg.attn_scale),
            use_attn_scale=bool(cfg.use_attn_scale),
        )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "MazeGPTConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})


def rope_frequencies(cfg: MazeGPTConfig) -> torch.Tensor:
    """[3, d_head // 2] float: entry [a, i] is the angle (radians) pair i of a head turns per unit of
    axis a (0 row, 1 column, 2 sequence index); 0 where pair i does not belong to axis a.  So the angles
    of a token at (row, col, index) are `[row, col, index] @ rope_frequencies`."""
    n_row, n_col, n_seq = cfg.rope_pairs()
    out = torch.zeros(3, n_row + n_col + n_seq)
    lo = 0
    for axis, (n, base) in enumerate(((n_row, cfg.rope_grid_base), (n_col, cfg.rope_grid_base),
                                      (n_seq, cfg.rope_seq_base))):
        if n:
            out[axis, lo: lo + n] = float(base) ** (-torch.arange(n, dtype=torch.float32) / n)
        lo += n
    return out


def apply_rotary(x: torch.Tensor, rot) -> torch.Tensor:
    """Turn queries or keys.  x [B, H, T, d_head]; rot = (cos, sin), each [B, T, d_head // 2] (what
    `MazeGPT.rotary` returns), or None = leave x alone (the "standard" model).  Pair i is
    (x[..., 2i], x[..., 2i + 1]); every head is turned the same way."""
    if rot is None:
        return x
    cos, sin = rot
    cos = cos[:, None].to(x.dtype)
    sin = sin[:, None].to(x.dtype)
    a, b = x[..., 0::2], x[..., 1::2]
    return torch.stack((a * cos - b * sin, a * sin + b * cos), dim=-1).flatten(-2)


class MazeAttention(nn.Module):
    """Fused-QKV causal attention. `qkv.weight` rows are ordered
    (Q heads, K heads, V heads), head-major within each block, so the split into
    TL's (n_heads, d_model, d_head) layout is a pure reshape (see tl_bridge)."""

    def __init__(self, cfg: MazeGPTConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.d_head = cfg.d_head
        self.d_inner = cfg.n_heads * cfg.d_head
        # TL divides scores by attn_scale; SDPA multiplies by `scale`.
        self.scale = (1.0 / cfg.attn_scale) if cfg.use_attn_scale else 1.0
        self.qkv = nn.Linear(cfg.d_model, 3 * self.d_inner, bias=True)
        self.out = nn.Linear(self.d_inner, cfg.d_model, bias=True)

    def forward(self, x, attn_mask, empty_rows, rot=None):
        B, T, _ = x.shape
        q, k, v = self.qkv(x).split(self.d_inner, dim=-1)
        q = q.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = k.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = v.view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        if rot is not None:   # rotary positions: queries and keys, never values
            q, k = apply_rotary(q, rot), apply_rotary(k, rot)
        y = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            is_causal=attn_mask is None,
            scale=self.scale,
        )
        if empty_rows is not None:
            # TL: softmax over an all -inf row is NaN, which it replaces with 0
            # (=> z = 0). SDPA returns NaN. Only reachable for a zero-length
            # sequence; matched here so the two agree on every input.
            y = y.masked_fill(empty_rows, 0.0)
        y = y.transpose(1, 2).reshape(B, T, self.d_inner)
        return self.out(y)


class MazeMLP(nn.Module):
    def __init__(self, cfg: MazeGPTConfig):
        super().__init__()
        self.fc = nn.Linear(cfg.d_model, cfg.d_mlp, bias=True)
        self.proj = nn.Linear(cfg.d_mlp, cfg.d_model, bias=True)
        self.act = ACT_FNS[cfg.act_fn]

    def forward(self, x):
        return self.proj(self.act(self.fc(x)))


class MazeBlock(nn.Module):
    def __init__(self, cfg: MazeGPTConfig):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.d_model, eps=cfg.eps)
        self.attn = MazeAttention(cfg)
        self.ln2 = nn.LayerNorm(cfg.d_model, eps=cfg.eps)
        self.mlp = MazeMLP(cfg)

    def forward(self, resid, attn_mask, empty_rows, rot=None):
        resid = resid + self.attn(self.ln1(resid), attn_mask, empty_rows, rot)
        resid = resid + self.mlp(self.ln2(resid))
        return resid


class MazeGPT(nn.Module):
    def __init__(self, cfg: MazeGPTConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.d_vocab, cfg.d_model)
        if cfg.uses_rope:
            # no positional table.  tok_rc: the (row, col) of the cell each token id names, (0, 0) for
            # every other token; filled by set_token_coords and saved with the weights.
            # rope1d turns by the sequence index alone and has no tok_rc.
            self.register_buffer("rope_freqs", rope_frequencies(cfg))
            if cfg.rope_uses_cells:
                self.register_buffer("tok_rc", torch.zeros(cfg.d_vocab, 2))
                self.register_buffer("tok_rc_set", torch.zeros((), dtype=torch.bool))
            self._coords_ready = not cfg.rope_uses_cells   # python-side copy of tok_rc_set, so the forward pass reads no tensor
        else:
            self.pos_embed = nn.Embedding(cfg.n_ctx, cfg.d_model)
        self.blocks = nn.ModuleList([MazeBlock(cfg) for _ in range(cfg.n_layers)])
        self.ln_final = nn.LayerNorm(cfg.d_model, eps=cfg.eps)
        self.unembed = nn.Linear(cfg.d_model, cfg.d_vocab_out, bias=True)

    def __getattr__(self, name):
        if name == "pos_embed" and "pos_embed" not in self.__dict__.get("_modules", {}):
            raise AttributeError(
                f"this MazeGPT has positional_embedding_type={self.cfg.positional_embedding_type!r}: it has no "
                "pos_embed table. Build the block input with model.resid_in(tokens, pos) and turn each layer's "
                "queries and keys with apply_rotary(x, model.rotary(tokens, pos)) "
                "(maze/paper/curves/eval_ckpts.py::greedy_kv shows how)."
            )
        return super().__getattr__(name)

    # -- positions --------------------------------------------------------
    @property
    def uses_rope(self) -> bool:
        return self.cfg.uses_rope

    def set_token_coords(self, id_to_coord: dict[int, tuple[int, int]]) -> "MazeGPT":
        """Tell a rotary model which token id names which maze cell: {token id: (row, col)}, as read off the
        tokenizer's vocabulary ("(r,c)" tokens).  Ids the model has no embedding for are ignored (the HF
        wrapper's vocabulary can carry one).  Needed once, before the first forward pass; saved with the weights."""
        assert self.cfg.rope_uses_cells, "only a 2D rotary model (rope2d, rope2d-seq) has token coordinates"
        rc = torch.zeros_like(self.tok_rc)
        n = 0
        for i, (r, c) in id_to_coord.items():
            if 0 <= int(i) < rc.shape[0]:
                rc[int(i), 0], rc[int(i), 1] = float(r), float(c)
                n += 1
        assert n > 0, "no coordinate token among the model's token ids"
        self.tok_rc.copy_(rc)
        self.tok_rc_set.fill_(True)
        self._coords_ready = True
        return self

    def load_state_dict(self, *args, **kwargs):
        out = super().load_state_dict(*args, **kwargs)
        if self.cfg.rope_uses_cells:
            self._coords_ready = bool(self.tok_rc_set)   # a checkpoint carries its token coordinates
        return out

    def resid_in(self, tokens: torch.Tensor, pos: torch.Tensor) -> torch.Tensor:
        """The input of block 0 for `tokens` at sequence indices `pos` (same shape as tokens, or
        broadcastable to it): token embedding, plus the positional embedding in the "standard" model."""
        x = self.embed(tokens)
        return x if self.uses_rope else x + self.pos_embed(pos)

    def rotary(self, tokens: torch.Tensor, pos: torch.Tensor):
        """None for the "standard" model.  For a rotary one, (cos, sin) of every pair's angle for `tokens`
        [B, T] at sequence indices `pos` ([T] or [B, T]): each [B, T, d_head // 2], float32.  Pass it to
        `apply_rotary` together with a layer's queries / keys."""
        if not self.uses_rope:
            return None
        seq = pos.to(self.rope_freqs.dtype).expand(tokens.shape)[..., None]   # [B, T, 1]
        if not self.cfg.rope_uses_cells:                                      # rope1d: the sequence index alone
            ang = seq * self.rope_freqs[2]                                    # [B, T, d_head // 2]
            return ang.cos(), ang.sin()
        assert self._coords_ready, (
            "rotary model without token coordinates: call model.set_token_coords({token id: (row, col)}) first"
        )
        rc = self.tok_rc[tokens]                                              # [B, T, 2]
        ang = torch.cat((rc, seq), dim=-1) @ self.rope_freqs                  # [B, T, d_head // 2]
        return ang.cos(), ang.sin()

    # -- weights ----------------------------------------------------------
    def init_weights_(self, seed: int | None = None) -> "MazeGPT":
        """TL's `init_mode="gpt2"`: every `W_*` ~ N(0, initializer_range),
        LayerNorm weights 1, all biases 0. Kept for standalone use; `train.py`
        instead converts a freshly built TL model so the RNG stream is
        bit-identical to the legacy trainer."""
        if seed is not None:
            torch.manual_seed(seed)
        std = 0.05
        for mod in self.modules():
            if isinstance(mod, (nn.Linear, nn.Embedding)):
                nn.init.normal_(mod.weight, std=std)
                if isinstance(mod, nn.Linear) and mod.bias is not None:
                    nn.init.zeros_(mod.bias)
        return self

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    @property
    def device(self) -> torch.device:
        return self.embed.weight.device

    # -- masks ------------------------------------------------------------
    def _position_ids(self, tokens, attention_mask):
        """Sequence index of every position: [T], or [B, T] with an attention mask
        (TL: get_offset_position_ids -> cumsum(mask) - 1, negatives clamped to 0)."""
        if attention_mask is None:
            return torch.arange(tokens.shape[1], device=tokens.device)
        return (attention_mask.cumsum(dim=1) - 1).clamp(min=0)

    def _positions(self, tokens, attention_mask):
        B, T = tokens.shape
        ids = self._position_ids(tokens, attention_mask)
        if attention_mask is None:
            return self.pos_embed(ids)[None].expand(B, T, -1)
        pe = self.pos_embed(ids)
        return torch.where(attention_mask.bool()[:, :, None], pe, torch.zeros_like(pe))

    def _attn_masks(self, tokens, attention_mask, padding_mode):
        """-> (attn_mask (B,1,T,T) bool | None, empty_rows (B,1,T,1) bool | None)"""
        if attention_mask is None or padding_mode == "right":
            return None, None
        assert padding_mode == "exact", f"unknown padding_mode: {padding_mode}"
        T = tokens.shape[1]
        causal = torch.ones(T, T, dtype=torch.bool, device=tokens.device).tril()
        keep = causal[None, None] & attention_mask.bool()[:, None, None, :]
        # a query row is fully masked iff no real token at or before it
        empty = (attention_mask.cumsum(dim=1) == 0)[:, None, :, None]
        return keep, empty

    # -- forward ----------------------------------------------------------
    def forward(
        self,
        tokens: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        inject_delta: torch.Tensor | None = None,
        inject_layer: int = 0,
        return_type: str | None = "logits",
        loss_per_token: bool = False,
        padding_mode: str = "exact",
        stop_at_layer: int | None = None,
    ):
        """`inject_delta` is added to `blocks.{inject_layer}`'s residual input --
        the plain-torch equivalent of TL's `blocks.{L}.hook_resid_pre` hook.

        `stop_at_layer=k` returns the residual after block k-1 (TL semantics:
        `blocks.{k-1}.hook_resid_post`) instead of logits.
        """
        attn_mask, empty_rows = self._attn_masks(
            tokens, attention_mask, padding_mode
        )
        if self.uses_rope:
            # positions enter through the attention layers only (module docstring)
            resid = self.embed(tokens)
            rot = self.rotary(tokens, self._position_ids(tokens, attention_mask))
        else:
            resid = self.embed(tokens) + self._positions(tokens, attention_mask)
            rot = None

        n_blocks = len(self.blocks) if stop_at_layer is None else stop_at_layer
        for i, block in enumerate(self.blocks[:n_blocks]):
            if inject_delta is not None and i == inject_layer:
                resid = resid + inject_delta.to(resid.dtype)
            resid = block(resid, attn_mask, empty_rows, rot)

        if stop_at_layer is not None:
            return resid

        resid = self.ln_final(resid)
        if return_type is None:
            return None
        logits = self.unembed(resid)
        if return_type == "logits":
            return logits
        loss = lm_cross_entropy_loss(
            logits, tokens, attention_mask, per_token=loss_per_token
        )
        if return_type == "loss":
            return loss
        if return_type == "both":
            return logits, loss
        raise ValueError(f"unknown return_type: {return_type}")


def with_positional(model: MazeGPT, positional_embedding_type: str,
                    id_to_coord: dict[int, tuple[int, int]] | None = None, **rope_kw) -> MazeGPT:
    """A copy of `model` with another positional scheme and every other weight the same.

    train.py builds the usual "standard" model first (so the token embedding, the blocks and the unembedding
    start from the same numbers as a baseline with the same seed) and passes it through here.  Going to a
    rotary type drops the positional table; the 2D ones need `id_to_coord` ({token id: (row, col)}), rope1d
    ignores it.  Going back to "standard" is refused, since there is no table to restore.
    rope_kw: rope_grid_base / rope_seq_base."""
    assert positional_embedding_type in POS_TYPES, positional_embedding_type
    if positional_embedding_type == model.cfg.positional_embedding_type and not rope_kw:
        return model
    assert positional_embedding_type in ROPE_TYPES, "cannot give a rotary model a learned positional table"
    cfg = MazeGPTConfig.from_dict({**model.cfg.to_dict(), **rope_kw,
                                   "positional_embedding_type": positional_embedding_type})
    out = MazeGPT(cfg)
    sd = {k: v for k, v in model.state_dict().items()
          if not k.startswith(("pos_embed.", "rope_freqs", "tok_rc"))}
    missing, unexpected = out.load_state_dict(sd, strict=False)
    assert not unexpected and set(missing) <= {"rope_freqs", "tok_rc", "tok_rc_set"}, (missing, unexpected)
    out.to(model.device)
    if not cfg.rope_uses_cells:
        pass                                   # rope1d: no token coordinates
    elif id_to_coord is None and model.cfg.rope_uses_cells and bool(model.tok_rc_set):
        out.tok_rc.copy_(model.tok_rc)
        out.tok_rc_set.fill_(True)
        out._coords_ready = True
    else:
        assert id_to_coord, "a 2D rotary model needs id_to_coord: {token id: (row, col)}"
        out.set_token_coords(id_to_coord)
    return out.train(model.training)


def lm_cross_entropy_loss(
    logits: torch.Tensor,
    tokens: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    per_token: bool = False,
):
    """Byte-for-byte port of `transformer_lens.utils.lm_cross_entropy_loss`."""
    log_probs = F.log_softmax(logits, dim=-1)
    predicted_log_probs = log_probs[..., :-1, :].gather(
        dim=-1, index=tokens[..., 1:, None]
    )[..., 0]
    if attention_mask is not None:
        next_token_mask = torch.logical_and(
            attention_mask[:, :-1], attention_mask[:, 1:]
        )
        predicted_log_probs = predicted_log_probs * next_token_mask
        n_tokens = next_token_mask.sum()
    else:
        n_tokens = predicted_log_probs.numel()
    if per_token:
        return -predicted_log_probs
    return -predicted_log_probs.sum() / n_tokens


def injection_delta(injector, features: torch.Tensor, dtype=None) -> torch.Tensor:
    """The tensor TL's `MazeInjector.hook_fn` adds to the residual stream.

    Kept a one-liner mirror of `hook_fn` (`resid + scale * (features @ W_inj)`)
    so the torch path and the hook path cannot drift apart.
    """
    if dtype is None:
        dtype = injector.W_inj.dtype
    return injector.scale * (features.to(dtype) @ injector.W_inj)
