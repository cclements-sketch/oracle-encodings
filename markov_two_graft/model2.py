"""markov_graft's GPT with two graft channels added to the input embedding:
  oracle  a learned embedding of the completion symbol, at the positions that predict an answer
  rot     a FIXED rotated vector at the marked positions: features [2m] @ W, W [2m, d] with
          orthonormal rows (rows i and m+i span plane i), so R is an exact rotation in the
          residual stream (same construction as maze/core/codes_solpath.py)."""
import os
import sys

import torch
import torch.nn as nn

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "markov_graft"))
from model import Block  # noqa: E402


class TwoGraftGPT(nn.Module):
    def __init__(self, vocab, d, n_layer, n_head, oracle_values=0, rot_theta=None, rot_scale=1.0,
                 dir_seed=0, max_rel=32):
        super().__init__()
        self.wte = nn.Embedding(vocab, d)
        self.wo = nn.Embedding(oracle_values, d) if oracle_values else None
        self.blocks = nn.ModuleList(Block(d, n_head, max_rel) for _ in range(n_layer))
        self.ln_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        self.apply(self._init)
        if rot_theta is not None:
            f = 2 * len(rot_theta)
            assert d >= f
            q, _ = torch.linalg.qr(torch.randn(d, f, generator=torch.Generator().manual_seed(dir_seed)))
            self.register_buffer("rot_dirs", q.t().contiguous())          # [2m, d], orthonormal rows
            self.register_buffer("rot_theta", torch.as_tensor(rot_theta, dtype=torch.float64))
            self.rot_scale = rot_scale
        else:
            self.rot_dirs = None

    def rot_vectors(self, steps):
        """steps [B, T] long, -1 for unmarked tokens -> [B, T, d]: R^step v (norm rot_scale), 0 where unmarked.
        Angles are formed in float64, so steps in the millions keep their phase."""
        with torch.autocast(steps.device.type, enabled=False):
            ang = steps.clamp(min=0).double()[..., None] * self.rot_theta
            feats = torch.cat([ang.cos(), ang.sin()], dim=-1).float() / (len(self.rot_theta) ** 0.5)
            return (feats @ self.rot_dirs) * self.rot_scale * (steps >= 0)[..., None]

    def _init(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def forward(self, x, oracle=None, oracle_mask=None, steps=None):
        """oracle [B, T] long + oracle_mask [T] float (1 where the oracle is written);
        steps [B, T] long: rotation step of each token, -1 for unmarked tokens."""
        h = self.wte(x)
        if oracle is not None:
            h = h + self.wo(oracle) * oracle_mask[None, :, None]
        if steps is not None:
            h = h + self.rot_vectors(steps).to(h.dtype)
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.ln_f(h))

    def n_params(self):
        return sum(p.numel() for p in self.parameters())
