#!/usr/bin/env python3
"""Checks for the rotary positional schemes of maze/core/model.py ("rope1d", "rope2d", "rope2d-seq").

Random small models and synthetic token streams (no dataset, no checkpoint), so this runs in seconds:
  1. layout: how a head's pairs are split between row / column / sequence index, and their frequencies
  2. the forward pass equals an independent reference that builds every attention score from the
     DIFFERENCE of the two tokens' angles (what "relative" means), for both schemes
  3. only differences matter: moving every cell by the same (rows, cols) changes nothing (2D
     types); starting the sequence index somewhere else changes nothing either
  4. rope2d has no sequence signal at all: its angles do not depend on the token's index;
     rope1d has no cell signal at all: its angles do not depend on the token, it has no token
     coordinates and needs none
  5. padding: "exact" and "right" agree on every real position; no mask == an all-ones mask
  6. with_positional: every weight except the positional table is carried over unchanged, and the
     "standard" model it started from still computes what it did
  7. checkpoints: save_torch_ckpt / load_torch_ckpt round trip (token coordinates included);
     a rotary model without token coordinates refuses to run; reading .pos_embed raises
  8. TransformerLens / ZANJ: every torch -> TL route raises RotaryNotSupported
  9. KV-cache decoding (maze/paper/curves/eval_ckpts.py::greedy_kv) agrees with the full forward
     pass on its own output, without a graft and with a static (edge) and a dynamic (manhattan)
     one.  Needs maze_dataset / maze_transformer to import the evaluator; skipped, and said so,
     where they are not installed.
 10. rope1d is ordinary RoPE: with the same weights it computes what TransformerLens's own rotary
     model does (positional_embedding_type="rotary", rotary_adjacent_pairs=True, base 10000).
     Skipped, and said so, where transformer_lens is not installed.

  python maze/core/tests/test_rope.py
"""

import pathlib as _pl
import sys as _sys

_sys.path.insert(0, str(next(
    p for p in _pl.Path(__file__).resolve().parents
    if (p / "maze" / "core").is_dir()
)))

import tempfile  # noqa: E402

import torch  # noqa: E402

from maze.core.graft import (  # noqa: E402
    ADJLIST_END, ADJLIST_START, ORIGIN_END, ORIGIN_START, PATH_START, TARGET_END, TARGET_START,
    GraftInjector, make_code,
)
from maze.core.model import (  # noqa: E402
    ROPE_CELL_TYPES, ROPE_TYPES, MazeGPT, MazeGPTConfig, apply_rotary, rope_frequencies, with_positional,
)
from maze.core.tl_bridge import (  # noqa: E402
    RotaryNotSupported, ZanjExporter, load_torch_ckpt, save_torch_ckpt, torch_to_tl_state_dict,
)

N = 5                                                   # grid
PATH_END, CONNECTOR, SEMI, PAD, COORD0 = 7, 8, 9, 10, 11
# cell tokens deliberately NOT in row-major order, like the real vocabulary
cells = [(r, c) for r in range(N) for c in range(N)]
order = torch.randperm(len(cells), generator=torch.Generator().manual_seed(1)).tolist()
id_to_coord = {COORD0 + k: cells[j] for k, j in enumerate(order)}
tok_of = {rc: i for i, rc in id_to_coord.items()}
V = COORD0 + N * N
TOL = 2e-5


def make(pos_type, d_head=16, n_heads=4, n_layers=3, seed=0):
    cfg = MazeGPTConfig(d_model=d_head * n_heads, d_head=d_head, n_heads=n_heads, n_layers=n_layers,
                        d_mlp=4 * d_head * n_heads, d_vocab=V, d_vocab_out=V, n_ctx=96,
                        attn_scale=d_head ** 0.5, positional_embedding_type=pos_type)
    return MazeGPT(cfg).init_weights_(seed).eval()


def reference_logits(m, toks, seq0=0):
    """The same network written from the definition: score(q at i, k at j) =
    Re sum_pairs q_pair * conj(k_pair) * exp(1j * (angle_i - angle_j)) / attn_scale."""
    B, T = toks.shape
    H, dh = m.cfg.n_heads, m.cfg.d_head
    cell = m.tok_rc[toks] if m.cfg.rope_uses_cells else torch.zeros(B, T, 2)
    coords = torch.cat((cell, (seq0 + torch.arange(T)).float()[None, :, None].expand(B, T, 1)), -1)
    ang = coords @ m.rope_freqs
    rel = torch.exp(1j * (ang[:, None, :, None, :] - ang[:, None, None, :, :]))      # [B, 1, Tq, Tk, pairs]
    causal = torch.ones(T, T).tril().bool()
    x = m.embed(toks)
    for blk in m.blocks:
        q, k, v = blk.attn.qkv(blk.ln1(x)).split(H * dh, -1)
        q, k, v = (t.view(B, T, H, dh).transpose(1, 2) for t in (q, k, v))
        qc = torch.view_as_complex(q.reshape(B, H, T, dh // 2, 2).contiguous())
        kc = torch.view_as_complex(k.reshape(B, H, T, dh // 2, 2).contiguous())
        score = (qc[:, :, :, None, :] * kc.conj()[:, :, None, :, :] * rel).sum(-1).real / m.cfg.attn_scale
        y = score.masked_fill(~causal, float("-inf")).softmax(-1) @ v
        x = x + blk.attn.out(y.transpose(1, 2).reshape(B, T, -1))
        x = x + blk.mlp(blk.ln2(x))
    return m.unembed(m.ln_final(x))


torch.manual_seed(0)
std = make("standard")
toks = torch.randint(0, V, (6, 24))
std_logits = std(toks)

# ---- 1. layout ---------------------------------------------------------------------------
for pos_type, d_head, want in (("rope1d", 16, (0, 0, 8)), ("rope1d", 2, (0, 0, 1)), ("rope1d", 6, (0, 0, 3)),
                               ("rope2d", 16, (4, 4, 0)), ("rope2d-seq", 16, (2, 2, 4)), ("rope2d", 4, (1, 1, 0)),
                               ("rope2d-seq", 8, (1, 1, 2)), ("rope2d", 6, (1, 2, 0)), ("rope2d-seq", 12, (1, 2, 3))):
    cfg = MazeGPTConfig(d_model=d_head * 2, d_head=d_head, n_heads=2, positional_embedding_type=pos_type)
    assert cfg.rope_pairs() == want, (pos_type, d_head, cfg.rope_pairs())
    f = rope_frequencies(cfg)
    assert f.shape == (3, d_head // 2)
    assert bool(((f > 0).sum(0) == 1).all()), "every pair belongs to exactly one axis"
    assert tuple(int(x) for x in (f > 0).sum(1)) == want
    for axis in range(3):
        row = f[axis][f[axis] > 0]
        if len(row):
            assert abs(float(row[0]) - 1.0) < 1e-6 and bool((row[1:] < row[:-1]).all()), "1 rad per step first, then slower"
for bad in (dict(d_head=2, positional_embedding_type="rope2d"), dict(d_head=6, positional_embedding_type="rope2d-seq"),
            dict(d_head=5, positional_embedding_type="rope2d"), dict(d_head=3, positional_embedding_type="rope1d"),
            dict(positional_embedding_type="rotary")):
    try:
        MazeGPTConfig(d_model=bad.get("d_head", 16) * 2, n_heads=2, **bad)
    except AssertionError:
        pass
    else:
        raise AssertionError(f"config {bad} should have been refused")
x = torch.randn(2, 3, 5, 8)
ang = torch.randn(2, 5, 4)
turned = apply_rotary(x, (ang.cos(), ang.sin()))
assert torch.allclose(turned.norm(dim=-1), x.norm(dim=-1), atol=1e-5), "a rotation keeps lengths"
assert torch.allclose(apply_rotary(turned, ((-ang).cos(), (-ang).sin())), x, atol=1e-5), "and is undone by the opposite one"
assert apply_rotary(x, None) is x
print("1. pair layout, frequencies, apply_rotary OK")

models = {}
for pos_type in ROPE_TYPES:
    cells = pos_type in ROPE_CELL_TYPES                            # does this type turn by the maze cell?
    m = with_positional(std, pos_type, id_to_coord if cells else None).eval()
    models[pos_type] = m
    logits = m(toks)
    assert m.cfg.rope_uses_cells == cells

    # ---- 2. the reference -----------------------------------------------------------------
    d = float((reference_logits(m, toks) - logits).abs().max())
    assert d < TOL, (pos_type, d)

    # ---- 3. only differences matter ---------------------------------------------------------
    d_cell = 0.0
    if cells:
        cell_toks = torch.randint(COORD0, V, (6, 24))              # cell tokens only: every token moves
        moved = with_positional(std, pos_type, {i: (r + 3, c + 11) for i, (r, c) in id_to_coord.items()}).eval()
        d_cell = float((moved(cell_toks) - m(cell_toks)).abs().max())
        assert d_cell < TOL, (pos_type, d_cell)
        d_mixed = float((moved(toks) - logits).abs().max())        # special tokens stay at (0, 0): now it matters
        assert d_mixed > 1e-3, (pos_type, d_mixed)
    d_seq = float((reference_logits(m, toks, seq0=37) - logits).abs().max())
    assert d_seq < TOL, (pos_type, d_seq)

    # ---- 4. what the angles depend on -------------------------------------------------------
    cos_a, sin_a = m.rotary(toks, torch.arange(24))
    cos_b, sin_b = m.rotary(toks, torch.arange(24) + 5)
    n_row, n_col, n_seq = m.cfg.rope_pairs()
    assert torch.equal(cos_a[..., : n_row + n_col], cos_b[..., : n_row + n_col]), "cell pairs ignore the index"
    if pos_type == "rope2d":
        assert n_seq == 0 and torch.equal(cos_a, cos_b) and torch.equal(sin_a, sin_b), "rope2d has no sequence signal"
    else:
        assert n_seq > 0 and not torch.equal(cos_a[..., n_row + n_col:], cos_b[..., n_row + n_col:])
    if cells:
        special = toks < COORD0
        assert bool((cos_a[..., : n_row + n_col][special] == 1).all()), "tokens that name no cell are not turned"
        # one cell, read back from its angles: the first pair of each axis turns 1 rad per row / column
        r, c = 3, 4
        cos_c, sin_c = m.rotary(torch.tensor([[tok_of[(r, c)]]]), torch.zeros(1, dtype=torch.long))
        assert abs(float(torch.atan2(sin_c[0, 0, 0], cos_c[0, 0, 0])) - ((r + torch.pi) % (2 * torch.pi) - torch.pi)) < 1e-5
        assert abs(float(torch.atan2(sin_c[0, 0, n_row], cos_c[0, 0, n_row])) - ((c + torch.pi) % (2 * torch.pi) - torch.pi)) < 1e-5
    else:
        # rope1d: the token plays no part, every pair turns with the index, pair 0 by 1 rad per step
        assert n_row == n_col == 0 and n_seq == m.cfg.d_head // 2
        other = torch.randint(0, V, toks.shape)
        cos_o, sin_o = m.rotary(other, torch.arange(24))
        assert torch.equal(cos_a, cos_o) and torch.equal(sin_a, sin_o), "rope1d must not look at the token"
        want = torch.arange(24).float()[:, None] * 10000.0 ** (-torch.arange(n_seq).float() / n_seq)
        assert torch.allclose(cos_a[0], want.cos(), atol=1e-5) and torch.allclose(sin_a[0], want.sin(), atol=1e-5)

    # ---- 5. padding ---------------------------------------------------------------------------
    attn = torch.ones_like(toks)
    attn[1, 17:] = 0
    attn[4, 5:] = 0
    padded = toks.masked_fill(attn == 0, PAD)
    a = m(padded, attention_mask=attn, padding_mode="exact")
    b = m(padded, attention_mask=attn, padding_mode="right")
    assert float(((a - b).abs() * attn[:, :, None]).max()) < TOL
    assert float((m(toks, attention_mask=torch.ones_like(toks)) - logits).abs().max()) < TOL
    short = m(toks[4:5, :5])
    assert float((a[4, :5] - short[0]).abs().max()) < TOL, "padding must not reach the real positions"
    loss = m(padded, attention_mask=attn, return_type="loss", padding_mode="right")
    assert bool(torch.isfinite(loss))
    m.train()
    m(padded, attention_mask=attn, return_type="loss", padding_mode="right").backward()
    assert all(p.grad is not None and bool(torch.isfinite(p.grad).all()) for p in m.parameters())
    m.zero_grad()
    m.eval()

    # ---- 6. with_positional -----------------------------------------------------------------
    sd_std, sd = std.state_dict(), m.state_dict()
    assert not any(k.startswith("pos_embed") for k in sd) and "pos_embed.weight" in sd_std
    assert all(torch.equal(sd[k], sd_std[k]) for k in sd_std if not k.startswith("pos_embed"))
    assert set(sd) - set(sd_std) == ({"rope_freqs", "tok_rc", "tok_rc_set"} if cells else {"rope_freqs"})
    assert m.n_params == std.n_params - std.cfg.n_ctx * std.cfg.d_model
    assert with_positional(m, pos_type) is m
    try:
        with_positional(m, "standard")
    except AssertionError:
        pass
    else:
        raise AssertionError("rotary -> standard should have been refused")
    delta = torch.randn(6, 24, m.cfg.d_model)
    assert float((m(toks, inject_delta=delta, inject_layer=1) - logits).abs().max()) > 1e-3, "the graft site still works"
    assert m(toks, stop_at_layer=2).shape == (6, 24, m.cfg.d_model)

    # ---- 7. checkpoints -----------------------------------------------------------------------
    with tempfile.TemporaryDirectory() as tmp:
        path = save_torch_ckpt(_pl.Path(tmp) / "model.pt", m, {"iteration": 3})
        back, meta = load_torch_ckpt(path)
        assert back.cfg == m.cfg and meta["iteration"] == 3 and torch.equal(back(toks), logits)
        assert not cells or (bool(back.tok_rc_set) and torch.equal(back.tok_rc, m.tok_rc))
    bare = MazeGPT(m.cfg)
    if cells:
        try:
            bare(toks)
        except AssertionError as e:
            assert "set_token_coords" in str(e)
        else:
            raise AssertionError("a 2D rotary model without token coordinates must refuse to run")
    else:
        bare(toks)                                                 # rope1d needs nothing from the tokenizer
        try:
            bare.set_token_coords(id_to_coord)
        except AssertionError:
            pass
        else:
            raise AssertionError("rope1d has no token coordinates to set")
    try:
        m.pos_embed
    except AttributeError as e:
        assert "resid_in" in str(e)
    else:
        raise AssertionError("a rotary model has no pos_embed")
    assert torch.equal(m.resid_in(toks, torch.arange(24)), m.embed(toks))

    # ---- 8. TransformerLens / ZANJ ------------------------------------------------------------
    for what, call in (("state dict", lambda: torch_to_tl_state_dict(m.state_dict(), m.cfg)),
                       ("zanj export", lambda: ZanjExporter.to_tl(ZanjExporter.__new__(ZanjExporter), m))):
        try:
            call()
        except RotaryNotSupported as e:
            assert "eval_ckpts" in str(e)
        else:
            raise AssertionError(f"{what}: a rotary model must not be converted to TransformerLens")
    print(f"2-8. {pos_type:10s} pairs (row, col, seq) = {m.cfg.rope_pairs()}: reference {d:.1e}, moved grid {d_cell:.1e}, "
          f"moved index {d_seq:.1e}; padding, with_positional, checkpoint, TL refusal OK")

assert torch.equal(std(toks), std_logits) and std.rotary(toks, torch.arange(24)) is None
assert torch.equal(std.resid_in(toks, torch.arange(24)), std.embed(toks) + std.pos_embed(torch.arange(24)))
assert with_positional(std, "standard") is std
print("     the standard model is untouched")

# ---- 9. KV-cache decoding ---------------------------------------------------------------------
try:
    _sys.path.insert(0, str(_pl.Path(__file__).resolve().parents[2] / "paper" / "curves"))
    import eval_ckpts as E  # noqa: E402
except ImportError as e:
    print(f"9. SKIPPED (the evaluator could not be imported here: {e})")
else:
    B, max_new, n_adj = 6, 12, 7
    gen = torch.Generator().manual_seed(2)
    rows = []
    for _ in range(B):
        pick = lambda: COORD0 + int(torch.randint(0, N * N, (1,), generator=gen))  # noqa: E731
        adj = []
        for _ in range(n_adj):
            adj += [pick(), CONNECTOR, pick(), SEMI]
        rows.append([ADJLIST_START, *adj, ADJLIST_END, ORIGIN_START, pick(), ORIGIN_END,
                     TARGET_START, pick(), TARGET_END, PATH_START, pick()])
    prompts = torch.tensor(rows)
    end = torch.full((B,), 1 + 4 * n_adj)
    conn = torch.rand(B, 2 * N * N, generator=gen) < 0.5
    for pos_type in ("standard", *ROPE_TYPES):
        model = std if pos_type == "standard" else models[pos_type]
        for code_name in (None, "edge", "manhattan"):
            inj = None
            if code_name:
                code = make_code(code_name, N, **({"id_to_coord": id_to_coord} if code_name == "manhattan" else {}))
                inj = GraftInjector(code, model.cfg.d_model, layer=1, seed=3, norm_match=code.expected_sq_norm())
            out = E.greedy_kv(model, inj, 1, prompts, conn, end, max_new, PATH_END, PAD)
            full = torch.cat([prompts, out], 1)
            attn = (full != PAD).long()
            delta = inj.delta(inj.code.features(full, attn, conn, end)) if inj is not None else None
            with torch.no_grad():
                logits = model(full, attention_mask=attn, inject_delta=delta, inject_layer=1, padding_mode="right")
            P, ok, tot = prompts.shape[1], 0, 0
            for b in range(B):
                for s in range(max_new):
                    t = int(out[b, s])
                    if t == PAD:
                        break
                    tot += 1
                    ok += int(logits[b, P + s - 1].argmax()) == t
                    if t == PATH_END:
                        break
            assert ok == tot and tot >= B, (pos_type, code_name, ok, tot)
    print("9. greedy_kv == full forward for standard / rope1d / rope2d / rope2d-seq, with no graft, edge and manhattan")

# ---- 10. rope1d against TransformerLens's rotary model ----------------------------------------
try:
    from transformer_lens import HookedTransformer, HookedTransformerConfig  # noqa: E402
except ImportError as e:
    print(f"10. SKIPPED (transformer_lens could not be imported here: {e})")
else:
    c = std.cfg
    # device="cpu": TransformerLens puts a new model on the GPU when there is one, and everything else in
    # this file is on the CPU
    tl = HookedTransformer(HookedTransformerConfig(
        n_layers=c.n_layers, d_model=c.d_model, d_head=c.d_head, n_heads=c.n_heads, d_mlp=c.d_mlp, d_vocab=c.d_vocab,
        n_ctx=c.n_ctx, act_fn="gelu", normalization_type="LN", positional_embedding_type="rotary",
        rotary_adjacent_pairs=True, rotary_base=int(c.rope_seq_base), device="cpu")).to("cpu").eval()
    sd = torch_to_tl_state_dict(std.state_dict(), std.cfg)         # the weights rope1d shares with the standard model
    sd.pop("pos_embed.W_pos")
    missing, unexpected = tl.load_state_dict(sd, strict=False)
    assert not unexpected and all(("mask" in k or "IGNORE" in k or "rotary" in k) for k in missing), (missing, unexpected)
    with torch.no_grad():
        d = float((tl(toks).cpu() - models["rope1d"](toks)).abs().max())
    assert d < TOL, d
    print(f"10. rope1d == TransformerLens rotary (adjacent pairs, base {int(c.rope_seq_base)}): {d:.1e}")

print("ALL ROPE TESTS PASSED")
