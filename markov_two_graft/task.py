"""Two-graft task on the entropy-pinned Markov sources of markov_graft/dgp.py.

One training sequence (L = 5, two answers shown, alphabet 8; the default is four answers):

    0 2 4 1 7 | 4 5
    `-------'   `-'
     Markov    answers

  answer j = ( c_j + x[p_j] ) mod A,   j = 0 .. n_ans-1
    c_j   the best next symbol (argmax of the true row) for the sequence AS WRITTEN SO FAR:
          the Markov tokens followed by answers 0 .. j-1, the separator skipped.  So c_0 is
          the completion of the Markov sequence, and c_1 is the completion of the Markov
          sequence with ANSWER 0 (the shifted symbol, not c_0) appended, and so on: the
          shifted answers are the continuation of the chain.
    p_j   the j-th marked position of the Markov sequence.  The marked positions are
          distinct, uniform over the L positions, and in random order (p_1 may precede p_0).

Graft 1, `oracle`: a learned embedding of c_j, added at the input position that predicts
    answer j (the separator for j = 0, answer j-1 after that).  A function of the tokens
    before it, like oracle_3 in markov_graft.

Graft 2, `rot`: a fixed vector added at each marked position.  Position p_j gets R^(s+j) v:
    v is a fixed direction, R a fixed rotation (codes_solpath.py's RoPE-like scheme: m
    perpendicular planes, plane i turned by theta_i per step, wavelengths spaced
    geometrically from lam_min to lam_max), s the sequence's offset.
      specific reading   "v marks addend 0, R v marks addend 1"   right only when s = 0
      general reading    "addend j+1 is the marked token one turn past addend j"  right for any s
    In training s = 0 on a fraction 1 - offset_p of the sequences and is drawn from
    `train_offsets` on the rest, so offset_p sets the size of the general reading's
    advantage in training loss.  Evaluation conditions (EVAL_CONDITIONS): s = 0, the
    training offsets, held-out offsets between them, and offsets past the largest one.

Reference losses for an answer token, nats (exact given the sampled data):
    full          0: both graft parts read correctly, the answer is determined
    order_blind   knows c_j and the SET of marked symbols, not their order (uniform over them)
    no_pointer    knows c_j, not the marked positions (addend ~ the symbol marginal)
"""
import math
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "markov_graft"))
from dgp import MarkovSource  # noqa: E402

EXTRAP = 8          # evaluation offsets past the largest training/held-out offset


class TwoGraftTask:
    def __init__(self, src: MarkovSource, L=64, n_ans=4, n_planes=8, lam_min=2.5,
                 offset_max=16, holdout=(3, 7, 11, 15), train_offsets=None):
        assert L >= src.k + 1 and n_ans <= L
        self.src, self.L, self.n_ans = src, L, n_ans
        self.A, self.SEP, self.vocab = src.A, src.A, src.A + 1
        self.T = L + n_ans                               # model input length
        self.holdout = sorted(set(holdout))
        if train_offsets is None:
            train_offsets = [s for s in range(1, offset_max + 1) if s not in self.holdout]
        self.train_offsets = sorted(set(train_offsets))
        assert not set(self.train_offsets) & set(self.holdout) and 0 not in self.train_offsets
        top = max(self.train_offsets + self.holdout + [0])
        self.extrap = list(range(top + 1, top + 1 + EXTRAP))
        # rotation table: row q = features of R^q v, q = 0 .. max_step-1
        self.n_planes = m = n_planes
        self.max_step = top + EXTRAP + n_ans
        self.lam_min, self.lam_max = lam_min, 2.0 * self.max_step
        ratio = self.lam_max / lam_min
        self.theta = np.array([2 * math.pi / lam_min * ratio ** (-(i / (m - 1) if m > 1 else 0.0)) for i in range(m)])
        ang = np.arange(self.max_step)[:, None] * self.theta[None, :]
        self.rot_table = (np.concatenate([np.cos(ang), np.sin(ang)], axis=1) / math.sqrt(m)).astype(np.float32)

    def eval_conditions(self):
        """name -> list of offsets drawn uniformly for that evaluation."""
        c = {"offset_0": [0], "offset_train": self.train_offsets, "offset_extrap": self.extrap}
        if self.holdout:
            c["offset_heldout"] = self.holdout
        return c

    def sample(self, n, rng, offsets=None, offset_p=0.0):
        """-> dict of arrays.  tokens [n, L+1+n_ans] (Markov, SEP, answers), comp [n, n_ans],
        pos [n, n_ans] marked positions in reading order, add [n, n_ans], off [n] offset s."""
        src, L, J, A = self.src, self.L, self.n_ans, self.A
        x = src.sample(n, L, rng).astype(np.int64)
        pos = np.argsort(rng.random((n, L)), axis=1)[:, :J]
        add = np.take_along_axis(x, pos, axis=1)
        ext = np.concatenate([x, np.zeros((n, J), dtype=np.int64)], axis=1)     # Markov tokens, then the answers
        comp = np.zeros((n, J), dtype=np.int64)
        for j in range(J):                                # the row is read from the sequence as written: answers included
            comp[:, j] = src.argmax[src.context_index(ext, L + j)]
            ext[:, L + j] = (comp[:, j] + add[:, j]) % A
        ans = ext[:, L:]
        off = np.zeros(n, dtype=np.int64)
        if offsets is not None and offset_p > 0:
            hit = rng.random(n) < offset_p
            off[hit] = rng.choice(np.asarray(offsets), size=int(hit.sum()))
        tokens = np.concatenate([x, np.full((n, 1), self.SEP, dtype=np.int64), ans], axis=1)
        return {"tokens": tokens, "comp": comp, "pos": pos, "add": add, "off": off}

    def reference_losses(self, d):
        x = d["tokens"][:, :self.L]
        ref = {f"seq_{k}": v for k, v in self.src.reference_losses(x).items() if k in ("bayes", "unigram")}
        add = d["add"]
        same = (add[:, :, None] == add[:, None, :]).sum(-1)              # marked symbols equal to the true one
        ref["ans_order_blind"] = float(-np.log(same / self.n_ans).mean())
        marg = np.bincount(x.ravel(), minlength=self.A) / x.size
        ref["ans_no_pointer"] = float(-np.log(marg[add]).mean())
        ref["ans_full"] = 0.0
        return ref
