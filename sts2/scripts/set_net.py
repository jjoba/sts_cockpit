"""Set transformer for the sts2 win model: the same input columns, caps and heads as compare_v1_v5.Net (so controls.UpgradePenalty, the hard copy caps, interaction_bench and train_all's
data all work unchanged), but the deck is read as a set of tokens instead of one flat vector. Mirrors the sts1 SetStack (scripts/train_model.py, architecture=set, 2 layers, set_size).

Column layout of design() (compare_v1_v5): character 5, floor/50, ascension/10, n card counts, n upgraded-card counts, m relic flags, gold, hp fraction, max hp, 12 act-boss one-hots.

  tokens   every card and relic the run holds (top-k of the held columns, k = max_tokens): item embedding + embedding of the copy count + embedding of the upgraded count (cards only)
           -> small MLP (phi) -> transformer blocks with the padding masked out (no positions: a deck is a set)
  context  one extra token: Linear of the other columns (character, ascension, gold, hp, boss) + a floor embedding
  readout  mean pool of the card and relic tokens, the context token, deck size (copies / 30 and its log: mean pooling alone loses how many cards there are) -> MLP, zero initialised
  output   logits = Linear(x) over every column + floor bias + readout, so it starts as the additive model (a logistic regression with a floor bias) and the set part learns the rest
Forward takes the dense float input and returns the logits, like Net; caps are applied first, as in Net.forward. Evaluation chunks 2048 rows inside the model (attention memory).
"""
import torch
import torch.nn.functional as F
from torch import nn

import compare_v1_v5 as c

N_HEADS = len(c.HEADS)


class SwiGLU(nn.Module):
    """gated feed-forward (V12.2 variant): w3(silu(w1 x) * w2 x); hidden width 8d/3 rounded to a multiple of 8 keeps the parameter count of the 4d GELU feed-forward"""
    def __init__(self, d, dropout):
        super().__init__()
        h = int(round(8 * d / 3 / 8)) * 8
        self.w1, self.w2, self.w3, self.drop = nn.Linear(d, h), nn.Linear(d, h), nn.Linear(h, d), nn.Dropout(dropout)

    def forward(self, x):
        return self.w3(self.drop(torch.nn.functional.silu(self.w1(x)) * self.w2(x)))


class Block(nn.Module):
    def __init__(self, d, heads, dropout, ffn="gelu"):
        super().__init__()
        self.heads = heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * d, d)) if ffn == "gelu" else SwiGLU(d, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, h, bias):
        b, n, d = h.shape
        q, k, v = self.qkv(self.ln1(h)).reshape(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        att = torch.softmax((q @ k.transpose(-1, -2)) * (float(d // self.heads) ** -0.5) + bias, dim=-1)
        h = h + self.drop(self.proj((att @ v).transpose(1, 2).reshape(b, n, d)))
        return h + self.drop(self.ff(self.ln2(h)))


class SetNet(nn.Module):
    def __init__(self, n_in, n_cards, n_relics, d=64, layers=2, heads=4, dropout=0.1, max_tokens=72, pool="mean", n_queries=4, n_out=N_HEADS, n_ench=0, n_ek=0, n_pot=0, n_era=0, n_build=0, ffn="gelu", read_ln=False):
        super().__init__()
        self.n_era, self.n_build = n_era, n_build   # V12: the last n_era + n_build input columns are the one-hot build era and the one-hot build (compare_v1_v5.era_block); they are split off in forward() and never reach the card tokens as raw columns
        self.n_eb = n_era + n_build
        self.trim = True   # trim the padded token slots per chunk (see _chunk); set False to reproduce the old fixed-length behaviour
        n_in = n_in - self.n_eb
        self.n_pot = n_pot   # V10: the last n_pot columns (after the V9 block) are held counts per potion id, one column for all other potions, then the 'potions unknown' flag (compare_v1_v5.pot_block); potions are tokens of the set, the counts also enter the linear path, the flag the context
        self.n_pv = max(n_pot - 1, 0)   # potion columns that are item counts (the flag is the last one)
        self.n_ek = n_ek   # V9: the last 2 * n_ek columns are, per card, the kind id of its enchanted copies and its amount / 10 (compare_v1_v5.ench_block2); read by the card tokens only, not by the linear path or the context
        self.n_ench = n_ench   # V8: the last n_cards + n_ench columns are enchanted copies per card, then enchanted cards per kind (compare_v1_v5.ench_block); 0 = no enchantment columns
        self.pool, self.nq = pool, n_queries   # mean (default) | sum (sum / 16) | attn (n_queries learned queries attend over the tokens, concatenated)
        self.n_in, self.n, self.m, self.k = n_in, n_cards, n_relics, max_tokens + (9 if n_pot else 0)   # V10: room for the potion tokens on top of the 72 deck and relic tokens
        self.c0 = c.CARD_COL0
        self.u0, self.r0 = self.c0 + n_cards, self.c0 + 2 * n_cards     # upgraded counts, relic flags
        self.item = nn.Embedding(n_cards + n_relics + self.n_pv, d); self.count = nn.Embedding(10, d); self.up = nn.Embedding(10, d)
        self.enc = nn.Embedding(10, d) if n_ench else None   # enchanted copies of the card (V8)
        self.e0 = n_in - n_pot - n_cards - n_ench - 2 * n_ek if n_ench else n_in - n_pot
        self.k0 = n_in - n_pot - 2 * n_ek
        self.p0 = n_in - n_pot   # first potion column
        if n_ek:
            self.kind = nn.Embedding(22, d, padding_idx=0); nn.init.normal_(self.kind.weight, std=0.1); self.kind.weight.data[0] = 0
            self.amt = nn.Linear(1, d, bias=False); nn.init.normal_(self.amt.weight, std=0.1)
        for e in [self.item, self.count, self.up] + ([self.enc] if n_ench else []):
            nn.init.normal_(e.weight, std=0.1)
        self.n_ctx = len(c.CHARS) + 1 + (n_in - (self.c0 + 2 * n_cards + n_relics)) - (n_cards if n_ench else 0) - 2 * n_ek - self.n_pv   # characters, ascension and everything after the relic block (floor has its own embedding)
        self.ctx = nn.Linear(self.n_ctx, d)
        self.floor_emb = nn.Embedding(64, d); nn.init.normal_(self.floor_emb.weight, std=0.1)
        self.phi = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.blocks = nn.ModuleList([Block(d, heads, dropout, ffn) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        if pool == "attn":
            self.query = nn.Parameter(torch.randn(n_queries, d) * 0.1); self.pk = nn.Linear(d, d)
        pd_ = n_queries * d if pool == "attn" else d
        self.read = nn.Sequential(*([nn.LayerNorm(d + pd_ + 2)] if read_ln else []), nn.Linear(d + pd_ + 2, 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, n_out))   # read_ln: V12.2 variant
        nn.init.zeros_(self.read[-1].weight); nn.init.zeros_(self.read[-1].bias)
        self.linear = nn.Linear(n_in - 2 * n_ek, n_out)   # every column except the V9 kind / amount block
        self.floor_bias = nn.Embedding(64, n_out); nn.init.zeros_(self.floor_bias.weight)
        if self.n_eb:   # build era (shared by its builds) + build delta (shrunk toward its era by build_penalty): a shift of the context token, a shift shared by every card / relic token, and a shift of the output logits
            self.eb_ctx = nn.Linear(self.n_eb, d, bias=False); self.eb_tok = nn.Linear(self.n_eb, d, bias=False); self.eb_lin = nn.Linear(self.n_eb, n_out, bias=False)
            for m_ in (self.eb_ctx, self.eb_tok, self.eb_lin):
                nn.init.zeros_(m_.weight)
        self.caps = None

    def set_caps(self, cap_cards, cap_ups, n_cards):
        self.caps = (self.c0, self.u0, n_cards, torch.tensor(cap_cards, dtype=torch.float32), torch.tensor(cap_ups, dtype=torch.float32))

    def _caps(self, x):
        if self.caps is None or getattr(self, "uncapped", False):
            return x
        c0, u0, n, cc, cu = self.caps
        cc, cu = cc.to(x.device), cu.to(x.device)
        cards = torch.minimum(x[:, c0:c0 + n], cc)
        ups = torch.minimum(torch.minimum(x[:, u0:u0 + n], cu), cards)
        x = torch.cat([x[:, :c0], cards, ups, x[:, u0 + n:]], 1)
        if self.n_ench:   # enchanted copies cannot exceed the copies held
            x = torch.cat([x[:, :self.e0], torch.minimum(x[:, self.e0:self.e0 + n], cards), x[:, self.e0 + n:]], 1)
        return x

    def build_penalty(self):
        """sum of squares of the per-build weights (the part of the build block after the eras): the L2 prior that pulls a build toward its era; add build_l2 * this to the loss"""
        if not self.n_build:
            return torch.zeros(())
        sl = slice(self.n_era, self.n_eb)
        return (self.eb_ctx.weight[:, sl] ** 2).sum() + (self.eb_tok.weight[:, sl] ** 2).sum() + (self.eb_lin.weight[:, sl] ** 2).sum()

    def forward(self, x):
        if self.n_eb:
            eb, x = x[:, -self.n_eb:], x[:, :-self.n_eb]
            x = self._caps(x)
            return torch.cat([self._chunk(ch, e) for ch, e in zip(x.split(2048), eb.split(2048))], 0)
        x = self._caps(x)
        return torch.cat([self._chunk(ch) for ch in x.split(2048)], 0)

    def _chunk(self, x, eb=None):
        n, r0 = self.n, self.r0
        cards, ups, relics = x[:, self.c0:self.u0], x[:, self.u0:r0], x[:, r0:r0 + self.m]
        pots = x[:, self.p0:self.p0 + self.n_pv]
        held = torch.cat([cards, relics, pots], 1)
        zp = torch.zeros_like(pots)
        kk = self.k
        if self.trim:   # exact: slots beyond the longest real token list of this chunk are masked padding (attention weight exactly 0, excluded from pooling), so dropping them changes no output (2026-12-10)
            kk = max(1, min(self.k, int((held > 0).sum(1).max())))
        val, idx = torch.topk((held > 0).to(x.dtype), kk, dim=1)
        valid = val > 0
        cnt = torch.clamp(held.gather(1, idx).round().long(), 0, 9)
        upc = torch.clamp(torch.cat([ups, torch.zeros_like(relics), zp], 1).gather(1, idx).round().long(), 0, 9)
        floor = torch.clamp((x[:, len(c.CHARS)] * 50.0).round().long(), 0, 63)
        rest = x[:, r0 + self.m:self.e0] if self.n_ench else x[:, r0 + self.m:self.p0]
        if self.n_ench:
            rest = torch.cat([rest, x[:, self.e0 + n:self.e0 + n + self.n_ench]], 1)   # the per-kind counts go to the context token
        if self.n_pot:
            rest = torch.cat([rest, x[:, -1:]], 1)   # the 'potions unknown' flag
        ctx = self.ctx(torch.cat([x[:, :len(c.CHARS)], x[:, len(c.CHARS) + 1:self.c0], rest], 1)) + self.floor_emb(floor)
        if eb is not None:
            ctx = ctx + self.eb_ctx(eb)
        emb = self.item(idx) + self.count(cnt) + self.up(upc)
        if self.n_ench:
            enc = torch.clamp(torch.cat([x[:, self.e0:self.e0 + n], torch.zeros_like(relics), zp], 1).gather(1, idx).round().long(), 0, 9)
            emb = emb + self.enc(enc)
        if self.n_ek:   # which kind sits on the card, and how big
            kid = torch.clamp(torch.cat([x[:, self.k0:self.k0 + n], torch.zeros_like(relics), zp], 1).gather(1, idx).round().long(), 0, 21)
            am = torch.cat([x[:, self.k0 + n:self.k0 + 2 * n], torch.zeros_like(relics), zp], 1).gather(1, idx).unsqueeze(-1)
            emb = emb + self.kind(kid) + self.amt(am)
        if eb is not None:
            emb = emb + self.eb_tok(eb).unsqueeze(1)
        t = self.phi(emb)
        h = torch.cat([ctx.unsqueeze(1), t], 1)
        ok = torch.cat([torch.ones_like(valid[:, :1]), valid], 1)
        bias = ((~ok).to(x.dtype) * -1e4).unsqueeze(1).unsqueeze(1)
        for blk in self.blocks:
            h = blk(h, bias)
        h = self.ln(h)
        w = ok.to(x.dtype)[:, 1:].unsqueeze(-1)
        if self.pool == "attn":
            sc = torch.einsum("qd,bnd->bqn", self.query, self.pk(h[:, 1:])) * (h.shape[-1] ** -0.5)
            sc = sc.masked_fill(~ok[:, None, 1:], -1e4)
            pooled = torch.einsum("bqn,bnd->bqd", torch.softmax(sc, -1), h[:, 1:]).flatten(1)
        elif self.pool == "sum":
            pooled = (h[:, 1:] * w).sum(1) / 16.0
        else:
            pooled = (h[:, 1:] * w).sum(1) / torch.clamp(w.sum(1), min=1.0)
        size = cards.sum(1, keepdim=True)
        rd = self.read(torch.cat([h[:, 0], pooled, size / 30.0, torch.log1p(size) / 3.0], 1))
        out = self.linear(torch.cat([x[:, :self.k0], x[:, self.p0:]], 1) if self.n_pot else x[:, :self.k0]) + self.floor_bias(floor) + rd
        return out if eb is None else out + self.eb_lin(eb)


# ---------------------------------------------------------------- survival heads
# n_out = N_FLOORS per-floor hazard logits instead of the three milestone logits: output g is logit P(die on floor g | alive on entering floor g) (index 0 unused). A row at floor f is the state on
# entering floor f, so the likelihood runs over g = f .. min(last floor, N_FLOORS - 1) (train_set.py --head survival). Act 1 ends on floor 17, act 2 on 33 (95%; 35 for 2%), act 3 on 48, or 49
# when the run has a second act-3 boss (boss3b, about half the runs; not an input, so the win probability averages over it with P_3B; models already saved keep the p3b in their config).
N_FLOORS = 56
ACT_ENDS = (17, 33, 48)
P_3B = 0.57   # share of runs reaching act 3 with a second act-3 boss (0.568 on the test runs). The first runs used 0.48, taken from winners only, which is biased low (those runs win less often)


def milestone_logits(z, floor, p3b=P_3B, asc=None):
    """hazard logits (n, N_FLOORS) and the current floor (n,) -> (n, 3) logits of beat_act1_boss, beat_act2_boss, win, as survival products from the current floor to each milestone.
    The second act-3 boss comes with ascension 10 (all but 42 of 25,139 test runs; both bosses are visible to the player), so pass asc (n,) and the win probability uses it exactly; without asc the
    constant p3b averages over it (the first version, which cost about 0.004 win log loss)."""
    sp = F.softplus(z.float())                       # -log(1 - h) per floor
    cum = torch.cumsum(sp, 1)
    before = cum - sp                                # sum over floors below g
    f = torch.clamp(floor.long(), 0, z.shape[1] - 1)
    start = before.gather(1, f[:, None])[:, 0]
    logs = [-torch.clamp(cum[:, e] - start, min=0.0) for e in ACT_ENDS]
    h49 = torch.sigmoid(z[:, 49].float())
    pb = torch.full_like(h49, p3b) if asc is None else (asc.float() >= 10).float()
    pb = torch.where(f >= 49, torch.ones_like(h49), pb)
    logs[2] = logs[2] + torch.log((1 - pb) + pb * (1 - h49))
    out = []
    for ls in logs:
        ls = torch.clamp(ls, max=-1e-6)
        out.append(ls - torch.log(-torch.expm1(ls)))   # logit(p) with p = exp(ls)
    return torch.stack(out, 1)
