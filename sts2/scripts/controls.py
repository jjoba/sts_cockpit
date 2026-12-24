"""Training controls for the two ways the model can mislead a card chooser. Mirrors the sts1 recipe (fnn_v25/v26): synthetic upgrade flip penalty and hard copy caps.

  Upgrades   An upgraded copy of a card should never look worse than the plain copy. The data says otherwise for some cards (players upgrade the wrong card, or upgrade late in doomed
             runs), and the network can soak that up. UpgradePenalty adds, per batch and on every head, a hinge on two kinds of test:
               rows       32 real rows holding an upgraded card: that copy is made plain again; the logit must not go UP (by more than the margin)
               synthetic  32 real rows get one extra copy of a random card their character can hold (same probability for every allowed card, so rare cards are tested as often as common
                          ones), once plain and once upgraded; the upgraded one must not score lower
             Evaluated without dropout. Weight 1 and margin 0 are the sts1 defaults.
  Copies     The model must not recommend copies it has no data for. copy caps (copy_support.py, cards held in at least 1,500 rows) are applied inside the network: a copy above the cap
             is worth exactly nothing more, everywhere the model is used. Net.set_caps in compare_v1_v5.py.
"""
import json, os, time
import numpy as np, torch
import compare_v1_v5 as c

B = "data/bench"


HARD_CAPS = f"{B}/hard_caps.json"   # cards whose second copy does nothing in the game code (their power cannot stack), see scripts/stack_check.py


def load_caps(vocab, path=f"{B}/copy_caps.json", default=None):
    """caps[card] = [most copies, most upgraded copies]. With default (e.g. [99, 99]) cards missing from the file are uncapped, which is how the small hard list below is used."""
    caps = json.load(open(path))
    cc = [caps[card][0] if default is None or card in caps else default[0] for card in vocab["cards"]]
    cu = [caps[card][1] if default is None or card in caps else default[1] for card in vocab["cards"]]
    return cc, cu, len(vocab["cards"])


class UpgradePenalty:
    def __init__(self, vocab, weight=1.0, rows=32, synth_rows=32, margin=0.0, allowed_path=f"{B}/allowed.json"):
        self.n = len(vocab["cards"]); self.c0 = c.CARD_COL0; self.u0 = self.c0 + self.n
        al = json.load(open(allowed_path))
        idx = {card: i for i, card in enumerate(vocab["cards"])}
        self.allowed = torch.zeros(len(c.CHARS), self.n)
        for ci, chn in enumerate(c.CHARS):
            for card in al.get(chn, []):
                self.allowed[ci, idx[card]] = 1.0
        self.weight, self.rows, self.synth, self.margin = weight, rows, synth_rows, margin

    def __call__(self, net, x):
        was_training = net.training
        net.eval()
        pen = x.new_zeros(())
        pairs = []   # (lower, higher): the first must not score above the second
        ups = x[:, self.u0:self.u0 + self.n]
        has = torch.nonzero((ups > 0).any(1)).squeeze(1)
        if len(has) and self.rows:
            r = has[torch.randperm(len(has))[:self.rows]]
            card = torch.multinomial((ups[r] > 0).float(), 1).squeeze(1)
            flat = x[r].clone()
            flat[torch.arange(len(r)), self.u0 + card] -= 1                      # one upgraded copy made plain
            pairs.append((flat, x[r]))                                           # plain must not score higher
        if self.synth:
            r = torch.randperm(len(x))[:self.synth]
            ch = x[r, :len(c.CHARS)].argmax(1)
            card = torch.multinomial(self.allowed[ch], 1).squeeze(1)
            a = x[r].clone(); a[torch.arange(len(r)), self.c0 + card] += 1       # one more plain copy
            b = a.clone(); b[torch.arange(len(r)), self.u0 + card] += 1          # ... and the same copy upgraded
            pairs.append((a, b))
        if pairs:   # one forward over every test row (2026-12-23: same values as one forward per tensor, eval mode; about 19% of a training step saved with CopyPenalty batched too)
            out = net(torch.cat([t for p in pairs for t in p], 0)); i = 0
            for lo, _ in pairs:
                n_ = len(lo); pen = pen + torch.relu(out[i:i + n_] - out[i + n_:i + 2 * n_] + self.margin).mean(); i += 2 * n_
        net.train(was_training)
        return self.weight * pen


def copy_support(X, vocab, path, min_rows=1000, chunk=1_000_000):
    """support[card] = most copies s such that every count 1..s is held in at least min_rows training rows (card column = copies held, upgraded copies are a subset). Cached at path (npz)."""
    import os
    n = len(vocab["cards"]); hist = None
    if os.path.exists(path):
        z = np.load(path)
        if z["hist"].shape[0] == n:
            hist = z["hist"]
    if hist is None:
        hist = np.zeros((n, 10), dtype=np.int64); c0 = c.CARD_COL0
        for lo in range(0, X.shape[0], chunk):
            sub = X[lo:lo + chunk].tocsc()[:, c0:c0 + n].tocoo()
            np.add.at(hist, (sub.col, np.minimum(sub.data.astype(np.int64), 9)), 1)
        np.savez(path, hist=hist, support=np.zeros(n, dtype=np.int64))
    ok = hist[:, 1:] >= min_rows
    support = np.where(ok.all(1), 9, np.argmin(ok, axis=1)).astype(np.int64)   # argmin = first count short of the rows
    return support, hist


class CopyPenalty:
    """Diminishing returns for duplicate copies (outstanding_experiments.md item 21, option A, sts1 note). On real rows with one random allowed card added k = 1..K times (plain, and the same copies
    upgraded), the marginal score of each copy beyond the supported count must not exceed the marginal of the copy before it by more than `margin` (+ `decay` x that marginal, 1.0 = plain
    concavity): relu(d_k - decay*d_{k-1} - margin), d_k = f(k) - f(k-1), only for steps that land on a count above support[card]. f = win-like score (NegView of the hazard logits), mean over outputs.
    Evaluated without dropout. Hard-capped cards have d = 0 beyond the cap, so they add nothing."""
    def __init__(self, vocab, support, weight=1.0, rows=32, K=6, margin=0.0, decay=1.0, upgraded=True, allowed_path=f"{B}/allowed.json"):
        self.n = len(vocab["cards"]); self.c0 = c.CARD_COL0; self.u0 = self.c0 + self.n
        al = json.load(open(allowed_path)); idx = {card: i for i, card in enumerate(vocab["cards"])}
        self.allowed = torch.zeros(len(c.CHARS), self.n)
        for ci, chn in enumerate(c.CHARS):
            for card in al.get(chn, []):
                if card in idx:
                    self.allowed[ci, idx[card]] = 1.0
        self.support = torch.as_tensor(support, dtype=torch.float32)
        self.weight, self.rows, self.K, self.margin, self.decay, self.upgraded = weight, rows, K, margin, decay, upgraded

    def to(self, dev):
        self.allowed = self.allowed.to(dev); self.support = self.support.to(dev); return self

    def _one(self, net, x, card, base, up):
        Z = []; ar = torch.arange(len(x), device=x.device)
        for k in range(self.K + 1):
            z = x.clone()
            z[ar, self.c0 + card] += k
            if up:
                z[ar, self.u0 + card] += k
            Z.append(z)
        f = net(torch.cat(Z, 0)).mean(1).view(self.K + 1, len(x))   # one forward over the K + 1 counts (2026-12-23, same values as K + 1 forwards)
        d = f[1:] - f[:-1]                                           # d[k-1] = marginal of copy k
        pen = x.new_zeros(())
        for k in range(2, self.K + 1):
            beyond = ((base + k) > self.support[card]).float()      # the step into count base + k has no data support
            pen = pen + (beyond * torch.relu(d[k - 1] - self.decay * d[k - 2] - self.margin)).mean()
        return pen / (self.K - 1)

    def __call__(self, net, x):
        was_training = net.training
        net.eval()
        r = torch.randperm(len(x), device=x.device)[:self.rows]; xr = x[r]
        ch = xr[:, :len(c.CHARS)].argmax(1)
        card = torch.multinomial(self.allowed[ch], 1).squeeze(1)
        base = xr[torch.arange(len(xr), device=x.device), self.c0 + card]
        pen = self._one(net, xr, card, base, False)
        if self.upgraded:
            pen = pen + self._one(net, xr, card, base, True)
        net.train(was_training)
        return self.weight * pen


ENCH_NEVER_WORSE = ["SHARP", "INSTINCT", "VIGOROUS", "MOMENTUM", "NIMBLE", "ADROIT", "SWIFT", "SOWN", "SPIRAL", "GLAM", "CLONE", "STEADY", "ROYALLY_APPROVED", "TEZCATARAS_EMBER"]
ENCH_MIXED = ["SLITHER", "CORRUPTED", "PERFECT_FIT", "GOOPY", "IMBUED", "SOULS_POWER"]
CARD_DEFS = "data/defs/entities_v0.115.0/entities_eng/cards.json"


def ench_support(X, k0, n, path, chunk=1_000_000):
    """hist[card, kind id] = training rows whose card holds enchanted copies of that kind (kind-id block of compare_v1_v5.ench_block2, 1 + index in ENCH_KINDS). Cached at path (npz)."""
    import os
    if os.path.exists(path):
        z = np.load(path)
        if z["hist"].shape[0] == n:
            return z["hist"]
    hist = np.zeros((n, 22), dtype=np.int64)
    for lo in range(0, X.shape[0], chunk):
        sub = X[lo:lo + chunk].tocsc()[:, k0:k0 + n].tocoo()
        np.add.at(hist, (sub.col, np.clip(np.rint(sub.data).astype(np.int64), 0, 21)), 1)
    np.savez(path, hist=hist)
    return hist


def ench_slots(vocab, defs_path=CARD_DEFS):
    """slot[k, card] = reference slot of enchant kind k on that card, -1 = the kind cannot sit there (game text, v0.115.0 card defs). Can't-hurt kinds: one slot per kind. Mixed kinds: split by
    the card property that decides the sign - Slither by cost (0 / 1 / 2 / 3+, no X or unplayable), Corrupted by base damage (<= 7 / 8+ / variable), Perfect Fit and Imbued by type, Goopy and
    Soul's Power one slot. Applicability: damage kinds (Sharp, Instinct, Vigorous, Momentum, Corrupted, Tezcatara's Ember) on attacks, Nimble and Goopy on cards with block, Soul's Power on
    cards with Exhaust, the rest on any attack / skill / power. Cards missing from the defs get no slot."""
    D_ = {d["id"]: d for d in json.load(open(defs_path))}
    K = len(c.ENCH_KINDS); n = len(vocab["cards"]); slot = -np.ones((K, n), dtype=np.int64); names = []
    for ki, k in enumerate(c.ENCH_KINDS):
        if k not in ENCH_NEVER_WORSE and k not in ENCH_MIXED:
            continue
        sub = {}
        for ci, card in enumerate(vocab["cards"]):
            d = D_.get(card)
            if d is None or d["type"] not in ("Attack", "Skill", "Power"):
                continue
            kw = d.get("keywords") or []; dmg, blk, cost = d.get("damage"), d.get("block"), d.get("cost")
            if k in ("SHARP", "INSTINCT", "VIGOROUS", "MOMENTUM", "CORRUPTED", "TEZCATARAS_EMBER") and d["type"] != "Attack":
                continue
            if k in ("NIMBLE", "GOOPY") and not blk:
                continue
            if k == "SOULS_POWER" and "Exhaust" not in kw:
                continue
            if k == "SLITHER":
                if d.get("is_x_cost") or cost is None or cost < 0:
                    continue
                b = str(min(cost, 3))
            elif k == "CORRUPTED":
                b = "var" if dmg is None else ("low" if dmg <= 7 else "high")
            elif k in ("PERFECT_FIT", "IMBUED"):
                b = d["type"]
            else:
                b = "all"
            if b not in sub:
                sub[b] = len(names); names.append(f"{k}:{b}")
            slot[ki, ci] = sub[b]
    return slot, names


class EnchantPenalty:
    """Data-informed enchantment prior (the enchantment analogue of CopyPenalty; outstanding_experiments.md). Scores are 4 x the three milestone probabilities (set_net.milestone_logits of the
    hazard outputs: beat act 1 boss, beat act 2 boss, win), each only while that milestone is still ahead of the row's floor. Probability, not logit: a logit mean is dominated by near-certain rows
    (Goopy on seed 0: -0.30 logit but +1.5 points); the factor 4 makes a small change at p = 0.5 the same size as in logits, so 0.04 = 1 point. References come from the model itself on REAL rows: an enchanted card of a
    real row has its enchantment removed, and the per-copy lift d_real = f(row) - f(row without it) feeds a decayed running mean per reference slot (ench_slots) and head. Two terms, evaluated
    without dropout, averaged over the live (row, head) entries:
      real       on real rows, a can't-hurt kind (ENCH_NEVER_WORSE) must not lower the score: relu(-d_real - margin)
      synthetic  real rows get one copy of a card they hold (no enchanted copies yet) enchanted with a kind that can sit there. Can't-hurt kinds: d >= -margin on every placement (a game fact),
                 and d >= decay * ref - margin where the (card, kind) pair has fewer than min_rows training rows (unsupported placement). Mixed kinds (ENCH_MIXED, may be negative): on
                 unsupported placements only, |d - ref| <= band + band_rel * |ref|. Reference terms need min_obs (decayed) observations in the slot. How big a supported lift is stays with the data.
    Amount of a synthetic enchantment: the median amount of that kind in the sidecar. Call with the raw network (hazard logits), not NegView."""
    def __init__(self, vocab, net, hist, weight=1.0, rows=32, real_rows=32, decay=0.5, band=0.05, band_rel=0.5, margin=0.0, min_rows=300, min_obs=20, beta=0.998, two_sided=False):
        import set_net as sn
        self.sn = sn
        self.n, self.K = len(vocab["cards"]), len(c.ENCH_KINDS); self.c0, self.e0, self.k0 = c.CARD_COL0, net.e0, net.k0
        slot, self.names = ench_slots(vocab); S = len(self.names)
        self.slot = torch.as_tensor(slot)
        sup = np.stack([hist[:, ki + 1] >= min_rows for ki in range(self.K)])          # (K, n) supported placements
        self.app = torch.as_tensor(slot >= 0); self.unsup = torch.as_tensor((slot >= 0) & ~sup)   # placements the synthetic term tests / without data support
        self.never = torch.as_tensor([k in ENCH_NEVER_WORSE for k in c.ENCH_KINDS])
        amt = {}
        for lst in c.ench_table2().values():
            for _, k, _, am in lst:
                amt.setdefault(k, []).append(am)
        self.amt = torch.as_tensor([min(float(np.median(amt.get(k, [1.0]))) / 10.0, 1.0) for k in c.ENCH_KINDS], dtype=torch.float32)
        self.ends = torch.as_tensor(sn.ACT_ENDS, dtype=torch.float32)
        self.S, self.N = torch.zeros(S, 3), torch.zeros(S, 3)
        self.weight, self.rows, self.real_rows, self.decay, self.band, self.band_rel, self.margin, self.min_obs, self.beta = weight, rows, real_rows, decay, band, band_rel, margin, min_obs, beta
        self.calls, self.frozen, self.two_sided = 0, False, two_sided
        print(f"enchant penalty: {S} reference slots, {int(self.app.sum())} (card, kind) placements, {int(self.unsup.sum())} unsupported, {int(sup.sum())} supported (>= {min_rows} rows)", flush=True)

    def to(self, dev):
        for k in ("slot", "app", "unsup", "never", "amt", "ends", "S", "N"):
            setattr(self, k, getattr(self, k).to(dev))
        return self

    def freeze(self, S, N):
        """fixed references (measure_refs of another model): the running means are not updated any more. The live references of the first pilots fed back on themselves
        (the synthetic floor raised the lifts, which raised the references; 12.10.1.0 reached +41 win points for Clone and went NaN in epoch 6)."""
        self.S, self.N = torch.as_tensor(S, dtype=torch.float32).to(self.S.device), torch.as_tensor(N, dtype=torch.float32).to(self.N.device); self.frozen = True

    def measure_refs(self, net, X, dev, path, max_rows=1_500_000, bs=8192, seed=0):
        """per-slot, per-head mean per-copy lift of `net` (eval mode) on real training rows: one enchanted card per row has its enchantment removed (as in the real-row term),
        on up to max_rows rows holding an enchanted card of a listed kind. Cached as npz at path. Returns (S, N): sums of d * live and of live."""
        if os.path.exists(path):
            d = np.load(path); print(f"  enchant references: cache {path}", flush=True); return d["S"], d["N"]
        n, e0, k0 = self.n, self.e0, self.k0
        kid = X[:, k0:k0 + n].tocsr(); ec = X[:, e0:e0 + n].tocsr()
        has = np.flatnonzero(np.asarray((kid.multiply(ec > 0) > 0).sum(1)).ravel() > 0)
        rng = np.random.default_rng(seed); rows = np.sort(rng.choice(has, min(max_rows, len(has)), replace=False))
        S, N = torch.zeros_like(self.S), torch.zeros_like(self.N); g = torch.Generator(device="cpu").manual_seed(seed)
        was = net.training; net.eval(); t = time.time()
        with torch.no_grad():
            for i in range(0, len(rows), bs):
                x = torch.from_numpy(X[rows[i:i + bs]].toarray()).to(dev)
                kd = x[:, k0:k0 + n].round().long(); e_ = x[:, e0:e0 + n]
                m = (kd >= 1) & (kd <= self.K) & (e_ > 0); keep = m.any(1); x, m, kd, e_ = x[keep], m[keep], kd[keep], e_[keep]
                ar = torch.arange(len(x), device=dev)
                card = torch.multinomial(m.float().cpu(), 1, generator=g).squeeze(1).to(dev); kk = kd[ar, card] - 1; e = e_[ar, card]
                z = x.clone()
                z[ar, e0 + card] = 0; z[ar, e0 + n + kk] = torch.clamp(z[ar, e0 + n + kk] - e, min=0); z[ar, k0 + card] = 0; z[ar, k0 + n + card] = 0
                f1, live = self._f(net, x); f0, _ = self._f(net, z)
                d = (f1 - f0) / torch.clamp(e, min=1)[:, None]
                sl = self.slot[kk, card]; ok = sl >= 0
                S.index_add_(0, sl[ok], (d * live)[ok]); N.index_add_(0, sl[ok], live[ok])
        net.train(was)
        S, N = S.cpu().numpy(), N.cpu().numpy(); np.savez_compressed(path, S=S, N=N, names=np.array(self.names))
        print(f"  enchant references measured on {len(rows)} rows ({len(has)} holders) in {time.time() - t:.0f}s, saved {path}", flush=True)
        return S, N

    def refs(self):
        R = (self.S / torch.clamp(self.N, min=1e-6)).cpu().numpy(); N = self.N.cpu().numpy()
        return {nm: ([round(float(R[i, h]), 3) if N[i, h] > 0 else None for h in range(3)], [round(float(N[i, h]), 1) for h in range(3)]) for i, nm in enumerate(self.names)}

    def _f(self, net, z):
        fl = (z[:, len(c.CHARS)] * 50.0).round(); asc = (z[:, len(c.CHARS) + 1] * 10.0).round()
        return 4.0 * torch.sigmoid(self.sn.milestone_logits(net(z), fl, asc=asc)), (fl[:, None] <= self.ends[None, :]).float()   # (n, 3) 4 x probability, live milestones

    @staticmethod
    def _rng(dev):
        return torch.mps if dev.type == "mps" else (torch.cuda if dev.type == "cuda" else torch)

    def _pair(self, net, a, b):
        """scores of a and b in the net's current mode, with the same dropout masks for both (the generator state is replayed).
        The penalty must run in training mode: run in eval mode (the first pilot, 12-21) it shaped only the dropout-off outputs,
        which the likelihood never sees, and the net let those drift (validation win 23% predicted vs 35% observed after 3 epochs)."""
        g = self._rng(a.device); st = g.get_rng_state()
        fa, live = self._f(net, a)
        g.set_rng_state(st)
        fb, _ = self._f(net, b)
        return fa, fb, live

    def __call__(self, net, x):
        n, e0, k0 = self.n, self.e0, self.k0; dev = x.device
        pen = x.new_zeros(())
        # real rows: remove one enchanted card's enchantment
        kid = x[:, k0:k0 + n].round().long(); ec = x[:, e0:e0 + n]
        m = (kid >= 1) & (kid <= self.K) & (ec > 0)
        has = torch.nonzero(m.any(1)).squeeze(1)
        if len(has) and self.real_rows:
            r = has[torch.randperm(len(has), device=dev)[:self.real_rows]]; ar = torch.arange(len(r), device=dev)
            card = torch.multinomial(m[r].float(), 1).squeeze(1); kk = kid[r, card] - 1; e = ec[r, card]
            z = x[r].clone()
            z[ar, e0 + card] = 0; z[ar, e0 + n + kk] = torch.clamp(z[ar, e0 + n + kk] - e, min=0); z[ar, k0 + card] = 0; z[ar, k0 + n + card] = 0
            f1, f0, live = self._pair(net, x[r], z)
            d = (f1 - f0) / torch.clamp(e, min=1)[:, None]
            sl = self.slot[kk, card]; ok = sl >= 0
            if ok.any() and not self.frozen:
                self.S.mul_(self.beta); self.N.mul_(self.beta)
                self.S.index_add_(0, sl[ok], (d * live)[ok].detach()); self.N.index_add_(0, sl[ok], live[ok])
            w = live * self.never[kk].float()[:, None]
            pen = pen + (w * torch.relu(-d - self.margin)).sum() / torch.clamp(live.sum(), min=1.0)
        # synthetic: enchant one held copy, unsupported placements only
        if self.rows:
            r = torch.randperm(len(x), device=dev)[:self.rows]; xr = x[r]
            held = (xr[:, self.c0:self.c0 + n] > 0) & (xr[:, e0:e0 + n] == 0) & (xr[:, k0:k0 + n] == 0)
            cand = (held.unsqueeze(2) & self.app.T.unsqueeze(0)).flatten(1)                  # (rows, n * K)
            okr = cand.any(1)
            if okr.any():
                xr, cand = xr[okr], cand[okr]; ar = torch.arange(len(xr), device=dev)
                pick = torch.multinomial(cand.float(), 1).squeeze(1); card, kk = pick // self.K, pick % self.K
                z = xr.clone()
                z[ar, e0 + card] += 1; z[ar, e0 + n + kk] += 1; z[ar, k0 + card] = (kk + 1).to(z.dtype); z[ar, k0 + n + card] = self.amt[kk]
                f1, f0, live = self._pair(net, z, xr)
                d = f1 - f0
                sl = self.slot[kk, card]; N = self.N[sl]; ref = self.S[sl] / torch.clamp(N, min=1e-6); act = (N >= self.min_obs).float()
                nw = self.never[kk].float()[:, None]; un = self.unsup[kk, card].float()[:, None]
                if self.two_sided:   # 13.0.0 prior (2026-12-23): on an unsupported placement a can't-hurt lift stays inside the band around its frozen reference, floored at 0: [max(0, ref - w), ref + w],
                    # w = band + band_rel |ref|; a supported placement keeps the plain zero floor. The one-sided floor of 12.10.2.0 let the lifts inflate (Royally Approved +21, Clone +14 win points)
                    w_ = self.band + self.band_rel * ref.abs(); lo = torch.clamp(ref - w_, min=0)
                    zero = torch.relu(-d - self.margin)   # the game-fact floor, everywhere a reference is missing or the placement has data support
                    p_nw = un * (act * (torch.relu(lo - d - self.margin) + torch.relu(d - (ref + w_))) + (1 - act) * zero) + (1 - un) * zero
                else:
                    tgt = torch.clamp(self.decay * ref, min=0) * act * un
                    p_nw = torch.relu(tgt - d - self.margin)
                p_mx = torch.relu((d - ref).abs() - (self.band + self.band_rel * ref.abs())) * act * un
                self.last = (sl, d.detach(), ref, act, live, nw[:, 0])   # for checks
                pen = pen + (live * (nw * p_nw + (1 - nw) * p_mx)).sum() / torch.clamp(live.sum(), min=1.0)
        self.calls += 1
        if self.calls % 4000 == 0:
            print("  enchant refs (act1, act2, win):", {k: v[0] for k, v in self.refs().items()}, flush=True)
        if not torch.isfinite(pen):   # guard: a non-finite penalty is dropped for this micro-batch (the step guard in train_v12 catches the rest)
            return pen.new_zeros(())
        return self.weight * pen
