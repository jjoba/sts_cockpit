"""Which input channel makes the shared copy-count curve? Inference-only ablation of SetNet's three paths that see a card's count (win head, ensemble of members).
 token  : the count embedding on the card's own token (self.count)
 size   : deck size (cards.sum()) fed to the readout (size/30, log1p(size)/3)
 linear : the linear path over raw count columns
Each ablation freezes that channel at its k=0/1 value while the others still see k copies. Output data/bench/v12_copy_probe/channel_ablation.csv/.png"""
import argparse, glob, os, sys
import numpy as np, pandas as pd, scipy.sparse as sp, torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import compare_v1_v5 as c, set_net, train_set as ts
from eval_v12 import load_member
D = "data"; OUT = f"{D}/bench/v12_copy_probe"; MAXK = 8
ap = argparse.ArgumentParser(); ap.add_argument("--members", required=True); ap.add_argument("--cards", type=int, default=150); ap.add_argument("--ctx", type=int, default=100); a = ap.parse_args()
dev = torch.device("cpu"); members = [load_member(m, dev) for m in a.members.split(",")]; vocab = members[0][1]; n = len(vocab["cards"]); c0 = c.CARD_COL0; nch = len(c.CHARS)


def run(net, x, ci, base_size, freeze):
    """copy of SetNet.forward/_chunk with the chosen channels frozen; ci = probed card index"""
    eb, x = x[:, -net.n_eb:], x[:, :-net.n_eb]
    x = net._caps(x)
    xl = x.clone()
    if "linear" in freeze:
        xl[:, c0 + ci] = 1.0
    nn_, r0 = net.n, net.r0
    cards, ups, relics = x[:, net.c0:net.u0], x[:, net.u0:r0], x[:, r0:r0 + net.m]
    pots = x[:, net.p0:net.p0 + net.n_pv]; held = torch.cat([cards, relics, pots], 1); zp = torch.zeros_like(pots)
    kk = max(1, min(net.k, int((held > 0).sum(1).max())))
    val, idx = torch.topk((held > 0).to(x.dtype), kk, dim=1); valid = val > 0
    cnt = torch.clamp(held.gather(1, idx).round().long(), 0, 9)
    if "token" in freeze:
        cnt = torch.where(idx == ci, torch.ones_like(cnt), cnt)
    upc = torch.clamp(torch.cat([ups, torch.zeros_like(relics), zp], 1).gather(1, idx).round().long(), 0, 9)
    floor = torch.clamp((x[:, nch] * 50.0).round().long(), 0, 63)
    rest = x[:, r0 + net.m:net.e0]
    rest = torch.cat([rest, x[:, net.e0 + nn_:net.e0 + nn_ + net.n_ench]], 1)
    ctx = net.ctx(torch.cat([x[:, :nch], x[:, nch + 1:net.c0], rest], 1)) + net.floor_emb(floor) + net.eb_ctx(eb)
    emb = net.item(idx) + net.count(cnt) + net.up(upc)
    enc = torch.clamp(torch.cat([x[:, net.e0:net.e0 + nn_], torch.zeros_like(relics), zp], 1).gather(1, idx).round().long(), 0, 9); emb = emb + net.enc(enc)
    kid = torch.clamp(torch.cat([x[:, net.k0:net.k0 + nn_], torch.zeros_like(relics), zp], 1).gather(1, idx).round().long(), 0, 21)
    am = torch.cat([x[:, net.k0 + nn_:net.k0 + 2 * nn_], torch.zeros_like(relics), zp], 1).gather(1, idx).unsqueeze(-1)
    emb = emb + net.kind(kid) + net.amt(am) + net.eb_tok(eb).unsqueeze(1)
    t = net.phi(emb); h = torch.cat([ctx.unsqueeze(1), t], 1); ok = torch.cat([torch.ones_like(valid[:, :1]), valid], 1)
    bias = ((~ok).to(x.dtype) * -1e4).unsqueeze(1).unsqueeze(1)
    for blk in net.blocks:
        h = blk(h, bias)
    h = net.ln(h)
    sc = torch.einsum("qd,bnd->bqn", net.query, net.pk(h[:, 1:])) * (h.shape[-1] ** -0.5); sc = sc.masked_fill(~ok[:, None, 1:], -1e4)
    pooled = torch.einsum("bqn,bnd->bqd", torch.softmax(sc, -1), h[:, 1:]).flatten(1)
    size = base_size if "size" in freeze else cards.sum(1, keepdim=True)
    rd = net.read(torch.cat([h[:, 0], pooled, size / 30.0, torch.log1p(size) / 3.0], 1))
    out = net.linear(xl[:, :net.k0]) + net.floor_bias(floor) + rd + net.eb_lin(eb)
    return out


X = sp.load_npz(sorted(glob.glob(f"{D}/snapshots/cache/val_V12_*_X.npz"))[0]).tocsr()
cnt = X[:, c0:c0 + n].tocsc(); floor = np.rint(np.asarray(X[:, nch].todense()).ravel() * 50).astype(int); char = np.asarray(X[:, :nch].argmax(1)).ravel()
rng = np.random.default_rng(0); inwin = (floor >= 10) & (floor <= 40)
sup = np.asarray((cnt >= 2).sum(0)).ravel(); cards = [i for i in np.argsort(-sup) if sup[i] >= 190 and not vocab["cards"][i].startswith(("STRIKE_", "DEFEND_"))][:a.cards]
modes = {"baseline": (), "freeze token count": ("token",), "freeze deck size": ("size",), "freeze linear path": ("linear",), "freeze all three": ("token", "size", "linear")}
acc = {m: [] for m in modes}
for ci in cards:
    has = np.asarray((cnt[:, ci] >= 1).todense()).ravel() > 0
    chs = [ch for ch in range(nch) if (has & (char == ch)).sum() >= 0.03 * (char == ch).sum()]
    cand = np.flatnonzero(inwin & ~has & np.isin(char, chs))
    if len(cand) < 50 or not chs:
        continue
    sel = rng.choice(cand, min(a.ctx, len(cand)), replace=False); base = X[sel].toarray(); L = len(sel)
    zs = {m: np.zeros((MAXK + 1, L)) for m in modes}
    for k in range(MAXK + 1):
        x = base.copy(); x[:, c0 + ci] = k; xt = torch.from_numpy(x)
        bs = torch.from_numpy(base[:, c0:c0 + n].sum(1, keepdims=True))
        fl = xt[:, nch].mul(50).round(); asc = xt[:, nch + 1].mul(10).round()
        for m, fr in modes.items():
            with torch.no_grad():
                ps = [torch.sigmoid(set_net.milestone_logits(run(net, xt, ci, bs, fr), fl, asc=asc))[:, 2].numpy() for net, _ in members]
            p = np.clip(np.mean(ps, 0), 1e-6, 1 - 1e-6); zs[m][k] = np.log(p / (1 - p))
    for m in modes:
        acc[m].append(zs[m].mean(1))
    print(vocab["cards"][ci], flush=True)
res = {m: np.mean(v, 0) for m, v in acc.items()}
df = pd.DataFrame({m: np.diff(v) for m, v in res.items()}, index=range(1, MAXK + 1)); df.index.name = "copy"; df.to_csv(f"{OUT}/channel_ablation.csv"); print(df.round(3))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(figsize=(8, 4.5))
for m, col in zip(modes, ["k", "#c0392b", "#2980b9", "#27ae60", "#999"]):
    ax.plot(df.index, df[m], marker="o", label=m, color=col, lw=2.2 if m == "baseline" else 1.4, ls="-" if m != "freeze all three" else "--")
ax.axhline(0, color="k", lw=.5); ax.set_xlabel("k-th plain copy added"); ax.set_ylabel("mean marginal win log-odds"); ax.legend(fontsize=8); ax.grid(alpha=.25)
ax.set_title(f"Which channel carries the shared copy curve? ({len(acc['baseline'])} cards x {a.ctx} decks)"); fig.savefig(f"{OUT}/channel_ablation.png", dpi=140, bbox_inches="tight")
