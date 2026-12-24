"""Set transformer version of the production model (V6 + upgrade flip penalty + hard copy caps), same data and recipe as train_all.py, only the network differs (set_net.SetNet).

  ../sts_cockpit_venv/bin/python -I scripts/train_set.py --save-as runs/set_V6_fliphard_s0 [--device mps] [--d 128 --layers 4] [--pool attn] [--head classifier|survival] [--lr 1e-3]

pretrain = older builds' 4-floor rows weighted max(L/4, 1), 3 epochs one cycle; finetune = every floor of the finetune training runs, 1 epoch at 0.06 x lr; epochs picked on every floor of the
validation runs. batch 2048, AdamW wd 0.01, dropout 0.1 (sts1 set model), lr 1e-3 (sts1 pilots: 3e-3 was worse). The saved file loads in interaction_bench (config arch = "set"). --head survival trains per-floor hazards (set_net.milestone_logits derives beat_act1_boss, beat_act2_boss and win from them, so the bench and the val log loss are the same as for the classifier).
Defaults here are the d64 x 2 layers of the first pilots; the chosen default is --d 128 --layers 4 --pool attn (outstanding_experiments.md).
--max-rows N (smoke test) keeps the first N rows of each set.
"""
import argparse, json, os, sys, time
import numpy as np, pandas as pd, torch
import scipy.sparse as scsp
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_v1_v5 as c
import pretrain_finetune as pf
import controls
import train_all as ta
import torch.nn.functional as F
from torch import nn
import set_net
from set_net import SetNet

D, OUT = "data", "model_objects"
LOG_EVERY = int(os.environ.get("LOG_EVERY", 500))


def mem_str():
    """process RSS and system compressed memory in MB (the leak check, outstanding_experiments.md: version upgrades and the memory leak)"""
    import psutil, subprocess
    rss = psutil.Process().memory_info().rss / 2**20; comp = float("nan")
    try:
        out = subprocess.check_output(["vm_stat"]).decode(); ps = int(out.split("page size of ")[1].split()[0])
        comp = next(int(l.split(":")[1].strip(" .")) * ps / 2**20 for l in out.splitlines() if l.startswith("Pages occupied by compressor"))
    except Exception:
        pass
    return f"rss {rss:.0f}MB compressed {comp:.0f}MB"


class StopTraining(SystemExit):
    """raised after --stop-epoch epochs of this process, so a driver can restart it with --resume (exit code 3)"""
    def __init__(self):
        super().__init__(3)


EPOCHS_THIS_PROCESS = 0   # epochs completed by this process, counted across stages (for --stop-epoch)
STOP_EPOCH = 0
ACCUM = 4   # gradient accumulation micro-batches per batch (--accum); default 4 since 2026-12-06 (user), as every chain already passed it


def make_sampler(runs, k, seed):
    """per-epoch resample: k random rows of every run (all rows of a run with fewer), each weighted rows-in-run / rows-taken so the expected loss equals the all-row loss (the pretrain stage's L/4 weights, same idea).
    Returns sample(ep) -> (sorted row indices, weights with mean 1); the draw depends only on (seed, ep), so a resumed run repeats it."""
    codes, _ = pd.factorize(runs)
    cnt = np.bincount(codes); take = np.minimum(cnt, k); start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    pos = np.arange(len(codes)) - np.repeat(start, cnt)
    keep_pos = pos < np.repeat(take, cnt)

    def sample(ep):
        o = np.lexsort((np.random.default_rng([seed, ep, 7]).random(len(codes)), codes))   # rows grouped by run, random order inside each run
        rows = np.sort(o[keep_pos]); w = (cnt / take)[codes[rows]]
        return rows, (w / w.mean()).astype(np.float32)
    return sample


def fit(net, dev, Xtr, Ytr, Xva, Yva, seed, epochs, bs, lr, wd, weights=None, penalty=None, label="", surv=None, ckpt=None, sampler=None):
    """ckpt = folder: after every epoch the weights, optimizer, scheduler, best-so-far and RNG state go to <ckpt>/<label>_epoch.pt, and a finished stage is written to <ckpt>/<label>_done.pt;
    a restarted run (--resume) skips a finished stage and continues an unfinished one at the next epoch. The epoch shuffles come from rng(seed), so skipped epochs are replayed to keep the order;
    dropout draws are not restored exactly (the torch RNG state is, on the CPU generator only), so a resumed run is close to, not bit-identical with, an uninterrupted one."""
    global EPOCHS_THIS_PROCESS
    done_path = f"{ckpt}/{label}_done.pt" if ckpt else None
    if done_path and os.path.exists(done_path):
        d_ = torch.load(done_path, map_location="cpu", weights_only=False)
        net.load_state_dict(d_["state"]); print(f"  {label}: finished stage found, skipped (best epoch {d_['best_ep']}, val {d_['best']:.4f})", flush=True)
        return d_["best_ep"], d_["best"], d_["state"]
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    n_ep = Xtr.shape[0] if sampler is None else len(sampler(0)[0])   # rows per epoch
    steps = epochs * int(np.ceil(n_ep / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    Yt = torch.from_numpy(Ytr.astype(np.float32))
    Wt = None if weights is None else torch.from_numpy(weights.astype(np.float32))
    best, best_state, best_ep = 9, None, -1
    start = 0
    ep_path = f"{ckpt}/{label}_epoch.pt" if ckpt else None
    if ep_path and os.path.exists(ep_path):
        k = torch.load(ep_path, map_location="cpu", weights_only=False)
        net.load_state_dict(k["net"]); opt.load_state_dict(k["opt"]); sched.load_state_dict(k["sched"])
        best, best_ep, best_state, start = k["best"], k["best_ep"], k["best_state"], k["epoch"] + 1
        torch.set_rng_state(k["torch_rng"])
        for _ in range(start):
            rng.permutation(n_ep)
        print(f"  {label}: resumed after epoch {k['epoch']} (best epoch {best_ep}, val {best:.4f})", flush=True)
    for ep in range(start, epochs):
        net.train(); t = time.time(); run = 0.0
        rows, wv = sampler(ep) if sampler is not None else (None, None)
        order = rng.permutation(n_ep)
        for j, i in enumerate(range(0, len(order), bs)):
            ix = np.sort(order[i:i + bs])
            wb = None if Wt is None else Wt[ix].to(dev)
            if sampler is not None:
                wb = torch.from_numpy(wv[ix]).to(dev); ix = rows[ix]
            xs = torch.from_numpy(Xtr[ix].toarray())
            opt.zero_grad(); wtot = None if wb is None else wb.sum(); lsum = 0.0
            for pi in np.array_split(np.arange(len(ix)), ACCUM):   # gradient accumulation: ACCUM micro-batches add up to the loss of the whole batch (the weighted mean is scaled by each part's share of the weight)
                x, ixp = xs[pi].to(dev), ix[pi]; wp = None if wb is None else wb[pi]
                share = len(pi) / len(ix)
                frac = share if wp is None else wp.sum() / wtot
                if surv is None:
                    loss = frac * c.masked_bce(net(x), Yt[ixp].to(dev), wp)
                    if penalty is not None:
                        loss = loss + share * penalty(net, x)
                else:   # survival: summed hazard likelihood over the floors from the current one to the last, penalty on the negated hazards (an upgrade must not raise the hazard)
                    loss = frac * surv_loss(net(x), surv[0][ixp], surv[1][ixp], surv[2][ixp], wp, dev)
                    if penalty is not None:
                        loss = loss + share * SURV_PENALTY_SCALE * penalty(NegView(net), x)
                loss.backward(); lsum += loss.item()
            opt.step(); sched.step(); loss = lsum
            run = 0.98 * run + 0.02 * loss if j else loss
            if j % LOG_EVERY == 0:
                print(f"  {label} ep {ep} step {j}/{int(np.ceil(len(order) / bs))} loss {run:.4f} {time.time() - t:.0f}s {mem_str()}", flush=True)
        pv = predict(net, dev, Xva, surv=surv is not None)
        vl = np.mean([c.metrics(Yva[Yva[:, h] >= 0, h], pv[Yva[:, h] >= 0, h])["log_loss"] for h in range(len(c.HEADS))])
        print(f"  {label} epoch {ep} every-state val log loss {vl:.4f}  {time.time() - t:.0f}s", flush=True)
        if vl < best:
            best, best_ep, best_state = vl, ep, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if ep_path and ep + 1 < epochs:
            os.makedirs(ckpt, exist_ok=True)
            torch.save(dict(epoch=ep, net={k: v.detach().cpu() for k, v in net.state_dict().items()}, opt=opt.state_dict(), sched=sched.state_dict(), best=best, best_ep=best_ep, best_state=best_state, torch_rng=torch.get_rng_state()), ep_path + ".tmp")
            os.replace(ep_path + ".tmp", ep_path)   # a crash during the write leaves the previous epoch's file intact
        EPOCHS_THIS_PROCESS += 1
        if STOP_EPOCH and EPOCHS_THIS_PROCESS >= STOP_EPOCH and ep + 1 < epochs:
            print(f"Stopped after {EPOCHS_THIS_PROCESS} epochs (--stop-epoch), restart with --resume", flush=True)
            raise StopTraining()
    net.load_state_dict(best_state)
    if done_path:
        os.makedirs(ckpt, exist_ok=True)
        torch.save(dict(state=best_state, best=best, best_ep=best_ep), done_path)
    return best_ep, best, best_state


def predict(net, dev, X, bs=8192, surv=False):
    """milestone probabilities (n, 3); for survival heads they are derived from the hazards"""
    net.eval(); out = []
    with torch.no_grad():
        for i in range(0, X.shape[0], bs):
            x = torch.from_numpy(X[i:i + bs].toarray()).to(dev); o = net(x)
            if surv:
                o = set_net.milestone_logits(o, (x[:, len(c.CHARS)] * 50.0).round(), asc=(x[:, len(c.CHARS) + 1] * 10.0).round())
            out.append(torch.sigmoid(o).cpu().numpy())
    return np.concatenate(out)


SURV_PENALTY_SCALE = 3.0   # the summed survival likelihood is about this many times the size of the mean milestone BCE, so the flip penalty is scaled to keep its relative strength


class NegView(nn.Module):
    """hazard logits negated, so controls.UpgradePenalty (plain must not score higher than upgraded) reads them as win-like scores"""
    def __init__(self, net):
        super().__init__(); self.net = net

    def forward(self, x):
        return -self.net(x)


def stream_rows(path, vocab, ver, keep=None):
    """like train_all.stream_runs but with a feature version, and per row whether the compass is held (survival targets need the run's compass flag)"""
    Xs, Ys, runs, comp = [], [], [], []
    for ch in pf.chunks(path):
        if keep is not None:
            ch = ch[ch["run_hash"].isin(keep)]
        if not len(ch):
            continue
        Xs.append(c.design(ch, ver, vocab, "ann")); Ys.append(ch[c.HEADS].values.astype(np.int8)); runs.append(ch["run_hash"].values); comp.append(c.has_compass(ch))
        print(f"  {sum(x.shape[0] for x in Xs)} rows", flush=True)
    return scsp.vstack(Xs).tocsr(), np.vstack(Ys), np.concatenate(runs), np.concatenate(comp)


def surv_targets(X, runs, L, win, comp=None):
    """per row: current floor, last floor to count (capped at N_FLOORS - 1), and whether the run died on it (a win or a capped run is censored)"""
    f = np.rint(np.asarray(X[:, len(c.CHARS)].todense()).ravel() * 50.0).astype(np.int64)
    last = pd.Series(runs).map(L).values.astype(np.int64); w = pd.Series(runs).map(win).values.astype(np.int64)
    if comp is not None:   # V7: the last floor on the canonical scale of the compass runs (any row of the run holds the compass), act of the last floor from its raw number
        cr = pd.Series(comp).groupby(runs).transform("max").values
        act = np.where(last <= 17, 1, np.where(last <= 33 + 2 * cr, 2, 3))
        last = c.canonical_floor(last, act, cr)
    end = np.minimum(last, set_net.N_FLOORS - 1)
    died = ((w == 0) & (last <= set_net.N_FLOORS - 1)).astype(np.float32)
    f = np.minimum(f, end)   # rows beyond the cap count nothing but their own floor
    return torch.from_numpy(f), torch.from_numpy(end), torch.from_numpy(died)


def surv_loss(z, f, end, died, w, dev):
    """discrete-time survival likelihood: for floors g from the current one to the last, BCE of the hazard against (died and g is the last floor)"""
    g = torch.arange(z.shape[1], device=dev)[None]
    f, end, died = f.to(dev)[:, None], end.to(dev)[:, None], died.to(dev)[:, None]
    m = ((g >= f) & (g <= end)).float()
    y = ((g == end).float() * died)
    l = (F.binary_cross_entropy_with_logits(z, y, reduction="none") * m).sum(1)
    return (l * w).sum() / w.sum() if w is not None else l.mean()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--save-as", required=True, help="path under model_objects/ without .pt")
    ap.add_argument("--device", default="auto", help="auto = mps if available, else cpu")
    ap.add_argument("--d", type=int, default=64); ap.add_argument("--layers", type=int, default=2); ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1); ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--pre-epochs", type=int, default=ta.CFG["pre_epochs"]); ap.add_argument("--ft-epochs", type=int, default=ta.CFG["ft_epochs"])
    ap.add_argument("--variant", default="fliphard", choices=list(ta.VARIANTS)); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pool", default="attn", choices=["mean", "sum", "attn"], help="attn is the default since 2026-11-26 (see outstanding_experiments.md)")
    ap.add_argument("--features", default="V6", choices=["V6", "V7", "V8", "V9", "V10"], help="V10 = V9 + held potions (potions are tokens of the set; unknown after the first inconsistent floor); V7 = V6 + second act-3 boss + canonical floor (Golden Compass); V8 = V7 + card enchantments; V9 = V8 + the kind and amount of the enchantment on each card")
    ap.add_argument("--head", default="classifier", choices=["classifier", "survival"], help="classifier: three milestone sigmoids; survival: per-floor hazards (set_net.N_FLOORS), milestones derived")
    ap.add_argument("--ft-ratio", type=float, default=None, help="finetune lr = lr x this (default train_all.CFG ft_ratio, 0.06)")
    ap.add_argument("--ft-dropout", type=float, default=None, help="dropout probability of every Dropout layer during the FINETUNE stage only (default: unchanged, = --dropout). Saved config keeps the pretrain value: dropout is inactive at inference")
    ap.add_argument("--pre-wd", type=float, default=None, help="AdamW weight decay of the PRETRAIN stage (default train_all.CFG wd, 0.01)")
    ap.add_argument("--ft-wd", type=float, default=None, help="AdamW weight decay of the finetune stage (default train_all.CFG wd, 0.01)")
    ap.add_argument("--accum", type=int, default=4, help="gradient accumulation: every batch (train_all.CFG bs, 2048) is run as this many micro-batches whose gradients add up to the same update. GPU memory scales with micro-batch x d (about 8 GB at 2048 x 128 on this 18 GB Mac), so d256 needs --accum 4, d512 --accum 8")
    ap.add_argument("--ft-sample", type=int, default=0, help="finetune stage: draw this many random floors of every run afresh each epoch (weights rows-in-run / rows-taken) instead of using every floor; 0 = every floor, as before. --ft-epochs then counts these short epochs")
    ap.add_argument("--pre-include-finetune", action="store_true", help="the pretrain stage also gets the 4-floor rows of the finetune TRAIN runs (never validation or test runs), so that tokens that exist only in the newest builds (FOOL, its cards, new relics) are trained at full learning rate, not only at the finetune stage's low one (added 2026-12-04, V11)")
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--censor-abandons", action="store_true", help="treat abandoned runs as unfinished (censored) instead of as losses: no death on their last floor in the survival loss, only reached milestones as labels, and they are left out of the validation metric (the test set has none)")
    ap.add_argument("--resume", action="store_true", help="continue from the checkpoints of --save-as (<save-as>_ckpt/): finished stages are skipped, an unfinished one resumes at its next epoch. Without it old checkpoints are ignored and overwritten")
    ap.add_argument("--stop-epoch", type=int, default=0, help="exit cleanly (code 3) after this many epochs of this process, then restart with --resume; 0 = run to the end (a driver loop bounds the memory growth of a long run)")
    a = ap.parse_args()
    global STOP_EPOCH, ACCUM
    STOP_EPOCH = a.stop_epoch; ACCUM = a.accum
    ckpt = f"{OUT}/{a.save_as}_ckpt"
    if not a.resume and os.path.isdir(ckpt):
        for f in os.listdir(ckpt):   # a fresh run must not pick up an older run's files
            if f.endswith(("_epoch.pt", "_done.pt", ".tmp")):
                os.remove(f"{ckpt}/{f}")
    dev = torch.device("mps" if a.device == "auto" and torch.backends.mps.is_available() else ("cpu" if a.device == "auto" else a.device))
    print("device", dev, flush=True)
    d = c.load(); vocab = json.load(open(pf.VOCAB))
    sp_ = pd.read_csv(f"{D}/splits/split.csv.gz", usecols=["run_hash", "floors", "win", "abandoned"]).set_index("run_hash")
    L, WIN, ABN = sp_["floors"], sp_["win"], sp_["abandoned"]
    if a.censor_abandons:   # an abandoned run is an unfinished run, not a loss (2026-11-29): the survival loss gets no death on its last floor, the milestone labels keep only the milestones it reached
        WIN = WIN.where(ABN == 0, 1)   # win is only used for the death flag of the survival targets: 1 = censored at the last floor

        def censor(Y, runs, all_unknown=False):
            ab = pd.Series(runs).map(ABN).fillna(0).values == 1
            Y = Y.copy(); Y[ab] = -1 if all_unknown else np.where(Y[ab] == 1, 1, -1)
            print(f"  censored {int(ab.sum())} rows of abandoned runs", flush=True)
            return Y
    else:
        censor = lambda Y, runs, all_unknown=False: Y
    train_runs, val_runs = set(d["train"]["run_hash"]), set(d["val"]["run_hash"])
    if a.max_rows:
        train_runs = set(list(train_runs)[:max(a.max_rows // 30, 10)]); val_runs = set(list(val_runs)[:max(a.max_rows // 60, 10)])
    print("pretrain rows", flush=True)
    Xp, Yp, rp, cp = stream_rows(pf.PRE, vocab, a.features) if not a.max_rows else first_rows(pf.PRE, vocab, a.max_rows, a.features)
    if a.pre_include_finetune:
        print("pretrain extra: finetune-train runs, 4 floors per run", flush=True)
        Xq, Yq, rq, cq = stream_rows(f"{D}/snapshots/finetune.csv.gz", vocab, a.features, train_runs)
        Xp, Yp, rp, cp = scsp.vstack([Xp, Xq]).tocsr(), np.vstack([Yp, Yq]), np.concatenate([rp, rq]), np.concatenate([cp, cq])
        print(f"pretrain rows now {Xp.shape[0]} ({Xq.shape[0]} from finetune-train runs)", flush=True)
    wp = np.maximum(pd.Series(rp).map(L).values / 4.0, 1.0); wp = (wp / wp.mean()).astype(np.float32)
    print("finetune all-floor rows", flush=True)
    Xa, Ya, ra, ca = stream_rows(f"{D}/snapshots/finetune_all.csv.gz", vocab, a.features, train_runs | val_runs)
    is_val = pd.Series(ra).isin(val_runs).values
    Xva, Yva, Xtr, Ytr = Xa[is_val], Ya[is_val], Xa[~is_val], Ya[~is_val]
    Yp, Ytr = censor(Yp, rp), censor(Ytr, ra[~is_val])
    Yva = censor(Yva, ra[is_val], all_unknown=True)   # validation like the test set: finished runs only
    sv_tr = sv_va = sv_pre = None
    if a.head == "survival":
        cc = (lambda x: x) if a.features in ("V7", "V8", "V9", "V10") else (lambda x: None)
        sv_pre = surv_targets(Xp, rp, L, WIN, cc(cp))
        sv_tr = surv_targets(Xtr, ra[~is_val], L, WIN, cc(ca[~is_val])); sv_va = None
    del Xa
    print("pretrain", Xp.shape, "finetune train", Xtr.shape, "val", Xva.shape, flush=True)
    flip, capped = ta.VARIANTS[a.variant]
    caps = (controls.load_caps(vocab, controls.HARD_CAPS, default=[99, 99]) if capped == "hard" else controls.load_caps(vocab)) if capped else None
    n_cards, n_relics = len(vocab["cards"]), len(vocab["relics"])
    net = SetNet(Xp.shape[1], n_cards, n_relics, a.d, a.layers, a.heads, a.dropout, pool=a.pool, n_out=(set_net.N_FLOORS if a.head == "survival" else set_net.N_HEADS), n_ench=(len(c.ENCH_KINDS) if a.features in ("V8", "V9", "V10") else 0), n_ek=(n_cards if a.features in ("V9", "V10") else 0), n_pot=(c.n_pot_cols() if a.features == "V10" else 0)).to(dev)
    if a.head == "survival":
        net.linear.bias.data.fill_(-3.5)   # start near the average per-floor hazard (about 3%)
    if caps is not None:
        net.set_caps(*caps)
    penalty = controls.UpgradePenalty(vocab) if flip else None
    if penalty is not None:   # its index tensors live on the CPU, move them with the batch
        penalty.allowed = penalty.allowed.to(dev)
    print("parameters", sum(p.numel() for p in net.parameters()), flush=True)
    cfg = ta.CFG; tag = f"set {a.features} seed {a.seed} {a.variant} {a.head}"
    t = time.time()
    ep1, vl1, state0 = fit(net, dev, Xp, Yp, Xva, Yva, a.seed, a.pre_epochs, cfg["bs"], a.lr, (a.pre_wd if a.pre_wd is not None else cfg["wd"]), wp, penalty, "pretrain", sv_pre, ckpt)
    print(f"{tag} pretrain: best epoch {ep1} every-state val {vl1:.4f}  {time.time() - t:.0f}s", flush=True)
    t = time.time()
    if a.ft_dropout is not None:
        for m_ in net.modules():
            if isinstance(m_, torch.nn.Dropout):
                m_.p = a.ft_dropout
        print(f"  finetune dropout set to {a.ft_dropout}", flush=True)
    ep, vl, s = fit(net, dev, Xtr, Ytr, Xva, Yva, a.seed, a.ft_epochs, cfg["bs"], a.lr * (a.ft_ratio if a.ft_ratio is not None else cfg["ft_ratio"]), (a.ft_wd if a.ft_wd is not None else cfg["wd"]), None, penalty, "finetune", sv_tr, ckpt, make_sampler(ra[~is_val], a.ft_sample, a.seed) if a.ft_sample else None)
    print(f"{tag} finetune (all floors): every-state val {vl:.4f}  {time.time() - t:.0f}s", flush=True)
    path = f"{OUT}/{a.save_as}.pt"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(dict(state=s, config=dict(cfg, features=a.features, seed=a.seed, variant=a.variant, arch="set", d=a.d, layers=a.layers, heads=a.heads, dropout=a.dropout, lr=a.lr, pool=a.pool, head=a.head, n_out=(set_net.N_FLOORS if a.head == "survival" else set_net.N_HEADS), p3b=set_net.P_3B, n_ench=(len(c.ENCH_KINDS) if a.features in ("V8", "V9", "V10") else 0), n_ek=(n_cards if a.features in ("V9", "V10") else 0), n_pot=(c.n_pot_cols() if a.features == "V10" else 0), pot_vocab=(c.pot_vocab() if a.features == "V10" else []), n_cards=n_cards, n_relics=n_relics),
                    n_in=Xp.shape[1], vocab=vocab, heads=c.HEADS, chars=c.CHARS, val_log_loss=vl, caps=caps), path)
    print("saved", path, flush=True)


def first_rows(path, vocab, n, ver="V6"):
    Xs, Ys, runs, comp, tot = [], [], [], [], 0
    for ch in pf.chunks(path, 50_000):
        Xs.append(c.design(ch, ver, vocab, "ann")); Ys.append(ch[c.HEADS].values.astype(np.int8)); runs.append(ch["run_hash"].values); comp.append(c.has_compass(ch))
        tot += len(ch)
        if tot >= n:
            break
    import scipy.sparse as sp
    return sp.vstack(Xs).tocsr(), np.vstack(Ys), np.concatenate(runs), np.concatenate(comp)


if __name__ == "__main__":
    main()
