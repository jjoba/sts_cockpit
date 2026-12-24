"""V12 training (2026-12-06): ONE stage on every build, build era + per-build delta inputs, no pretrain / finetune.

  ../sts_cockpit_venv/bin/python -I scripts/train_v12.py --prepare                      # vocabulary (v12_vocab.json) + cached design matrices of train and val (once, about 30 min)
  ../sts_cockpit_venv/bin/python -I scripts/train_v12.py --save-as runs/set_V12_s0 --seed 0 [--epochs 10] [--resume --stop-epoch 2]

Data: data/splits/split.csv.gz (make_split.py split12: 80 / 10 / 10 by run, stratified by build x ascension x character) and the snapshots train.csv.gz / val.csv.gz (8 stored floors per run, make_snapshots.py).
Every epoch draws --k (4) of the stored floors of every run afresh; a row stands for L / k floors of its run (L = floors played), so the expected loss is the all-floor loss, as in the earlier recipe.
Model: SetNet d128 x 4 layers, attention pooling, per-floor survival hazards (set_net.N_FLOORS), upgrade flip penalty + hard copy caps (variant fliphard), features V12 (V9 + Doormaker column + the build block:
one-hot build era and one-hot build, compare_v1_v5.era_block). The build block enters as an era shift plus a per-build delta that is pulled toward 0 by --build-l2 x sum of squares (set_net.SetNet.build_penalty).
Abandoned runs are in train and val: censored (only the milestones they reached are labels, no death on their last floor in the survival loss). Validation: every-state weighted (row weight L / stored rows of its run);
the epoch is chosen by the mean milestone log loss over FINISHED val runs (an abandon has no unbiased binary label); the weighted survival (hazard) loss over ALL val runs, abandons included, is logged next to it.
AdamW wd 0.01, one-cycle learning rate over all epochs, batch 2048 in --accum micro-batches (default 4), dropout 0.1, lr 1e-3, 10 epochs (recipe E's pretrain length). The cache is rebuilt when the vocabulary or the snapshot file changes."""
import argparse, hashlib, json, os, sys, time
import numpy as np, pandas as pd, scipy.sparse as scsp, torch
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import compare_v1_v5 as c
import train_all as ta
import controls, set_net, build_eras, mod_ids
import train_set as ts
import pretrain_finetune as pf
from set_net import SetNet

D, OUT = "data", "model_objects"
VOCAB12 = f"{D}/v12_vocab.json"
CACHE = f"{D}/snapshots/cache"
SNAP = {"train": f"{D}/snapshots/train.csv.gz", "val": f"{D}/snapshots/val.csv.gz", "mp": f"{D}/snapshots/mp_pretrain.csv.gz"}   # mp: co-op players spoofed as solo runs (scripts/mp_as_solo.py), only used with --train-data mp
K_STORED = 8
FEATURES = "V13"   # V12 + the Dread flag (2026-12-23); V12 models keep features "V12" in their config and are scored with it


# ---------------------------------------------------------------- vocabulary and cached design matrices
def prepare_vocab():
    """cards / relics in at least MIN_VOCAB_ROWS train snapshot rows (no mod ids), builds with at least build_eras.MIN_BUILD_RUNS train runs"""
    cnt = {k: Counter() for k in ["relics", "cards"]}
    n = 0
    for ch in pf.chunks(SNAP["train"]):
        for k in cnt:
            for t in ch[k]:
                cnt[k].update(set(t))
        n += len(ch); print(f"  vocab pass {n} rows", flush=True)
    vocab = {k: sorted(i for i, v in cnt[k].items() if v >= c.MIN_VOCAB_ROWS and not mod_ids.is_mod(i)) for k in cnt}   # mod / test ids out (mod_ids.py, 2026-12-11)
    sp_ = pd.read_csv(f"{D}/splits/split.csv.gz", usecols=["build_id", "split"])
    bc = sp_[sp_["split"] == "train"]["build_id"].value_counts()
    vocab["builds"] = sorted((b for b, v in bc.items() if v >= build_eras.MIN_BUILD_RUNS), key=build_eras.vkey)
    vocab["era_from"] = build_eras.CURRENT_FROM   # the era table travels with the vocabulary (and the saved model), see build_eras.table
    json.dump(vocab, open(VOCAB12, "w"))
    print({k: len(v) for k, v in vocab.items()}, "builds:", vocab["builds"], flush=True)
    return vocab


def _fp(vocab, path):
    h = hashlib.md5(json.dumps(vocab, sort_keys=True).encode()).hexdigest()[:8]
    return f"{h}_{int(os.path.getmtime(path))}_{os.path.getsize(path)}"


def load_rows(split, vocab, max_rows=0):
    """design matrix (CSR), labels, run hashes, compass flags of a snapshot file; cached as .npz per (vocabulary, snapshot file)"""
    path = SNAP[split]
    base = f"{CACHE}/{split}_{FEATURES}_{_fp(vocab, path)}" + (f"_max{max_rows}" if max_rows else "")
    if os.path.exists(base + "_X.npz"):
        X = scsp.load_npz(base + "_X.npz"); m = np.load(base + "_meta.npz", allow_pickle=True)   # older caches hold the run hashes as an object array
        print(f"  {split}: cache {base} {X.shape}", flush=True)
        return X, m["Y"], np.asarray(m["runs"], dtype="U16"), m["comp"]
    Xs, Ys, runs, comp, tot = [], [], [], [], 0
    for ch in pf.chunks(path):
        Xs.append(c.design(ch, FEATURES, vocab, "ann")); Ys.append(ch[c.HEADS].values.astype(np.int8)); runs.append(np.array(ch["run_hash"].tolist(), dtype="U16")); comp.append(c.has_compass(ch))
        tot += len(ch); print(f"  {split}: {tot} rows", flush=True)
        if max_rows and tot >= max_rows:
            break
    X = scsp.vstack(Xs).tocsr(); Y = np.vstack(Ys); r = np.concatenate(runs); cp = np.concatenate(comp)
    os.makedirs(CACHE, exist_ok=True)
    for f in os.listdir(CACHE):   # an older cache of the same split is not needed any more
        if f.startswith(f"{split}_{FEATURES}_") and not f.startswith(os.path.basename(base)) and not max_rows:
            os.remove(f"{CACHE}/{f}")
    scsp.save_npz(base + "_X.npz", X, compressed=False); np.savez(base + "_meta.npz", Y=Y, runs=r, comp=cp)
    return X, Y, r, cp


# ---------------------------------------------------------------- sampler, evaluation
def make_sampler12(runs, L, k, seed):
    """per-epoch draw of k stored rows of every run (all rows of a run with fewer); a row stands for L_run / rows-taken floors of its run (mean weight 1). Depends only on (seed, epoch)."""
    codes, uniq = pd.factorize(runs)
    cnt = np.bincount(codes); take = np.minimum(cnt, k); start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    pos = np.arange(len(codes)) - np.repeat(start, cnt)
    keep_pos = pos < np.repeat(take, cnt)
    Lr = pd.Series(uniq).map(L).values.astype(np.float64)
    wrun = Lr / take

    def sample(ep):
        o = np.lexsort((np.random.default_rng([seed, ep, 7]).random(len(codes)), codes))
        rows = np.sort(o[keep_pos]); w = wrun[codes[rows]]
        return rows, (w / w.mean()).astype(np.float32)
    return sample


def val_weights(runs, L):
    codes, uniq = pd.factorize(runs)
    cnt = np.bincount(codes)
    return (pd.Series(uniq).map(L).values.astype(np.float64) / cnt)[codes].astype(np.float32)


def evaluate(net, dev, X, Y, sv, w, bs=8192):
    """(mean weighted milestone log loss over FINISHED runs and the three heads, per-head list, weighted survival loss over every row incl. abandons)"""
    net.eval(); P, sl, sw = [], 0.0, 0.0
    f_all, end_all, died_all = sv
    with torch.no_grad():
        for i in range(0, X.shape[0], bs):
            x = torch.from_numpy(X[i:i + bs].toarray()).to(dev); z = net(x)
            P.append(torch.sigmoid(set_net.milestone_logits(z, (x[:, len(c.CHARS)] * 50.0).round(), asc=(x[:, len(c.CHARS) + 1] * 10.0).round())).cpu().numpy())
            wb = torch.from_numpy(w[i:i + bs]).to(dev)
            sl += float(ts.surv_loss(z, f_all[i:i + bs], end_all[i:i + bs], died_all[i:i + bs], wb, dev)) * float(wb.sum()); sw += float(wb.sum())
    P = np.concatenate(P); per = []
    for h in range(3):
        k = Y[:, h] >= 0
        p = np.clip(P[k, h], 1e-6, 1 - 1e-6); y = Y[k, h]; ww = w[k]
        per.append(float(-(ww * (y * np.log(p) + (1 - y) * np.log(1 - p))).sum() / ww.sum()))
    return float(np.mean(per)), per, sl / sw


# ---------------------------------------------------------------- the training stage
def fit12(net, dev, a, Xtr, Ytr, sv_tr, sampler, Xva, Yva, sv_va, wva, penalty, ckpt):
    done_path = f"{ckpt}/done.pt"
    if os.path.exists(done_path):
        d_ = torch.load(done_path, map_location="cpu", weights_only=False)
        net.load_state_dict(d_["state"]); print(f"  finished stage found, skipped (best epoch {d_['best_ep']}, val {d_['best']:.4f})", flush=True)
        return d_["best_ep"], d_["best"], d_["state"]
    torch.manual_seed(a.seed); rng = np.random.default_rng(a.seed)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=a.wd)
    n_ep = len(sampler(0)[0]); bs = ta.CFG["bs"]
    steps = a.epochs * int(np.ceil(n_ep / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps, pct_start=0.1)
    best, best_state, best_ep, start = 9.0, None, -1, 0
    ep_path = f"{ckpt}/epoch.pt"
    if os.path.exists(ep_path):
        k = torch.load(ep_path, map_location="cpu", weights_only=False)
        net.load_state_dict(k["net"]); opt.load_state_dict(k["opt"]); sched.load_state_dict(k["sched"])
        best, best_ep, best_state, start = k["best"], k["best_ep"], k["best_state"], k["epoch"] + 1
        torch.set_rng_state(k["torch_rng"])
        for _ in range(start):
            rng.permutation(n_ep)
        print(f"  resumed after epoch {k['epoch']} (best epoch {best_ep}, val {best:.4f})", flush=True)
    for ep in range(start, a.epochs):
        net.train(); t = time.time(); run = 0.0; gmax = 0.0; skipped = 0
        rows, wv = sampler(ep)
        order = rng.permutation(n_ep)
        for j, i in enumerate(range(0, len(order), bs)):
            ix = np.sort(order[i:i + bs])
            wb = torch.from_numpy(wv[ix]).to(dev); ix = rows[ix]
            xs = torch.from_numpy(Xtr[ix].toarray())
            opt.zero_grad(); wtot = wb.sum(); lsum = 0.0
            for pi in np.array_split(np.arange(len(ix)), ts.ACCUM):   # gradient accumulation: the micro-batches add up to the loss of the whole batch
                x, ixp = xs[pi].to(dev), ix[pi]; wp = wb[pi]
                share = len(pi) / len(ix); frac = wp.sum() / wtot
                loss = frac * ts.surv_loss(net(x), sv_tr[0][ixp], sv_tr[1][ixp], sv_tr[2][ixp], wp, dev)
                if penalty is not None:
                    loss = loss + share * ts.SURV_PENALTY_SCALE * penalty(ts.NegView(net), x)
                if a.cpen is not None and j % a.dup_every == 0:
                    loss = loss + share * ts.SURV_PENALTY_SCALE * a.cpen(ts.NegView(net), x)
                if getattr(a, "epen", None) is not None and j % a.ench_every == 0:
                    loss = loss + share * ts.SURV_PENALTY_SCALE * a.epen(net, x)
                loss.backward(); lsum += loss.item()
            if net.n_build and a.build_l2 > 0:
                (a.build_l2 * net.build_penalty()).backward()
            gn = float(torch.nn.utils.clip_grad_norm_(net.parameters(), a.clip_norm if a.clip_norm > 0 else float("inf")))
            if np.isfinite(gn):
                opt.step(); gmax = max(gmax, gn)
            else:   # skipped step (non-finite gradient): the weights stay finite
                opt.zero_grad(); skipped += 1
            sched.step()
            run = 0.98 * run + 0.02 * lsum if (j and np.isfinite(lsum)) else (lsum if j == 0 else run)
            if j % ts.LOG_EVERY == 0:
                print(f"  ep {ep} step {j}/{int(np.ceil(len(order) / bs))} loss {run:.4f} {time.time() - t:.0f}s {ts.mem_str()} grad norm max {gmax:.2f} skipped {skipped}", flush=True); gmax = 0.0
        vl, per, vs = evaluate(net, dev, Xva, Yva, sv_va, wva)
        print(f"  epoch {ep} every-state val: milestone log loss {vl:.4f} (act1 {per[0]:.4f} act2 {per[1]:.4f} win {per[2]:.4f}), survival loss all runs {vs:.4f}  {time.time() - t:.0f}s", flush=True)
        if vl < best:
            best, best_ep, best_state = vl, ep, {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
        if ep + 1 < a.epochs:
            os.makedirs(ckpt, exist_ok=True)
            torch.save(dict(epoch=ep, net={k: v.detach().cpu() for k, v in net.state_dict().items()}, opt=opt.state_dict(), sched=sched.state_dict(), best=best, best_ep=best_ep, best_state=best_state, torch_rng=torch.get_rng_state()), ep_path + ".tmp")
            os.replace(ep_path + ".tmp", ep_path)
        ts.EPOCHS_THIS_PROCESS += 1
        if ts.STOP_EPOCH and ts.EPOCHS_THIS_PROCESS >= ts.STOP_EPOCH and ep + 1 < a.epochs:
            print(f"Stopped after {ts.EPOCHS_THIS_PROCESS} epochs (--stop-epoch), restart with --resume", flush=True)
            raise ts.StopTraining()
    net.load_state_dict(best_state)
    os.makedirs(ckpt, exist_ok=True)
    torch.save(dict(state=best_state, best=best, best_ep=best_ep), done_path)
    return best_ep, best, best_state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prepare", action="store_true", help="build the vocabulary and the cached design matrices, then stop")
    ap.add_argument("--save-as", default=None, help="path under model_objects/ without .pt")
    ap.add_argument("--device", default="auto"); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--d", type=int, default=128); ap.add_argument("--layers", type=int, default=4); ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1); ap.add_argument("--lr", type=float, default=1e-3); ap.add_argument("--wd", type=float, default=0.01)
    ap.add_argument("--epochs", type=int, default=10); ap.add_argument("--k", type=int, default=4, help="stored floors drawn per run and epoch")
    ap.add_argument("--build-l2", type=float, default=1e-5, help="L2 weight of the per-build delta (about 1 / (2 sigma^2 rows), sigma 0.1 on 5.6M rows)")
    ap.add_argument("--variant", default="fliphard", choices=list(ta.VARIANTS)); ap.add_argument("--pool", default="attn", choices=["mean", "sum", "attn"])
    ap.add_argument("--ffn", default="gelu", choices=["gelu", "swiglu"]); ap.add_argument("--read-ln", action="store_true", help="LayerNorm before the readout MLP (12.2 variant)")
    ap.add_argument("--train-data", default="solo", choices=["solo", "mp"], help="mp: train on the spoofed co-op runs (data/snapshots/mp_pretrain.csv.gz); validation stays on the solo val runs")
    ap.add_argument("--init", default=None, help="path under model_objects/ of a saved model whose weights start this run (the finetune after an mp pretrain)")
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--dup-weight", type=float, default=0.0, help="weight of the diminishing-returns copy penalty (controls.CopyPenalty); 0 = off"); ap.add_argument("--dup-k", type=int, default=6); ap.add_argument("--dup-margin", type=float, default=0.0); ap.add_argument("--dup-decay", type=float, default=1.0); ap.add_argument("--dup-every", type=int, default=1, help="apply the copy penalty every n-th micro-batch"); ap.add_argument("--dup-min-rows", type=int, default=1000)
    ap.add_argument("--ench-weight", type=float, default=0.0, help="weight of the data-informed enchantment prior (controls.EnchantPenalty); 0 = off"); ap.add_argument("--ench-every", type=int, default=2); ap.add_argument("--ench-rows", type=int, default=32)
    ap.add_argument("--ench-decay", type=float, default=0.5); ap.add_argument("--ench-band", type=float, default=0.05); ap.add_argument("--ench-band-rel", type=float, default=0.5); ap.add_argument("--ench-margin", type=float, default=0.0); ap.add_argument("--ench-min-rows", type=int, default=300)
    ap.add_argument("--ench-ref-model", default=None, help="path under model_objects/ of a saved model whose real-row enchantment lifts become fixed references (EnchantPenalty.freeze); default: live references")
    ap.add_argument("--ench-refs-file", default=None, help="npz with fixed references S, N (EnchantPenalty.measure_refs output) to freeze; for a reference model whose inputs differ from this run's (13.0.0 uses the 12.9.3.0 references)")
    ap.add_argument("--ench-two-sided", action="store_true", help="can't-hurt lifts on unsupported placements stay inside [max(0, ref - w), ref + w] instead of only above decay x ref (13.0.0 prior)")
    ap.add_argument("--clip-norm", type=float, default=0.0, help="gradient norm clip (0 = off); a step whose gradient norm is not finite is skipped either way")
    ap.add_argument("--max-rows", type=int, default=0)
    ap.add_argument("--resume", action="store_true"); ap.add_argument("--stop-epoch", type=int, default=0)
    a = ap.parse_args()
    vocab = prepare_vocab() if (a.prepare and not os.path.exists(VOCAB12)) else json.load(open(VOCAB12))
    if a.prepare:
        for sp in ("train", "val"):
            load_rows(sp, vocab)
        return
    assert a.save_as, "--save-as is required"
    ts.STOP_EPOCH = a.stop_epoch; ts.ACCUM = a.accum
    ckpt = f"{OUT}/{a.save_as}_ckpt"
    if not a.resume and os.path.isdir(ckpt):
        for f in os.listdir(ckpt):
            if f.endswith((".pt", ".tmp")):
                os.remove(f"{ckpt}/{f}")
    dev = torch.device("mps" if a.device == "auto" and torch.backends.mps.is_available() else ("cpu" if a.device == "auto" else a.device))
    print("device", dev, flush=True)
    sp_ = pd.read_csv(f"{D}/splits/split.csv.gz", usecols=["run_hash", "floors", "win", "abandoned"]).set_index("run_hash")
    if a.train_data == "mp":
        sp_ = pd.concat([sp_, pd.read_csv("data/mp/mp_runs.csv.gz", usecols=["run_hash", "floors", "win", "abandoned"]).set_index("run_hash")])
    L, WIN, ABN = sp_["floors"], sp_["win"], sp_["abandoned"]
    WIN = WIN.where(ABN == 0, 1)   # win is only used for the death flag of the survival targets: 1 = censored at the last floor

    def censor(Y, runs, all_unknown=False):
        ab = pd.Series(runs).map(ABN).fillna(0).values == 1
        Y = Y.copy(); Y[ab] = -1 if all_unknown else np.where(Y[ab] == 1, 1, -1)
        print(f"  censored {int(ab.sum())} rows of abandoned runs", flush=True)
        return Y
    Xtr, Ytr, rtr, ctr = load_rows("train" if a.train_data == "solo" else "mp", vocab, a.max_rows)
    Xva, Yva, rva, cva = load_rows("val", vocab, a.max_rows // 8 if a.max_rows else 0)
    Ytr = censor(Ytr, rtr); Yva = censor(Yva, rva, all_unknown=True)
    sv_tr = ts.surv_targets(Xtr, rtr, L, WIN, ctr); sv_va = ts.surv_targets(Xva, rva, L, WIN, cva)
    wva = val_weights(rva, L)
    sampler = make_sampler12(rtr, L, a.k, a.seed)
    print("train", Xtr.shape, "val", Xva.shape, "rows per epoch", len(sampler(0)[0]), flush=True)
    flip, capped = ta.VARIANTS[a.variant]
    caps = controls.load_caps(vocab, controls.HARD_CAPS, default=[99, 99]) if capped == "hard" else None
    n_cards, n_relics = len(vocab["cards"]), len(vocab["relics"])
    net = SetNet(Xtr.shape[1], n_cards, n_relics, a.d, a.layers, a.heads, a.dropout, pool=a.pool, n_out=set_net.N_FLOORS, n_ench=len(c.ENCH_KINDS), n_ek=n_cards,
                 n_era=len(build_eras.table(vocab)), n_build=len(vocab["builds"]), ffn=a.ffn, read_ln=a.read_ln).to(dev)
    net.linear.bias.data.fill_(-3.5)
    if a.init:
        net.load_state_dict(torch.load(f"{OUT}/{a.init}.pt", map_location="cpu", weights_only=False)["state"]); print("initialised from", a.init, flush=True)
    if caps is not None:
        net.set_caps(*caps)
    penalty = controls.UpgradePenalty(vocab) if flip else None
    if penalty is not None:
        penalty.allowed = penalty.allowed.to(dev)
    cpen = None
    tag = _fp(vocab, SNAP["train" if a.train_data == "solo" else "mp"]) + (f"_max{a.max_rows}" if a.max_rows else "")   # support / reference caches are tied to the training data (vocabulary + snapshot file), as the design-matrix cache is (2026-12-23: a size check alone let a refresh reuse old counts)
    if a.dup_weight > 0:
        sup, _ = controls.copy_support(Xtr, vocab, f"{D}/bench/copy_support_v12_{tag}.npz", a.dup_min_rows)
        cpen = controls.CopyPenalty(vocab, sup, weight=a.dup_weight, K=a.dup_k, margin=a.dup_margin, decay=a.dup_decay).to(dev)
        print(f"copy penalty: weight {a.dup_weight} K {a.dup_k} margin {a.dup_margin} decay {a.dup_decay}; support counts (cards by supported copies 0..9): {np.bincount(sup, minlength=10).tolist()}", flush=True)
    a.cpen = cpen
    a.epen = None
    if a.ench_weight > 0:
        hist = controls.ench_support(Xtr, net.k0, n_cards, f"{D}/bench/ench_support_v12_{tag}.npz")
        a.epen = controls.EnchantPenalty(vocab, net, hist, weight=a.ench_weight, rows=a.ench_rows, real_rows=a.ench_rows, decay=a.ench_decay, band=a.ench_band, band_rel=a.ench_band_rel,
                                         margin=a.ench_margin, min_rows=a.ench_min_rows, two_sided=a.ench_two_sided).to(dev)
        if a.ench_ref_model:
            import copy
            ref = copy.deepcopy(net); ref.load_state_dict(torch.load(f"{OUT}/{a.ench_ref_model}.pt", map_location="cpu", weights_only=False)["state"])
            S, N = a.epen.measure_refs(ref, Xtr, dev, f"{D}/bench/ench_refs_{os.path.basename(a.ench_ref_model)}_{tag}.npz")
            a.epen.freeze(S, N); del ref
            print("  enchant references frozen from", a.ench_ref_model, {k: v[0] for k, v in a.epen.refs().items()}, flush=True)
        elif a.ench_refs_file:
            z = np.load(a.ench_refs_file, allow_pickle=True)
            pos = {n_: i for i, n_ in enumerate(z["names"].tolist())}; S, N = np.zeros((len(a.epen.names), 3)), np.zeros((len(a.epen.names), 3))
            for i, n_ in enumerate(a.epen.names):   # matched by slot name (kind:bucket): the slot order follows the vocabulary
                if n_ in pos:
                    S[i], N[i] = z["S"][pos[n_]], z["N"][pos[n_]]
            print(f"  enchant reference slots found in {a.ench_refs_file}: {sum(n_ in pos for n_ in a.epen.names)} of {len(a.epen.names)}", flush=True)
            a.epen.freeze(S, N)
            print("  enchant references frozen from", a.ench_refs_file, {k: v[0] for k, v in a.epen.refs().items()}, flush=True)
    print("parameters", sum(p.numel() for p in net.parameters()), flush=True)
    t = time.time()
    ep, vl, state = fit12(net, dev, a, Xtr, Ytr, sv_tr, sampler, Xva, Yva, sv_va, wva, penalty, ckpt)
    print(f"V12 seed {a.seed}: best epoch {ep} every-state val milestone log loss {vl:.4f}  {time.time() - t:.0f}s", flush=True)
    path = f"{OUT}/{a.save_as}.pt"
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(dict(state=state, config=dict(features=FEATURES, seed=a.seed, variant=a.variant, arch="set", d=a.d, layers=a.layers, heads=a.heads, dropout=a.dropout, lr=a.lr, wd=a.wd, pool=a.pool,
                                             head="survival", n_out=set_net.N_FLOORS, epochs=a.epochs, k=a.k, build_l2=a.build_l2, n_era=len(build_eras.table(vocab)), n_build=len(vocab["builds"]),
                                             eras=build_eras.table(vocab), bosses=c.BOSSES12, p3b=set_net.P_3B, split="v12 80/10/10", censor_abandons=True, ffn=a.ffn, read_ln=a.read_ln, train_data=a.train_data, init=a.init, dup_weight=a.dup_weight, dup_k=a.dup_k, dup_margin=a.dup_margin, dup_decay=a.dup_decay,
                                             ench_weight=a.ench_weight, ench_decay=a.ench_decay, ench_band=a.ench_band, ench_band_rel=a.ench_band_rel, ench_margin=a.ench_margin, ench_min_rows=a.ench_min_rows, ench_ref_model=a.ench_ref_model, ench_refs_file=a.ench_refs_file, ench_two_sided=a.ench_two_sided, clip_norm=a.clip_norm),
                    n_in=Xtr.shape[1], vocab=vocab, heads=c.HEADS, chars=c.CHARS, val_log_loss=vl, caps=caps), path)
    print("saved", path, flush=True)


if __name__ == "__main__":
    main()
