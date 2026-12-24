"""Evaluate V12 members and their ensemble on the test split (every state of every test run once: data/snapshots/test_all.csv.gz).

  ../sts_cockpit_venv/bin/python -I scripts/eval_v12.py --members runs/set_V12_..._s0_1206,runs/set_V12_..._s1_1206,... --name v12_ensemble [--device mps]

Output: data/bench/<name>/ (summary.json, by_build.csv, by_character.csv, by_ascension.csv, abandons.json) and a printed table.
Scoring: the three milestone heads (beat_act1_boss, beat_act2_boss, win) are scored on FINISHED test runs (an abandoned run has no unbiased binary label: it only reached some milestones, never a death), with
log loss, AUC, ECE, Brier and precision / recall / F1 at 0.5 (model-comparison-metrics). The abandoned test runs (11% of runs, in test for equivalence with train) are scored by the censor-aware survival (hazard)
log loss, the quantity the model is trained on: every floor of an abandoned run counts as survived, none as a death. Slices: every build with at least 1,500 finished test runs, character, ascension band.
Members are averaged as probabilities (mean of the member probabilities, as the V9 / V11 ensembles)."""
import argparse, json, os, sys, time
import numpy as np, pandas as pd, torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import compare_v1_v5 as c
import set_net, controls
import train_set as ts
import pretrain_finetune as pf
from set_net import SetNet

D, OUT = "data", "model_objects"


def load_member(path, dev):
    ck = torch.load(f"{OUT}/{path}.pt", map_location="cpu", weights_only=False); cfg, vocab = ck["config"], ck["vocab"]
    net = SetNet(ck["n_in"], len(vocab["cards"]), len(vocab["relics"]), cfg["d"], cfg["layers"], cfg["heads"], cfg["dropout"], pool=cfg["pool"], n_out=cfg["n_out"],
                 n_ench=len(c.ENCH_KINDS), n_ek=len(vocab["cards"]), n_era=cfg["n_era"], n_build=cfg["n_build"], ffn=cfg.get("ffn", "gelu"), read_ln=cfg.get("read_ln", False))
    net.load_state_dict(ck["state"])
    if ck.get("caps") is not None:
        net.set_caps(*ck["caps"])
    net.features = cfg.get("features", "V12")   # the design() version this member reads (V13 = V12 + the Dread flag)
    return net.to(dev).eval(), vocab


def constants(meta, fin):
    """constant-predictor baseline per head on the finished test rows (the base rate everywhere): the reference the model's log loss and Brier gains are measured against. test_all stores every floor once, so these rows are the state distribution (no weights needed)"""
    out = {}
    for head in c.HEADS:
        k = fin & (meta[head].values >= 0); y = meta[head].values[k].astype(float); b = float(y.mean())
        out[head] = dict(base=b, log_loss=float(-(b * np.log(b) + (1 - b) * np.log(1 - b))), brier=float(b * (1 - b)), rows=int(k.sum()))
    return out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--members", required=True); ap.add_argument("--name", required=True); ap.add_argument("--device", default="auto")
    ap.add_argument("--max-rows", type=int, default=0); ap.add_argument("--baseline-only", action="store_true", help="only the constant-predictor baselines (no models, a few minutes)"); ap.add_argument("--min-slice-runs", type=int, default=1500)
    a = ap.parse_args()
    dev = torch.device("mps" if a.device == "auto" and torch.backends.mps.is_available() else ("cpu" if a.device == "auto" else a.device))
    if a.baseline_only:
        sp0 = pd.read_csv(f"{D}/splits/split.csv.gz", usecols=["run_hash", "abandoned"]).set_index("run_hash")["abandoned"]; mm = []
        for ch in pf.chunks(f"{D}/snapshots/test_all.csv.gz", 500_000):
            mm.append(ch[["run_hash"] + c.HEADS])
        mm = pd.concat(mm, ignore_index=True); base = constants(mm, mm["run_hash"].map(sp0).values == 0)
        os.makedirs(f"{D}/bench/{a.name}", exist_ok=True); json.dump(base, open(f"{D}/bench/{a.name}/constant_baseline.json", "w"), indent=1)
        for h, v in base.items():
            print(f"{h}: base {v['base']:.4f}  constant log loss {v['log_loss']:.4f}  constant Brier {v['brier']:.4f}  rows {v['rows']}")
        return
    members = [load_member(m, dev) for m in a.members.split(",")]
    vocab = members[0][1]; FEAT = members[0][0].features
    assert all(n.features == FEAT for n, _ in members), "members read different feature versions"
    sp_ = pd.read_csv(f"{D}/splits/split.csv.gz", usecols=["run_hash", "floors", "win", "abandoned"]).set_index("run_hash")
    rows, tot = [], 0
    probs = [[] for _ in members]; meta = []
    for ch in pf.chunks(f"{D}/snapshots/test_all.csv.gz", 200_000):
        X = c.design(ch, FEAT, vocab, "ann")
        for i, (net, _) in enumerate(members):
            probs[i].append(ts.predict(net, dev, X, surv=True))
        meta.append(ch[["run_hash", "build_id", "character", "ascension", "floor"] + c.HEADS].assign(mode=np.where(ch["dread"].astype(int).values == 1, "dread", "standard") if "dread" in ch else "standard"))
        tot += len(ch); print(f"  scored {tot} rows", flush=True)
        if a.max_rows and tot >= a.max_rows:
            break
    meta = pd.concat(meta, ignore_index=True); P = [np.concatenate(p) for p in probs]
    meta["abandoned"] = meta["run_hash"].map(sp_["abandoned"]).values
    fin = meta["abandoned"].values == 0
    names = [f"member{i}" for i in range(len(members))] + ["ensemble"]
    P = P + [np.mean(P, axis=0)]
    summary = {}
    for nm, p in zip(names, P):
        summary[nm] = {}
        for h, head in enumerate(c.HEADS):
            k = fin & (meta[head].values >= 0)
            summary[nm][head] = {kk: float(v) for kk, v in c.metrics(meta[head].values[k], p[k, h]).items()}
    summary["constant"] = constants(meta, fin)
    os.makedirs(f"{D}/bench/{a.name}", exist_ok=True)
    json.dump(summary, open(f"{D}/bench/{a.name}/summary.json", "w"), indent=1)
    ens = P[-1]
    # slices of the ensemble
    def slices(col, label, order=None):
        out = []
        for key, g in meta[fin].groupby(col):
            k = np.zeros(len(meta), bool); k[g.index] = True
            if g["run_hash"].nunique() < a.min_slice_runs:
                continue
            row = {label: key, "runs": int(g["run_hash"].nunique()), "rows": len(g)}
            for h, head in enumerate(c.HEADS):
                kk = k & (meta[head].values >= 0)
                m = c.metrics(meta[head].values[kk], ens[kk, h]); row.update({f"{head}_logloss": m["log_loss"], f"{head}_auc": m["auc"], f"{head}_ece": m["ece"], f"{head}_base": m["base"], f"{head}_meanp": float(ens[kk, h].mean())})
            out.append(row)
        return pd.DataFrame(out)
    meta["asc_band"] = pd.cut(meta["ascension"], [-1, 2, 5, 9, 10], labels=["A0-2", "A3-5", "A6-9", "A10"])
    bb, bc, ba, bm = slices("build_id", "build"), slices("character", "character"), slices("asc_band", "ascension"), slices("mode", "mode")
    bb.to_csv(f"{D}/bench/{a.name}/by_build.csv", index=False); bc.to_csv(f"{D}/bench/{a.name}/by_character.csv", index=False); ba.to_csv(f"{D}/bench/{a.name}/by_ascension.csv", index=False); bm.to_csv(f"{D}/bench/{a.name}/by_mode.csv", index=False)
    print("\n== test, finished runs, every state (log loss / AUC / ECE) ==")
    for nm in names:
        print(f"{nm:10s} " + "  ".join(f"{head}: {summary[nm][head]['log_loss']:.4f} / {summary[nm][head]['auc']:.4f} / {summary[nm][head]['ece']:.4f}" for head in c.HEADS))
    print("constant   " + "  ".join(f"{head}: {summary['constant'][head]['log_loss']:.4f} (Brier {summary['constant'][head]['brier']:.4f})" for head in c.HEADS))
    pd.set_option("display.width", 220)
    for nm_, df in (("by build", bb), ("by character", bc), ("by ascension", ba), ("by game mode", bm)):
        print(f"\n{nm_} (ensemble):\n" + df[[df.columns[0], "runs", "beat_act1_boss_logloss", "beat_act2_boss_logloss", "win_logloss", "win_auc", "win_ece", "win_base", "win_meanp"]].round(4).to_string(index=False))
    # abandons: censor-aware hazard loss of the ensemble members' mean hazard is not available from probabilities, so it is computed per member on the abandoned test runs
    # one pass over the abandoned rows only, every member on the same design matrix (2026-12-23: the old filter kept every row and rebuilt the whole test set per member, about 12 minutes each)
    sp2, WIN = sp_["floors"], sp_["win"].where(sp_["abandoned"] == 0, 1)
    tot_l, tot_w, seen = np.zeros(len(members)), 0.0, 0
    for ch in pf.chunks(f"{D}/snapshots/test_all.csv.gz", 200_000):
        seen += len(ch)
        ch = ch[ch["run_hash"].map(sp_["abandoned"]).values == 1]
        if len(ch):
            X = c.design(ch, FEAT, vocab, "ann"); runs = ch["run_hash"].values
            f, end, died = ts.surv_targets(X, runs, sp2, WIN, c.has_compass(ch))
            with torch.no_grad():
                for j in range(0, X.shape[0], 8192):
                    x = torch.from_numpy(X[j:j + 8192].toarray()).to(dev); w = torch.ones(x.shape[0], device=dev)
                    for i, (net, _) in enumerate(members):
                        tot_l[i] += float(ts.surv_loss(net(x), f[j:j + 8192], end[j:j + 8192], died[j:j + 8192], w, dev)) * x.shape[0]
                    tot_w += x.shape[0]
        if a.max_rows and seen >= a.max_rows:
            break
    ab = {f"member{i}": float(tot_l[i] / max(tot_w, 1)) for i in range(len(members))}
    for k_, v_ in ab.items():
        print(f"{k_}: hazard (survival) loss on abandoned test runs, every floor once: {v_:.4f}", flush=True)
    json.dump(ab, open(f"{D}/bench/{a.name}/abandons.json", "w"), indent=1)
    # dropout check: a penalty scored without dropout can let the dropout-off outputs drift away from the dropout-on ones the likelihood trains (12.10.1.0 pilot, 2026-12-21: win 23% predicted vs 35%
    # observed). Win head of every member on the first 50,000 finished test rows, eval mode vs dropout on (fixed seed); a gap above 0.005 log loss or 1 point of mean p is flagged.
    first = next(iter(pf.chunks(f"{D}/snapshots/test_all.csv.gz", 200_000)))
    assert (first["run_hash"].values == meta["run_hash"].values[:len(first)]).all()
    Xf = c.design(first, FEAT, vocab, "ann")
    k = np.where((fin & (meta["win"].values >= 0))[:len(first)])[0][:50_000]; y = meta["win"].values[k].astype(float)

    def win_p(net, train):
        net.train(train); out = []
        torch.manual_seed(0)
        with torch.no_grad():
            for j0 in range(0, len(k), 8192):
                x = torch.from_numpy(Xf[k[j0:j0 + 8192]].toarray()).to(dev)
                out.append(torch.sigmoid(set_net.milestone_logits(net(x), (x[:, len(c.CHARS)] * 50.0).round(), asc=(x[:, len(c.CHARS) + 1] * 10.0).round()))[:, 2].cpu().numpy())
        net.eval(); return np.concatenate(out)
    mc = {}
    for i, (net, _) in enumerate(members):
        p_off, p_on = win_p(net, False), win_p(net, True)
        l_off, l_on = c.metrics(y, p_off)["log_loss"], c.metrics(y, p_on)["log_loss"]
        flag = abs(l_off - l_on) > 0.005 or abs(p_off.mean() - p_on.mean()) > 0.01
        mc[f"member{i}"] = dict(rows=int(len(k)), observed=float(y.mean()), mean_p_eval=float(p_off.mean()), mean_p_dropout=float(p_on.mean()), log_loss_eval=float(l_off), log_loss_dropout=float(l_on), flagged=bool(flag))
        print(f"member{i} dropout check (win, {len(k)} finished test rows): eval mode p {p_off.mean():.3f} ll {l_off:.4f} | dropout on p {p_on.mean():.3f} ll {l_on:.4f} | observed {y.mean():.3f}" + ("  <-- FLAGGED: eval and dropout outputs disagree" if flag else ""), flush=True)
    json.dump(mc, open(f"{D}/bench/{a.name}/mode_check.json", "w"), indent=1)


if __name__ == "__main__":
    main()
