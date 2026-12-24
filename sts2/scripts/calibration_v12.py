"""Platt calibration of the V12 ensemble (same file format and apply() as calibration.py, so the engine reads it with calibration.apply).

  ../sts_cockpit_venv/bin/python -I scripts/calibration_v12.py [--manifest model_objects/production/ensemble_v12.json] [--device mps]

Fit: per head p' = sigmoid(a * logit(p) + b) on the mean of the members' probabilities, on the V12 VALIDATION runs (finished runs, the 8 stored floors per run weighted L_run / stored rows so every
state counts once, the training weights). Test: data/snapshots/test_all.csv.gz, every floor of every finished test run once, untouched by the fit; the file holds log loss, ECE, Brier and the mean
predicted minus observed before and after, with a run-clustered standard error of the log-loss gain. The raw ensemble probabilities of the test rows are cached next to the bench
(data/bench/v12_ensemble/test_probs.npz) so later checks need no rescoring. Writes <manifest>.calibration.json (production/ensemble_v12.calibration.json)."""
import argparse, json, os, sys, time
import numpy as np, pandas as pd, torch
from sklearn.linear_model import LogisticRegression

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import compare_v1_v5 as c, pretrain_finetune as pf, train_set as ts, eval_v12 as ev, calibration

logit = calibration.logit


def score(members, dev, path, keep=None):
    P, M = [], []
    for ch in pf.chunks(path, 200_000):
        if keep is not None:
            ch = ch[ch["run_hash"].isin(keep)]
        if not len(ch):
            continue
        X = c.design(ch, members[0][0].features, members[0][1], "ann")
        P.append(np.mean([ts.predict(net, dev, X, surv=True) for net, _ in members], axis=0)); M.append(ch[["run_hash", "floor"] + c.HEADS])
        print(f"  {path.split('/')[-1]} scored {sum(len(p) for p in P)} rows", flush=True)
    return np.concatenate(P), pd.concat(M, ignore_index=True)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--manifest", default="model_objects/production/ensemble_v12.json"); ap.add_argument("--device", default="mps"); ap.add_argument("--cache", default="data/bench/v12_ensemble/test_probs.npz"); a = ap.parse_args()
    os.chdir(os.path.dirname(HERE))
    man = json.load(open(a.manifest)); dev = torch.device(a.device)
    members = [ev.load_member(os.path.join(os.path.dirname(a.manifest), p).split("model_objects/")[1][:-3], dev) for p in man["members"]]
    sp = pd.read_csv("data/splits/split.csv.gz", usecols=["run_hash", "floors", "abandoned", "split"]).set_index("run_hash")
    fin_val = set(sp.index[(sp["split"] == "val") & (sp["abandoned"] == 0)]); fin_test = set(sp.index[(sp["split"] == "test") & (sp["abandoned"] == 0)])
    Pv, Mv = score(members, dev, "data/snapshots/val.csv.gz", fin_val)
    w = (Mv["run_hash"].map(sp["floors"]) / Mv.groupby("run_hash")["floor"].transform("size")).values
    heads = {}
    for h, name in enumerate(c.HEADS):
        k = Mv[name].values >= 0; y = Mv[name].values[k]
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit(Pv[k, h])[:, None], y, sample_weight=w[k])
        heads[name] = dict(a=float(lr.coef_[0][0]), b=float(lr.intercept_[0]), fit_rows=int(k.sum()))
        print(f"  fit {name:15s} a {heads[name]['a']:.3f} b {heads[name]['b']:+.3f}  weighted mean p {np.average(Pv[k, h], weights=w[k]):.4f} observed {np.average(y, weights=w[k]):.4f}", flush=True)
    cal = dict(kind="platt", formula="p' = sigmoid(a * logit(p) + b), per head; ensemble: applied to the mean of the members' probabilities", models=man["members"], heads=heads,
               fit_on="V12 validation runs (finished), 8 stored floors per run, weights L_run / stored rows (every state once)", created=time.strftime("%Y-%m-%d %H:%M:%S"))
    npz = a.cache
    z = np.load(npz, allow_pickle=True) if os.path.exists(npz) else None
    names = sorted(os.path.basename(p) for p in man["members"])
    if z is not None and "members" in z.files and sorted(z["members"].tolist()) == names:   # the cache must hold THIS ensemble's scores (2026-12-23: the default path was reused across ensembles)
        Pt, Mt = z["P"], pd.DataFrame({"run_hash": z["run_hash"], "floor": z["floor"], **{h: z[h] for h in c.HEADS}})
        print(f"  test scores: cache {npz}", flush=True)
    else:
        if z is not None:
            print(f"  test cache {npz} holds other (or unlabelled) members, rescoring", flush=True)
        Pt, Mt = score(members, dev, "data/snapshots/test_all.csv.gz", fin_test)
        os.makedirs(os.path.dirname(npz), exist_ok=True)
        np.savez_compressed(npz, P=Pt.astype(np.float32), run_hash=Mt["run_hash"].values.astype("U16"), floor=Mt["floor"].values, members=np.array(names), **{h: Mt[h].values for h in c.HEADS})
    Pc = calibration.apply(Pt, cal)
    cid = pd.factorize(Mt["run_hash"].values)[0]; gain = {}
    for h, name in enumerate(c.HEADS):
        k = Mt[name].values >= 0; y = Mt[name].values[k].astype(float)
        m0, m1 = c.metrics(y, Pt[k, h]), c.metrics(y, Pc[k, h])
        ll = lambda p: -(y * np.log(np.clip(p, 1e-6, 1 - 1e-6)) + (1 - y) * np.log(1 - np.clip(p, 1e-6, 1 - 1e-6)))
        g = pd.Series(ll(Pt[k, h]) - ll(Pc[k, h])).groupby(cid[k]).sum().values
        f = lambda m, p: dict(log_loss=float(m["log_loss"]), ece=float(m["ece"]), brier=float(m["brier"]), gap=float(p[k, h].mean() - y.mean()))
        gain[name] = dict(before=f(m0, Pt), after=f(m1, Pc), log_loss_gain=float(m0["log_loss"] - m1["log_loss"]), log_loss_gain_se=float(np.sqrt(((g - pd.Series(cid[k]).value_counts().sort_index().values * (g.sum() / k.sum())) ** 2).sum()) / k.sum()), rows=int(k.sum()))
        print(f"  {name:15s} test log loss {gain[name]['before']['log_loss']:.4f} -> {gain[name]['after']['log_loss']:.4f} (gain {gain[name]['log_loss_gain']:+.4f} +- {gain[name]['log_loss_gain_se']:.4f}), "
              f"ECE {gain[name]['before']['ece']:.4f} -> {gain[name]['after']['ece']:.4f}, Brier {gain[name]['before']['brier']:.4f} -> {gain[name]['after']['brier']:.4f}, gap {gain[name]['before']['gap']:+.4f} -> {gain[name]['after']['gap']:+.4f}", flush=True)
    cal["expected_gain_on_test"] = gain
    cal["note"] = "gain = log loss before minus after on the test rows (every state, finished runs), positive = better; se is run-clustered"
    out = os.path.splitext(a.manifest)[0] + ".calibration.json"; json.dump(cal, open(out, "w"), indent=1); print("saved", out)


if __name__ == "__main__":
    main()
