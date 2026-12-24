"""Platt calibration layer for the production model (single model or ensemble): fit, evaluate, save, apply.

  ../sts_cockpit_venv/bin/python -I scripts/calibration.py --models production/current --out model_objects/production/current.calibration.json [--device mps]
  ../sts_cockpit_venv/bin/python -I scripts/calibration.py --models runs/set_V9_..._s0_1128,runs/..._s1_1128,runs/..._s2_1128 --out model_objects/production/ensemble.calibration.json

What it does: per head (beat_act1_boss, beat_act2_boss, win) a logistic recalibration p' = sigmoid(a * logit(p) + b) of the model's probability (for an ensemble: the mean of the members'
probabilities, then calibrated). Fitted on the VALIDATION runs (the newest 10% of the finetune pool, the same split train_set.py validates on, every floor of every run, every-state weights,
about 460k rows), so the test set stays untouched and the expected gain is an honest out-of-sample number: the test runs are the newest 15% of the pool, i.e. the calibrator is fitted on runs
just before the ones it is scored on (the deployment direction). Models are scored with no boss hiding, as the bench scores them. The file holds a, b per head, the fit size and the expected gain
on the test set (log loss, ECE, Brier, mean predicted minus observed, before and after, with a run-clustered standard error of the log loss gain).

The pipeline (pipeline.py st_promote, promote_run.py, promote_ensemble.py) calls `fit_and_save` after a promotion, so a promoted model always comes with its calibration file next to it
(current.calibration.json, ensemble.calibration.json). The UI (ui/server/engine.py) reads it and applies it when the page asks for calibrated probabilities (an option, default on).
Why Platt and not isotonic: the 2026-11-29 check (outstanding_experiments.md) had Platt the best out-of-sample log loss, isotonic only a better ECE. Run-equal weighting is not a valid calibration
metric (it weights by run length, which depends on the outcome); every-state only."""
import argparse, json, os, sys, time
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
HEADS = ["beat_act1_boss", "beat_act2_boss", "win"]
sig = lambda z: 1 / (1 + np.exp(-z))
logit = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))


def apply(P, cal, order=True):
    """P: (n, 3) probabilities -> (n, 3) calibrated; cal = the loaded calibration json ('heads': {head: {a, b}}).
    Survival-head models (the production architecture) give win <= beat_act2_boss <= beat_act1_boss by construction (the three are products of the same per-floor survival factors), and so does a mean
    over ensemble members. Three separate Platt maps can break that where two heads are close, so after the maps the order is restored with a running minimum (act 2 <= act 1, win <= act 2): the
    violation is tiny (see calibration_order_violations in the json) and the fix never moves a probability by more than the violation. A head at exactly 1 (an act already passed: the survival
    product over zero floors) is left at 1, not mapped. Classifier models have no such guarantee, but their heads are nested the same way in the labels, so the same fix applies."""
    P = np.asarray(P, dtype=np.float64); out = np.empty_like(P)
    for h, name in enumerate(HEADS):
        out[:, h] = sig(cal["heads"][name]["a"] * logit(P[:, h]) + cal["heads"][name]["b"])
        out[:, h] = np.where(P[:, h] >= 1 - 1e-6, P[:, h], out[:, h])
    if order:
        out[:, 1] = np.minimum(out[:, 1], out[:, 0]); out[:, 2] = np.minimum(out[:, 2], out[:, 1])
    return out


def _metrics(y, p, cid):
    from interaction_bench import wmetrics
    w = np.ones(len(y)); m = wmetrics(y, p, w)
    return dict(log_loss=float(m["log_loss"]), ece=float(m["ece"]), brier=float(m["brier"]), gap=float(m["mean_p"] - y.mean()))


def fit_and_save(models, out, device="cpu", log=print):
    import compare_v1_v5 as c, pretrain_finetune as pf, interaction_bench as ib
    from sklearn.linear_model import LogisticRegression
    ms = ib.load_models(models, device)
    d = c.load(); val_runs = set(d["val"]["run_hash"]); del d
    sp_ = pd.read_csv(f"{ib.D}/splits/split.csv.gz", usecols=["run_hash", "abandoned"]).set_index("run_hash")["abandoned"]
    val_all = set(val_runs); val_runs = {r for r in val_runs if sp_.get(r, 0) == 0}   # the test set holds no abandoned runs (their outcome is unknown), so the fit uses finished runs only
    log(f"calibration: {len(val_all)} validation runs, {len(val_runs)} finished (abandoned runs left out of the fit, as the test set leaves them out)")
    info = pd.read_csv(f"{ib.B}/test_run_info.csv.gz", keep_default_na=False); bosses = ib.main_bosses(info)
    # validation rows: every floor of the validation runs, scored like the test rows
    Ps, Ys = [], []
    for ch in pf.chunks(f"{ib.D}/snapshots/finetune_all.csv.gz"):
        ch = ch[ch["run_hash"].isin(val_runs)]
        if not len(ch):
            continue
        ch = ib.pool_bosses(ch.copy(), bosses)
        Ps.append(np.mean([sig(m.logits(ch)) for m in ms], 0)); Ys.append(ch[HEADS].values.astype(float))
    Pv, Yv = np.concatenate(Ps), np.concatenate(Ys)
    log(f"calibration: {len(Pv)} validation rows from {len(val_runs)} runs")
    heads = {}
    for h, name in enumerate(HEADS):
        m = Yv[:, h] >= 0
        log(f"  validation {name:15s} mean p {Pv[m, h].mean():.4f} observed {Yv[m, h].mean():.4f} gap {Pv[m, h].mean() - Yv[m, h].mean():+.4f}")
        lr = LogisticRegression(C=1e6, max_iter=1000).fit(logit(Pv[m, h])[:, None], Yv[m, h])
        heads[name] = dict(a=float(lr.coef_[0][0]), b=float(lr.intercept_[0]), fit_rows=int(m.sum()))
    cal = dict(kind="platt", formula="p' = sigmoid(a * logit(p) + b), per head; ensemble: applied to the mean of the members' probabilities", models=list(models), heads=heads,
               fit_on="validation runs (newest 10% of the finetune pool), every floor, every-state weights", created=time.strftime("%Y-%m-%d %H:%M:%S"))
    # expected gain on the test rows (not used in the fit)
    R = ib.load_rows(bosses); Z = ib.row_logits(ms, R)
    P = np.mean([sig(Z[m.name]) for m in ms], 0); Pc = apply(P, cal); Pu = apply(P, cal, order=False)
    viol = ((Pu[:, 1] > Pu[:, 0] + 1e-9) | (Pu[:, 2] > Pu[:, 1] + 1e-9)); size = np.maximum(np.maximum(Pu[:, 1] - Pu[:, 0], Pu[:, 2] - Pu[:, 1]), 0)
    cal["order_check"] = dict(raw_violations=int(((P[:, 1] > P[:, 0] + 1e-9) | (P[:, 2] > P[:, 1] + 1e-9)).sum()), calibrated_violations=int(viol.sum()), test_rows=len(P),
                              share=float(viol.mean()), max_size=float(size.max()), mean_size_when_violated=float(size[viol].mean()) if viol.any() else 0.0)
    log(f"  ordering win <= act-2 boss <= act-1 boss: raw model violations {cal['order_check']['raw_violations']}, after the Platt maps {cal['order_check']['calibrated_violations']} of {len(P)} test rows "
        f"(max size {cal['order_check']['max_size']:.4f}); restored with a running minimum")
    Y = R[HEADS].values.astype(float); cid = pd.factorize(R["run_hash"].values)[0]
    gain = {}
    for h, name in enumerate(HEADS):
        m = Y[:, h] >= 0; y = Y[m, h]
        before, after = _metrics(y, P[m, h], cid[m]), _metrics(y, Pc[m, h], cid[m])
        ll = lambda p: -(y * np.log(np.clip(p, 1e-6, 1 - 1e-6)) + (1 - y) * np.log(1 - np.clip(p, 1e-6, 1 - 1e-6)))
        g = pd.Series(ll(P[m, h]) - ll(Pc[m, h])).groupby(cid[m]).sum().values
        gain[name] = dict(before=before, after=after, log_loss_gain=before["log_loss"] - after["log_loss"], log_loss_gain_se=float(np.sqrt((g ** 2).sum()) / m.sum()), rows=int(m.sum()))
    cal["expected_gain_on_test"] = gain
    cal["note"] = "gain = log loss before minus after on the test rows (every state), positive = better; se is run-clustered"
    os.makedirs(os.path.dirname(out) or ".", exist_ok=True)
    json.dump(cal, open(out, "w"), indent=1)
    for name in HEADS:
        g = gain[name]
        log(f"  {name:15s} a {heads[name]['a']:.3f} b {heads[name]['b']:+.3f}  test log loss {g['before']['log_loss']:.4f} -> {g['after']['log_loss']:.4f} (gain {g['log_loss_gain']:+.4f} +- {g['log_loss_gain_se']:.4f}), "
            f"ECE {g['before']['ece']:.4f} -> {g['after']['ece']:.4f}, gap {g['before']['gap']:+.4f} -> {g['after']['gap']:+.4f}")
    log(f"saved {out}")
    return cal


def default_device():
    import torch
    return "mps" if torch.backends.mps.is_available() else "cpu"


def refresh(models, out, device=None, log=print):
    """called after a promotion: drop the calibration file of the model that was replaced (it would be applied to a different model), then fit a new one. A failed fit leaves no file (the UI then
    serves uncalibrated probabilities) and does not stop the promotion."""
    if os.path.exists(out):
        os.remove(out)
    try:
        return fit_and_save(models, out, device or default_device(), log)
    except Exception as e:   # noqa: BLE001
        log(f"calibration FAILED ({type(e).__name__}: {e}); no calibration file written, run scripts/calibration.py by hand")
        return None


if __name__ == "__main__":
    os.chdir(os.path.dirname(HERE))   # sts2/
    ap = argparse.ArgumentParser(); ap.add_argument("--models", required=True); ap.add_argument("--out", required=True); ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    fit_and_save(a.models.split(","), a.out, a.device)
