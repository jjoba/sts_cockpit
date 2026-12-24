"""Ensemble of saved models on the held-out test rows: mean of the members' probabilities (and of their logits), against each member and a reference.

  ../sts_cockpit_venv/bin/python -I scripts/ensemble_eval.py --members runs/set_V9_d128L4attn_surv_s0_1128,runs/set_V9_d128L4attn_surv_s1_1128,runs/set_V9_d128L4attn_surv_s2_1128 \
      --others production/current --name v9_ensemble [--device mps]

Rows, bosses and per-row scores are the interaction_bench ones (cached score files are reused). Metrics per head, every-state and run-equal weighting, for all rows and by act of the row:
log loss, AUC, ECE, Brier, precision / recall / F1 at 0.5 (interaction_bench.wmetrics), plus the log loss lift over the mean member with a run-clustered standard error."""
import argparse, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import interaction_bench as ib

ap = argparse.ArgumentParser()
ap.add_argument("--members", required=True); ap.add_argument("--others", default="", help="models scored alongside (not part of the ensemble), e.g. production/current")
ap.add_argument("--name", default="ensemble"); ap.add_argument("--device", default="cpu")
a = ap.parse_args()
out = f"{ib.M}/bench/{a.name}"; os.makedirs(out, exist_ok=True)
members = ib.load_models(a.members.split(","), a.device); others = ib.load_models([x for x in a.others.split(",") if x], a.device)
info = pd.read_csv(f"{ib.B}/test_run_info.csv.gz", keep_default_na=False)
R = ib.load_rows(ib.main_bosses(info))
Z = ib.row_logits(members + others, R)
sig = ib.sigmoid
P = {m.name: sig(Z[m.name]) for m in members + others}
mp = np.mean([sig(Z[m.name]) for m in members], 0); ml = sig(np.mean([Z[m.name] for m in members], 0))
cands = {**{m.name: P[m.name] for m in members}, f"ENSEMBLE_mean_prob_x{len(members)}": mp, f"ENSEMBLE_mean_logit_x{len(members)}": ml, **{m.name: P[m.name] for m in others}}
Y = R[ib.HEADS].values.astype(float); cid = pd.factorize(R["run_hash"].values)[0]; act = R["act"].values
bmap = pd.read_csv(f"{ib.D}/splits/split.csv.gz", usecols=["run_hash", "build_id"]).drop_duplicates("run_hash").set_index("run_hash")["build_id"]
build = R["run_hash"].map(bmap).fillna("?").values; chars = R["character"].values   # per-build and per-character subsets (blocked-by-build test split, 2026-12-04)
rows = []
for wname, wt in (("every_state", np.ones(len(R))), ("run_equal", 1.0 / np.bincount(cid)[cid])):
    for h, head in enumerate(ib.HEADS):
        for sname, mask in [("all rows", Y[:, h] >= 0)] + [(f"rows in act {k}", (Y[:, h] >= 0) & (act == k)) for k in (1, 2, 3) if k <= h + 1 or h == 2] + [(f"build {b}", (Y[:, h] >= 0) & (build == b)) for b in sorted(set(build))] + [(f"char {ch}", (Y[:, h] >= 0) & (chars == ch)) for ch in sorted(set(chars))]:
            if mask.sum() < 500 or len(np.unique(Y[mask, h])) < 2:
                continue
            y, w, runs = Y[mask, h], wt[mask], cid[mask]
            ref = np.mean([np.clip(P[m.name][mask, h], 1e-6, 1 - 1e-6) for m in members], 0)   # mean member
            ll = lambda p: -(y * np.log(np.clip(p, 1e-6, 1 - 1e-6)) + (1 - y) * np.log(1 - np.clip(p, 1e-6, 1 - 1e-6)))
            mean_member_ll = np.mean([ll(P[m.name][mask, h]) for m in members], 0)
            for name, p in cands.items():
                gain = mean_member_ll - ll(p[mask, h]); g = pd.Series(w * gain).groupby(runs).sum().values; se = np.sqrt((g ** 2).sum()) / w.sum()
                rows.append(dict(weighting=wname, head=head, subset=sname, model=name, rows=int(mask.sum()), **ib.wmetrics(y, p[mask, h], w), lift_vs_mean_member=float(np.average(gain, weights=w)), lift_se=float(se)))
df = pd.DataFrame(rows); df.to_csv(f"{out}/ensemble_metrics.csv", index=False)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.float_format", lambda v: f"{v:.4f}")
cols = ["head", "model", "rows", "log_loss", "auc", "ece", "brier", "precision", "recall", "f1", "lift_vs_mean_member", "lift_se"]
for wname in ("every_state", "run_equal"):
    print(f"\n== {wname}, all rows ==")
    print(df[(df["weighting"] == wname) & (df["subset"] == "all rows")][cols].to_string(index=False))

print("\n== win head, every state, log loss / ECE by build and character (ensemble row) ==")
w = df[(df["weighting"] == "every_state") & (df["head"] == "win") & (df["subset"].str.startswith(("build", "char"))) & (df["model"].str.startswith("ENSEMBLE_mean_prob"))]
print(w[["subset", "rows", "log_loss", "auc", "ece", "brier", "lift_vs_mean_member"]].to_string(index=False))
