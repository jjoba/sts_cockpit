"""Promote an ensemble of saved models to production, next to (not instead of) the single-model slot.

  ../sts_cockpit_venv/bin/python -I scripts/promote_ensemble.py --members runs/set_V9_d128L4attn_surv_s0_1128,runs/set_V9_d128L4attn_surv_s1_1128,runs/set_V9_d128L4attn_surv_s2_1128 --bench v9_ensemble [--tol 0.002] [--reason "..."]

Writes model_objects/production/ensemble.json (the manifest: members, how they are combined, the bench numbers against the single model in production, when and why) and copies the member files to
model_objects/production/ensemble/. current.pt / current.json stay as they are: they are the single-model slot that the UI (until ui/server/engine.py can run an ensemble), pipeline.py and the benches'
`production/current` reference read. Combination rule: mean of the members' probabilities per state (the three milestone probabilities), then everything downstream (the UI's blend, deltas) as for one model.
Gates as promote_run.py: mean every-state log loss over the 3 heads of the ensemble at most tol worse than the single production model, from <bench>/ensemble_metrics.csv (ensemble_eval.py), and the enchantment-effect gate (enchant_effects.py; the ensemble averages its members' per-row effects)."""
import argparse, json, os, shutil, sys, time
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import enchant_effects as ee
M = "model_objects"; PROD = f"{M}/production"
ap = argparse.ArgumentParser(); ap.add_argument("--members", required=True); ap.add_argument("--bench", required=True); ap.add_argument("--tol", type=float, default=0.002); ap.add_argument("--reason", default=""); ap.add_argument("--ench-ratio", type=float, default=ee.RATIO, help="enchantment-effect gate (enchant_effects.py), 0 = off")
a = ap.parse_args()
d = pd.read_csv(f"{M}/bench/{a.bench}/ensemble_metrics.csv"); d = d[d["subset"] == "all rows"]
ens = [m for m in d["model"].unique() if m.startswith("ENSEMBLE_mean_prob")][0]
ll = lambda name, w="every_state": float(d[(d["model"] == name) & (d["weighting"] == w)]["log_loss"].mean())
e, p = ll(ens), ll("current")
why = f"mean every-state log loss over the 3 heads: ensemble {e:.4f} vs single production model {p:.4f} (tolerance {a.tol}); run-equal {ll(ens, 'run_equal'):.4f} vs {ll('current', 'run_equal'):.4f}; bench {a.bench}" + (f"; {a.reason}" if a.reason else "")
print(why)
assert e <= p + a.tol, "gate failed: not promoting"
members = a.members.split(",")
spec = "+".join(members)
if a.ench_ratio:
    R_, S_ = ee.effects(["production/current", spec]); ee.save(R_, S_, f"promote_ensemble_{os.path.basename(members[0])}")
    ok_e, why_e = ee.gate(S_, spec, "production/current", a.ench_ratio); print(why_e); why += "; " + why_e
    assert ok_e, "enchantment-effect gate failed: not promoting (--ench-ratio 0 skips it)"
else:   # skipped on purpose (2026-12-06, V11: enchant_effects.py loads models through ui/server/engine.py, which cannot read the six-character layout); say so in the manifest
    print("enchantment-effect gate skipped (--ench-ratio 0)"); why += "; enchantment-effect gate skipped (--ench-ratio 0)"
os.makedirs(f"{PROD}/ensemble", exist_ok=True)
for m in members:
    assert os.path.exists(f"{M}/{m}.pt"), m
    shutil.copyfile(f"{M}/{m}.pt", f"{PROD}/ensemble/{os.path.basename(m)}.pt")
cur = json.load(open(f"{PROD}/current.json"))
cols = ["weighting", "head", "rows", "mean_p", "log_loss", "brier", "ece", "auc", "precision", "recall", "f1"]
man = dict(kind="ensemble", combine="mean of the members' probabilities per state", members=[f"ensemble/{os.path.basename(m)}.pt" for m in members], promoted_at=time.strftime("%Y-%m-%d %H:%M:%S"), reason=why,
           single_model_slot=dict(candidate=cur["candidate"], note="current.pt / current.json are still this single model: the UI serves it until engine.py can run the ensemble"), bench=a.bench,
           metrics=d[d["model"] == ens][cols].to_dict("records"), single_model_metrics=d[d["model"] == "current"][cols].to_dict("records"))
json.dump(man, open(f"{PROD}/ensemble.json", "w"), indent=1, default=str)
import calibration   # Platt layer for the ensemble (mean of the members' probabilities, then calibrated); the UI's EnsembleEngine reads ensemble.calibration.json
calibration.refresh(members, f"{PROD}/ensemble.calibration.json")
man["calibration"] = "ensemble.calibration.json" if os.path.exists(f"{PROD}/ensemble.calibration.json") else None
json.dump(man, open(f"{PROD}/ensemble.json", "w"), indent=1, default=str)
print("promoted ensemble of", len(members), "models; manifest", f"{PROD}/ensemble.json")
