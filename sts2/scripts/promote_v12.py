"""Promote the V12 ensemble (registry 12.0.0) to production on the user's instruction (2026-12-08). No automatic gate: V12 has a different split, test set and inputs from V11, so there is no like-for-like
reference (outstanding_experiments.md); the evidence is the V12 test bench (data/bench/v12_ensemble) and the per-slice tables.

  ../sts_cockpit_venv/bin/python -I scripts/promote_v12.py

Archives the V11 manifest and calibration as production/ensemble_v11.json / .calibration.json (members stay in production/ensemble/), copies the V12 members into production/ensemble/, writes
production/ensemble.json with "engine": "v12" (ui/server/app.py then runs it on engine_v12.py) and the test metrics, copies the calibration when calibration_v12.py has produced one, and updates the registry."""
import csv, json, os, shutil, time
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
M = "model_objects"; PROD = f"{M}/production"
members = [f"set_V12_d128L4attn_surv_ep10_s{s}_1206" for s in (0, 1, 2)]
if not os.path.exists(f"{PROD}/ensemble_v11.json"):
    shutil.copyfile(f"{PROD}/ensemble.json", f"{PROD}/ensemble_v11.json")
    if os.path.exists(f"{PROD}/ensemble.calibration.json"):
        shutil.copyfile(f"{PROD}/ensemble.calibration.json", f"{PROD}/ensemble_v11.calibration.json")
for m in members:
    shutil.copyfile(f"{M}/runs/{m}.pt", f"{PROD}/ensemble/{m}.pt")
S = json.load(open("data/bench/v12_ensemble/summary.json"))["ensemble"]
metrics = [dict(weighting="every_state", head=h, rows=int(v["n"]), mean_y=v["base"], log_loss=v["log_loss"], auc=v["auc"], ece=v["ece"], brier=v["brier"], precision=v["precision"], recall=v["recall"], f1=v["f1"]) for h, v in S.items()]
why = ("V12 (single stage, build era + per-build delta inputs, boss masked by confidence cell, split 80/10/10 by run, data through 2026-12-06) promoted by user request. No like-for-like gate: new split and test set "
       "(V11 cannot be scored on it). Test ensemble (finished runs, every state) log loss act 1 %.4f, act 2 %.4f, win %.4f; members 0.5004-0.5010 / 0.5582 / 0.4846-0.4850; bench v12_ensemble. "
       "Calibration: Platt from calibration_v12.py (file copied when it finishes). Enchantment-effect gate not run (engine_v12 is not readable by enchant_effects.py)." % tuple(S[h]["log_loss"] for h in S))
man = dict(kind="ensemble", engine="v12", version="12.0.0", combine="mean of the members' probabilities per state", members=[f"ensemble/{m}.pt" for m in members], promoted_at=time.strftime("%Y-%m-%d %H:%M:%S"),
           reason=why, bench="v12_ensemble", metrics=metrics)
cal_src = f"{PROD}/ensemble_v12.calibration.json"
if os.path.exists(cal_src):
    shutil.copyfile(cal_src, f"{PROD}/ensemble.calibration.json"); man["calibration"] = "ensemble.calibration.json"
elif os.path.exists(f"{PROD}/ensemble.calibration.json"):
    os.remove(f"{PROD}/ensemble.calibration.json")   # the V11 layer must not be applied to V12
json.dump(man, open(f"{PROD}/ensemble.json", "w"), indent=1)
if os.path.exists(f"{PROD}/ensemble_v12.json"):
    os.remove(f"{PROD}/ensemble_v12.json")
p = f"{M}/registry.csv"; rows = list(csv.DictReader(open(p))); cols = list(rows[0])
for r in rows:
    if r["version"] == "12.0.0": r["status"] = "production (UI)"
    elif r["version"].startswith("12.0.0."): r["status"] = "production member (12.0.0)"
    elif r["version"] == "11.0.0": r["status"] = "superseded by 12.0.0 (kept as ensemble-v11 in the UI)"
    elif r["version"].startswith("11.0.0."): r["status"] = "superseded member"
w = csv.DictWriter(open(p, "w", newline=""), fieldnames=cols); w.writeheader(); w.writerows(rows)
print("promoted 12.0.0; calibration:", man.get("calibration"))
