"""Promote the 12.0.1 ensemble (3 seeds, data through 2026-12-11) to production on the user's instruction (2026-12-13: "Push it to production"). Archives the 12.0.0 manifest and calibration as
production/ensemble_v12_0.* (its members stay in production/ensemble/), writes production/ensemble.json (engine "v12", version 12.0.1) and the Platt file fitted by calibration_v12.py, updates the registry."""
import csv, json, os, shutil, time
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
M = "model_objects"; PROD = f"{M}/production"
members = [f"set_V12_d128L4attn_surv_ep10_s{s}_1211" for s in (0, 1, 2)]
if not os.path.exists(f"{PROD}/ensemble_v12_0.json"):
    shutil.copyfile(f"{PROD}/ensemble.json", f"{PROD}/ensemble_v12_0.json"); shutil.copyfile(f"{PROD}/ensemble.calibration.json", f"{PROD}/ensemble_v12_0.calibration.json")
S = json.load(open("data/bench/v12_12.0.1_ensemble/summary.json"))["ensemble"]
metrics = [dict(weighting="every_state", head=h, rows=int(v["n"]), mean_y=v["base"], log_loss=v["log_loss"], auc=v["auc"], ece=v["ece"], brier=v["brier"], precision=v["precision"], recall=v["recall"], f1=v["f1"]) for h, v in S.items()]
why = ("12.0.1: V12 recipe retrained on data through 2026-12-11 (v0.115 as its own era, mod-id filter, cleaned vocabulary, per-chunk token trimming), three seeds; promoted by user request. No like-for-like gate "
       "against 12.0.0 (different test split); test ensemble (finished runs, every state) log loss act 1 %.4f, act 2 %.4f, win %.4f (bench v12_12.0.1_ensemble). Platt calibration from calibration_v12.py." % tuple(S[h]["log_loss"] for h in S))
man = dict(kind="ensemble", engine="v12", version="12.0.1", combine="mean of the members' probabilities per state", members=[f"ensemble/{m}.pt" for m in members], promoted_at=time.strftime("%Y-%m-%d %H:%M:%S"),
           reason=why, bench="v12_12.0.1_ensemble", metrics=metrics, calibration="ensemble.calibration.json")
shutil.copyfile(f"{PROD}/ensemble_v12_1.calibration.json", f"{PROD}/ensemble.calibration.json")
json.dump(man, open(f"{PROD}/ensemble.json", "w"), indent=1)
os.remove(f"{PROD}/ensemble_v12_1.json")
p = f"{M}/registry.csv"; rows = list(csv.DictReader(open(p))); cols = list(rows[0])
for r in rows:
    if r["version"] == "12.0.1": r["status"] = "production (UI)"; r["trained"] = "2026-12-11/13"
    elif r["version"].startswith("12.0.1."): r["status"] = "production member (12.0.1)"
    elif r["version"] == "12.0.0": r["status"] = "superseded by 12.0.1 (kept as ensemble_v12_0)"
    elif r["version"].startswith("12.0.0."): r["status"] = "superseded member"
w = csv.DictWriter(open(p, "w", newline=""), fieldnames=cols); w.writeheader(); w.writerows(rows)
print("promoted 12.0.1")
