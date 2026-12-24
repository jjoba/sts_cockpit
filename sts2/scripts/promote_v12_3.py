"""Promote the 12.9.2 ensemble (12.9.1 recipe retrained on data through 2026-12-18; seeds 0 to 2) to production on the user's instruction (2026-12-19: "Promote it and fix make_split").
Archives the 12.9.1 manifest and calibration as production/ensemble_v12_9_1.*, writes production/ensemble.json (engine "v12", version 12.9.2) and the Platt file fitted by calibration_v12.py on the
staging manifest production/ensemble_v12_3.json (its .calibration.json), updates the registry. Members were copied into production/ensemble/ beforehand.
Comparison against 12.9.1: the 12-18 split reshuffled 77% of runs (fixed in make_split.py the same day), so the like-for-like gate is the 24,038 test runs neither ensemble trained on
(scratch clean_cmp.py; win log loss 0.4908 -> 0.4893, v0.115.0 0.5126 -> 0.5014; boss heads flat)."""
import csv, json, os, shutil, time
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
M = "model_objects"; PROD = f"{M}/production"
members = [f"set_V12_d128L4attn_surv_ep10_dup1d05s300_s{s}_1218" for s in (0, 1, 2)]
for m in members:
    assert os.path.exists(f"{PROD}/ensemble/{m}.pt"), m
assert json.load(open(f"{PROD}/ensemble.json"))["version"] == "12.9.1"
if not os.path.exists(f"{PROD}/ensemble_v12_9_1.json"):
    shutil.copyfile(f"{PROD}/ensemble.json", f"{PROD}/ensemble_v12_9_1.json"); shutil.copyfile(f"{PROD}/ensemble.calibration.json", f"{PROD}/ensemble_v12_9_1.calibration.json")
S = json.load(open("data/bench/v12_12.9.2_ensemble/summary.json"))["ensemble"]
metrics = [dict(weighting="every_state", head=h, rows=int(v["n"]), mean_y=v["base"], log_loss=v["log_loss"], auc=v["auc"], ece=v["ece"], brier=v["brier"], precision=v["precision"], recall=v["recall"], f1=v["f1"]) for h, v in S.items()]
why = ("12.9.2: the 12.9.1 recipe (copy prior decay 0.5, support 300 rows, K 8, every 2nd step) retrained on data through 2026-12-18 (v0.115.0 about 19,800 runs), three seeds; promoted by user request. "
       "Test ensemble (finished runs, every state, 12-18 split) log loss act 1 %.4f, act 2 %.4f, win %.4f (bench v12_12.9.2_ensemble). On the 24,038 test runs neither 12.9.1 nor 12.9.2 trained on: "
       "win 0.4908 -> 0.4893, act 1 0.4969 -> 0.4970, act 2 0.5596 -> 0.5594; v0.115.0 win 0.5126 -> 0.5014. Platt calibration from calibration_v12.py." % tuple(S[h]["log_loss"] for h in S))
man = dict(kind="ensemble", engine="v12", version="12.9.2", combine="mean of the members' probabilities per state", members=[f"ensemble/{m}.pt" for m in members], promoted_at=time.strftime("%Y-%m-%d %H:%M:%S"),
           reason=why, bench="v12_12.9.2_ensemble", metrics=metrics, calibration="ensemble.calibration.json")
shutil.copyfile(f"{PROD}/ensemble_v12_3.calibration.json", f"{PROD}/ensemble.calibration.json")
json.dump(man, open(f"{PROD}/ensemble.json", "w"), indent=1)
os.remove(f"{PROD}/ensemble_v12_3.json")
p = f"{M}/registry.csv"; rows = list(csv.DictReader(open(p))); cols = list(rows[0])
for r in rows:
    v = r["version"]
    if v == "12.9.2": r["status"] = "production (UI)"; r["trained"] = "2026-12-18/19"
    elif v.startswith("12.9.2."): r["status"] = "production member (12.9.2)"; r["trained"] = "2026-12-18/19"
    elif v == "12.9.1": r["status"] = "superseded by 12.9.2 (kept as ensemble_v12_9_1)"
    elif v.startswith("12.9.1."): r["status"] = "superseded member (kept for ensemble_v12_9_1)"
w = csv.DictWriter(open(p, "w", newline=""), fieldnames=cols); w.writeheader(); w.writerows(rows)
print("promoted 12.9.2")
