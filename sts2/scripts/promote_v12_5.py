"""Promote the 12.9.3 ensemble (12.9.2 recipe retrained on the stable split, data through 2026-12-18; seeds 0 to 2) to production on the user's instruction (2026-12-21: "Promote 12.9.3").
Archives the 12.9.1 manifest and calibration (production since the 2026-12-20 rollback) as production/ensemble_v12_9_1.* (already there from the first promotion; left as is), writes
production/ensemble.json (engine "v12", version 12.9.3) and the Platt file fitted by calibration_v12.py on the staging manifest production/ensemble_v12_5.json, updates the registry.
Members were copied into production/ensemble/ beforehand. Comparison against 12.9.1 is like-for-like: same stable test split, neither trained on it (benches v12_12.9.3_ensemble and
v12_12.9.1_ensemble_split1220)."""
import csv, json, os, shutil, time
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
M = "model_objects"; PROD = f"{M}/production"
members = [f"set_V12_d128L4attn_surv_ep10_dup1d05s300_s{s}_1220" for s in (0, 1, 2)]
for m in members:
    assert os.path.exists(f"{PROD}/ensemble/{m}.pt"), m
assert os.path.exists(f"{PROD}/ensemble_v12_5.calibration.json"), "run calibration_v12.py on production/ensemble_v12_5.json first"
assert json.load(open(f"{PROD}/ensemble.json"))["version"] == "12.9.1"
if not os.path.exists(f"{PROD}/ensemble_v12_9_1.json"):
    shutil.copyfile(f"{PROD}/ensemble.json", f"{PROD}/ensemble_v12_9_1.json"); shutil.copyfile(f"{PROD}/ensemble.calibration.json", f"{PROD}/ensemble_v12_9_1.calibration.json")
S = json.load(open("data/bench/v12_12.9.3_ensemble/summary.json"))["ensemble"]
O = json.load(open("data/bench/v12_12.9.1_ensemble_split1220/summary.json"))["ensemble"]
metrics = [dict(weighting="every_state", head=h, rows=int(v["n"]), mean_y=v["base"], log_loss=v["log_loss"], auc=v["auc"], ece=v["ece"], brier=v["brier"], precision=v["precision"], recall=v["recall"], f1=v["f1"]) for h, v in S.items()]
why = ("12.9.3: the 12.9.2 recipe (copy prior decay 0.5, support 300 rows, K 8, every 2nd step) on data through 2026-12-18, retrained on the stable split (12-11 runs keep their part, new runs by hash), "
       "three seeds; promoted by user request 2026-12-21. Test ensemble (finished runs, every state, stable split) log loss act 1 / act 2 / win %.4f / %.4f / %.4f against 12.9.1 %.4f / %.4f / %.4f "
       "on the same runs (benches v12_12.9.3_ensemble, v12_12.9.1_ensemble_split1220); v0.115.0 win 0.5049 -> 0.5013, act 1 0.4971 -> 0.4885. Platt calibration from calibration_v12.py."
       % (tuple(S[h]["log_loss"] for h in S) + tuple(O[h]["log_loss"] for h in O)))
man = dict(kind="ensemble", engine="v12", version="12.9.3", combine="mean of the members' probabilities per state", members=[f"ensemble/{m}.pt" for m in members], promoted_at=time.strftime("%Y-%m-%d %H:%M:%S"),
           reason=why, bench="v12_12.9.3_ensemble", metrics=metrics, calibration="ensemble.calibration.json")
shutil.copyfile(f"{PROD}/ensemble_v12_5.calibration.json", f"{PROD}/ensemble.calibration.json")
json.dump(man, open(f"{PROD}/ensemble.json", "w"), indent=1)
os.remove(f"{PROD}/ensemble_v12_5.json")
p = f"{M}/registry.csv"; rows = list(csv.DictReader(open(p))); cols = list(rows[0])
for r in rows:
    v = r["version"]
    if v == "12.9.3": r["status"] = "production (UI), promoted 2026-12-21"
    elif v.startswith("12.9.3."): r["status"] = "production member (12.9.3)"
    elif v == "12.9.1": r["status"] = "superseded by 12.9.3 (kept as ensemble_v12_9_1)"
    elif v.startswith("12.9.1."): r["status"] = "superseded member (kept for ensemble_v12_9_1)"
w = csv.DictWriter(open(p, "w", newline=""), fieldnames=cols); w.writeheader(); w.writerows(rows)
print("promoted 12.9.3")
