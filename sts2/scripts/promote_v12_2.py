"""Promote the 12.9.1 ensemble (copy prior decay 0.5, support 300 rows; seeds 0 to 2; data through 2026-12-11) to production on the user's instruction (2026-12-16: "Promote the new ensemble to prod when it's done").
Archives the 12.0.1 manifest and calibration as production/ensemble_v12_0_1.*, copies the members into production/ensemble/, writes production/ensemble.json (engine "v12", version 12.9.1) and the Platt file fitted by
calibration_v12.py (staging production/ensemble_v12_2.json + .calibration.json), updates the registry."""
import csv, json, os, shutil, time
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
M = "model_objects"; PROD = f"{M}/production"
members = ["set_V12_d128L4attn_surv_ep10_dup1d05s300_s0_1214", "set_V12_d128L4attn_surv_ep10_dup1d05s300_s1_1216", "set_V12_d128L4attn_surv_ep10_dup1d05s300_s2_1216"]
if not os.path.exists(f"{PROD}/ensemble_v12_0_1.json"):
    shutil.copyfile(f"{PROD}/ensemble.json", f"{PROD}/ensemble_v12_0_1.json"); shutil.copyfile(f"{PROD}/ensemble.calibration.json", f"{PROD}/ensemble_v12_0_1.calibration.json")
for m in members:
    if not os.path.exists(f"{PROD}/ensemble/{m}.pt"): shutil.copyfile(f"{M}/runs/{m}.pt", f"{PROD}/ensemble/{m}.pt")
S = json.load(open("data/bench/v12_12.9.1_ensemble/summary.json"))["ensemble"]
old = json.load(open("data/bench/v12_12.0.1_ensemble/summary.json"))["ensemble"]
metrics = [dict(weighting="every_state", head=h, rows=int(v["n"]), mean_y=v["base"], log_loss=v["log_loss"], auc=v["auc"], ece=v["ece"], brier=v["brier"], precision=v["precision"], recall=v["recall"], f1=v["f1"]) for h, v in S.items()]
why = ("12.9.1: 12.0.1 recipe plus a diminishing-returns copy prior (decay 0.5, support 300 rows, K 8, every 2nd step), three seeds, data through 2026-12-11; promoted by user request to control extrapolation to high copy counts. "
       "Test ensemble (finished runs, every state) log loss act 1 %.4f, act 2 %.4f, win %.4f against 12.0.1 %.4f, %.4f, %.4f (same test split; bench v12_12.9.1_ensemble). Platt calibration from calibration_v12.py."
       % (tuple(S[h]["log_loss"] for h in S) + tuple(old[h]["log_loss"] for h in S)))
man = dict(kind="ensemble", engine="v12", version="12.9.1", combine="mean of the members' probabilities per state", members=[f"ensemble/{m}.pt" for m in members], promoted_at=time.strftime("%Y-%m-%d %H:%M:%S"),
           reason=why, bench="v12_12.9.1_ensemble", metrics=metrics, calibration="ensemble.calibration.json")
shutil.copyfile(f"{PROD}/ensemble_v12_2.calibration.json", f"{PROD}/ensemble.calibration.json")
json.dump(man, open(f"{PROD}/ensemble.json", "w"), indent=1)
p = f"{M}/registry.csv"; rows = list(csv.DictReader(open(p))); cols = list(rows[0])
for r in rows:
    v = r["version"]
    if v == "12.9.1": r["status"] = "production (UI)"; r["trained"] = "2026-12-14/16"
    elif v.startswith("12.9.1."): r["status"] = "production member (12.9.1)"
    elif v == "12.0.1": r["status"] = "superseded by 12.9.1 (kept as ensemble_v12_0_1)"
    elif v.startswith("12.0.1."): r["status"] = "superseded member (kept for ensemble_v12_0_1)"
w = csv.DictWriter(open(p, "w", newline=""), fieldnames=cols); w.writeheader(); w.writerows(rows)
print("promoted 12.9.1")
