"""Roll production back from 12.9.2 to 12.9.1 on the user's instruction (2026-12-20: "Push 12.9.1 back into production. We're going to retrain 12.9.2 using the new splits. Whatever is going on with
model is making is hard to get out of act 1"). Archives the 12.9.2 manifest and calibration as production/ensemble_v12_9_2.*, restores production/ensemble.json and ensemble.calibration.json from
production/ensemble_v12_9_1.* (kept by promote_v12_3.py) with a new promoted_at and reason, updates the registry. The 12.9.2 members stay in production/ensemble/ (unused)."""
import csv, json, os, shutil, time
os.chdir(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
M = "model_objects"; PROD = f"{M}/production"
cur = json.load(open(f"{PROD}/ensemble.json")); assert cur["version"] == "12.9.2", cur["version"]
old = json.load(open(f"{PROD}/ensemble_v12_9_1.json")); assert old["version"] == "12.9.1"
for m in old["members"]:
    assert os.path.exists(f"{PROD}/{m}"), m
shutil.copyfile(f"{PROD}/ensemble.json", f"{PROD}/ensemble_v12_9_2.json"); shutil.copyfile(f"{PROD}/ensemble.calibration.json", f"{PROD}/ensemble_v12_9_2.calibration.json")
old["promoted_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
old["reason"] = ("Rolled back from 12.9.2 by user request (2026-12-20): 12.9.2 made act 1 hard in live play, recommendations suspected to come from its seed 2 member (Havoc first-copy lift +8.1 points against "
                 "+1.4 / +2.9 for the other seeds). 12.9.2 is retrained on the fixed, stable split as 12.9.3. Original 12.9.1 promotion: " + old["reason"])
shutil.copyfile(f"{PROD}/ensemble_v12_9_1.calibration.json", f"{PROD}/ensemble.calibration.json")
json.dump(old, open(f"{PROD}/ensemble.json", "w"), indent=1)
p = f"{M}/registry.csv"; rows = list(csv.DictReader(open(p))); cols = list(rows[0])
for r in rows:
    v = r["version"]
    if v == "12.9.1": r["status"] = "production (UI), restored 2026-12-20"
    elif v.startswith("12.9.1."): r["status"] = "production member (12.9.1)"
    elif v == "12.9.2": r["status"] = "rolled back 2026-12-20 (kept as ensemble_v12_9_2; act 1 recommendations)"
    elif v.startswith("12.9.2."): r["status"] = "rolled back member (kept for ensemble_v12_9_2)"
w = csv.DictWriter(open(p, "w", newline=""), fieldnames=cols); w.writeheader(); w.writerows(rows)
print("production is 12.9.1 again")
