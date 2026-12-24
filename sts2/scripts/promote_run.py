"""Promote a saved model in model_objects/runs to production, the way pipeline.st_promote does, from an existing bench instead of a pipeline run (the model was trained outside the pipeline).

  ../sts_cockpit_venv/bin/python -I scripts/promote_run.py --model set_V7_d128L4attn_surv_s0_1127 --bench v2_v7_models [--tol 0.002] [--reason "..."]

Gates as in the pipeline: (1) mean every-state log loss over the 3 heads, at most tol worse than the production model in the same bench ('current' rows); (2) enchantment effects (enchant_effects.py): the candidate's near-worst single-row swing from enchanting one card at most --ench-ratio (1.5) times production's, so erratic effects block a promotion without a to-do. Archives current.pt/.json under the
old candidate name, copies the model to current.pt (fresh mtime) and writes current.json with the bench metrics. Fingerprints are not recorded (the model did not come from pipeline stages)."""
import argparse, json, os, shutil, sys, time
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import enchant_effects as ee
M = "model_objects"; PROD = f"{M}/production"
COLS = ["weighting", "head", "rows", "mean_y", "mean_p", "log_loss", "auc", "ece", "brier", "precision", "recall", "f1"]
ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--bench", required=True); ap.add_argument("--tol", type=float, default=0.002); ap.add_argument("--reason", default=""); ap.add_argument("--ench-ratio", type=float, default=ee.RATIO, help="enchantment-effect gate (enchant_effects.py): the candidate's near-worst single-row swing from enchanting a card may be at most this many times production's; 0 = off")
a = ap.parse_args()
d = pd.read_csv(f"{M}/bench/{a.bench}/lift_by_act.csv"); d = d[d["subset"] == "all rows"]
ll = lambda name: float(d[(d["model"] == name) & (d["weighting"] == "every_state")]["log_loss"].mean())
cand, prod = ll(a.model), ll("current")
why = f"mean every-state log loss over the 3 heads: candidate {cand:.4f} vs production {prod:.4f} (tolerance {a.tol}); bench {a.bench}" + (f"; {a.reason}" if a.reason else "")
print(why)
assert cand <= prod + a.tol, "gate failed: not promoting"
R_, S_ = ee.effects(["production/current", f"runs/{a.model}"]); ee.save(R_, S_, f"promote_{a.model}")
ok_e, why_e = ee.gate(S_, f"runs/{a.model}", "production/current", a.ench_ratio); print(why_e); why += "; " + why_e
assert ok_e, "enchantment-effect gate failed: not promoting (--ench-ratio 0 skips it)"
import torch
ck = torch.load(f"{M}/runs/{a.model}.pt", map_location="cpu", weights_only=False); cfg = ck["config"]
old = json.load(open(f"{PROD}/current.json")); tag = old["candidate"]
os.makedirs(f"{PROD}/archive", exist_ok=True)
shutil.move(f"{PROD}/current.pt", f"{PROD}/archive/{tag}.pt"); shutil.move(f"{PROD}/current.json", f"{PROD}/archive/{tag}.json")
shutil.copyfile(f"{M}/runs/{a.model}.pt", f"{PROD}/current.pt")
meta = dict(candidate=a.model, run_id="manual-" + time.strftime("%Y%m%d-%H%M%S"), promoted_at=time.strftime("%Y-%m-%d %H:%M:%S"), reason=why, features=cfg.get("features"), variant="fliphard", seed=cfg.get("seed", 0),
            arch=cfg.get("arch"), head=cfg.get("head"), d=cfg.get("d"), layers=cfg.get("layers"), pool=cfg.get("pool"),
            data=old["data"], fingerprints=None,
            note="promoted by scripts/promote_run.py from runs/" + a.model + " (seed, features, head, size read from the checkpoint); the data block is copied from the previous production record and pipeline fingerprints are not recorded, so the pipeline train and evaluate stages are stale",
            metrics=d[d["model"] == a.model][COLS].to_dict("records"))
json.dump(meta, open(f"{PROD}/current.json", "w"), indent=1, default=str)
import calibration   # Platt layer for the new production model (calibration.py); the UI reads current.calibration.json
if os.path.exists(f"{PROD}/current.calibration.json"):
    shutil.move(f"{PROD}/current.calibration.json", f"{PROD}/archive/{tag}.calibration.json")
calibration.refresh(["production/current"], f"{PROD}/current.calibration.json")
print("promoted", a.model, "; archived previous production as", tag)
