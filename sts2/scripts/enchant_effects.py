"""Enchantment-effect check for a candidate model: how big and how erratic is the response to enchanting one held card? Run automatically by the promotion scripts (promote_run.py,
promote_ensemble.py, pipeline.py promote) so it is a gate, not a to-do.

  ../sts_cockpit_venv/bin/python -I scripts/enchant_effects.py --models production/current,runs/set_V9_x [--name check_name]      # a model spec with + is an ensemble: runs/a+runs/b+runs/c

Test (the old analyses/sts2_v8_extreme_effects.py, V9-aware): 40,000 test rows that hold no enchantment, a random held card gets each of the 20 kinds (V8 columns: the card's enchanted copy and the
kind count; V9 models also get the kind id and that kind's median amount / 10), and the change in the three milestone probabilities is recorded in points. An ensemble averages its members' per-row
changes. Models without enchantment inputs (V6, V7) are reported as not applicable.

Gate (gate()): the candidate's near-worst single-row swing (largest of |0.1th| and |99.9th| percentile over kinds and heads) may be at most RATIO times production's (default 1.5; --ench-ratio 0 in the
promotion scripts turns it off), and so may the share of rows that move more than 5 points for the most active kind. Production without enchantment inputs gives no baseline: the check passes and says so.
Writes model_objects/bench/<name>/enchant_effects.csv (per kind and head) and enchant_effects_summary.csv (per model)."""
import argparse, os, sys
import numpy as np, pandas as pd, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "ui", "server"))
import compare_v1_v5 as c, engine as E, set_net

RATIO = 1.5
_ROWS = {}


def _rows(n_rows, seed):
    if (n_rows, seed) not in _ROWS:
        rng = np.random.default_rng(seed)
        df = pd.read_csv("data/snapshots/test_all.csv.gz", keep_default_na=False, dtype={"relics": str, "cards": str, "ups": str})
        for col in ["relics", "cards", "ups"]:
            df[col] = df[col].map(lambda x: tuple(x.split("|")) if x else ())
        df = df[df["character"].isin(c.CHARS)].reset_index(drop=True)
        tab = c.ench_table()
        none = np.array([not any((ff < f or (f == 1 and ff == 1)) for _, _, ff in tab.get(h, ())) for h, f in zip(df["run_hash"].values, df["floor"].values)])
        df = df[none].reset_index(drop=True); df = df[df["cards"].map(len) > 0]
        _ROWS[(n_rows, seed)] = (df.iloc[rng.choice(len(df), n_rows, replace=False)].reset_index(drop=True), rng)
    return _ROWS[(n_rows, seed)]


def _amounts():
    a = {}
    for lst in c.ench_table2().values():
        for _, kind, _, am in lst:
            a.setdefault(kind, []).append(am)
    return {k: float(np.median(v)) for k, v in a.items()}


def _one(path, df, pick, amount, device):
    """per-row change in points, {kind: (n_rows_used, 3)} for one saved model; None when the model takes no enchantment inputs"""
    eng = E.Engine(f"model_objects/{path}.pt"); ver = eng.cfg.get("features", "V6")
    if ver not in ("V8", "V9"):
        return None
    net = eng.net.to(device); n, ne = len(eng.cards), len(c.ENCH_KINDS)
    X = c.design(df, ver, dict(cards=eng.cards, relics=eng.relics), "ann").toarray().astype(np.float32); W = X.shape[1]
    v9 = ver == "V9"; tail = 2 * n if v9 else 0

    def probs(X):
        o = []
        with torch.no_grad():
            for j in range(0, len(X), 8192):
                x = torch.from_numpy(X[j:j + 8192]).to(device)
                z = set_net.milestone_logits(net(x), (x[:, len(E.CHARS)] * 50.0).round(), asc=(x[:, len(E.CHARS) + 1] * 10.0).round()) if eng.surv else net(x)
                o.append(torch.sigmoid(z).cpu().numpy())
        return np.concatenate(o)
    base = probs(X); r = np.where(pick >= 0)[0]; out = {}
    for ki, kind in enumerate(c.ENCH_KINDS):
        X2 = X.copy()
        X2[r, W - tail - (n + ne) + pick[r]] = 1; X2[r, W - tail - ne + ki] = 1
        if v9:
            X2[r, W - 2 * n + pick[r]] = ki + 1; X2[r, W - n + pick[r]] = min(amount.get(kind, 1.0) / 10.0, 1.0)
        out[kind] = (probs(X2) - base)[r] * 100
    return out


def effects(specs, n_rows=40000, seed=0, device=None):
    """specs: list of model specs (path under model_objects without .pt; paths joined with + are an ensemble). -> (per kind and head DataFrame, per model summary DataFrame)"""
    device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
    if not any(E.Engine(f"model_objects/{p}.pt").cfg.get("features", "V6") in ("V8", "V9") for sp in specs for p in sp.split("+")):
        return pd.DataFrame(), pd.DataFrame([dict(model=sp, applicable=False) for sp in specs])   # nothing takes enchantment inputs: skip the 40,000 rows
    df, rng = _rows(n_rows, seed)
    vocab_cards = E.Engine(f"model_objects/{specs[0].split('+')[0]}.pt").cards; ci = {x: i for i, x in enumerate(vocab_cards)}
    pick = np.array([ci[rng.choice([k for k in cs if k in ci])] if any(k in ci for k in cs) else -1 for cs in df["cards"]])
    amount = _amounts(); rows, summ = [], []
    for spec in specs:
        res = [_one(p, df, pick, amount, device) for p in spec.split("+")]
        if any(r is None for r in res):
            summ.append(dict(model=spec, applicable=False)); continue
        res = {k: np.mean([r[k] for r in res], 0) for k in c.ENCH_KINDS}
        for kind, d in res.items():
            for h, head in enumerate(["act1", "act2", "win"]):
                x = d[:, h]; rows.append(dict(model=spec, kind=kind, head=head, mean_pts=x.mean(), p0_1=np.percentile(x, 0.1), p1=np.percentile(x, 1), p99=np.percentile(x, 99), p99_9=np.percentile(x, 99.9),
                                              min=x.min(), max=x.max(), pct_abs_gt5=(np.abs(x) > 5).mean() * 100))
        R = pd.DataFrame([r for r in rows if r["model"] == spec])
        summ.append(dict(model=spec, applicable=True, near_worst_pts=float(np.maximum(R["p0_1"].abs(), R["p99_9"].abs()).max()), worst_row_pts=float(np.maximum(R["min"].abs(), R["max"].abs()).max()),
                         max_pct_gt5=float(R["pct_abs_gt5"].max()), n_rows=int((pick >= 0).sum())))
    return pd.DataFrame(rows), pd.DataFrame(summ)


def gate(summ, cand, prod, ratio=RATIO):
    """(ok, text): the candidate's enchantment effects against production's, both rows of the summary frame"""
    if not ratio:
        return True, "enchantment-effect check off (ratio 0)"
    c_, p_ = summ[summ["model"] == cand].iloc[0], summ[summ["model"] == prod].iloc[0] if prod in set(summ["model"]) else None
    if not c_["applicable"]:
        return True, "enchantment-effect check not applicable (the candidate has no enchantment inputs)"
    if p_ is None or not p_["applicable"]:
        return True, f"enchantment-effect check: no baseline (production takes no enchantment inputs); candidate near-worst swing {c_['near_worst_pts']:.1f} points, worst row {c_['worst_row_pts']:.1f}"
    r1, r2 = c_["near_worst_pts"] / p_["near_worst_pts"], c_["max_pct_gt5"] / max(p_["max_pct_gt5"], 1e-9)
    ok = r1 <= ratio and r2 <= ratio
    return ok, (f"enchantment effects: near-worst single-row swing {c_['near_worst_pts']:.1f} vs production {p_['near_worst_pts']:.1f} points (x{r1:.2f}), most active kind moves {c_['max_pct_gt5']:.0f}% of rows by more than 5 points "
                f"vs {p_['max_pct_gt5']:.0f}% (x{r2:.2f}), worst row {c_['worst_row_pts']:.1f} vs {p_['worst_row_pts']:.1f}; limit x{ratio}")


def save(R, S, name):
    out = f"model_objects/bench/{name}"; os.makedirs(out, exist_ok=True)
    R.to_csv(f"{out}/enchant_effects.csv", index=False); S.to_csv(f"{out}/enchant_effects_summary.csv", index=False)


if __name__ == "__main__":
    os.chdir(ROOT)
    ap = argparse.ArgumentParser(); ap.add_argument("--models", required=True); ap.add_argument("--name", default="enchant_effects"); ap.add_argument("--n-rows", type=int, default=40000)
    ap.add_argument("--ratio", type=float, default=RATIO, help="gate: the first model against the last (candidate = last)")
    a = ap.parse_args(); specs = a.models.split(",")
    R, S = effects(specs, a.n_rows); save(R, S, a.name)
    pd.set_option("display.width", 200); print(S.round(2).to_string(index=False))
    if len(specs) > 1:
        print(gate(S, specs[-1], specs[0], a.ratio)[1])
