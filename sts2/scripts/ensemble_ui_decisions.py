"""What an ensemble changes for a player of the UI: the same decisions, scored the way ui/web/app.js scores them, by each member and by the ensemble.

  ../sts_cockpit_venv/bin/python -I scripts/ensemble_ui_decisions.py --members <m1>,<m2>,<m3> [--others production/current] --name v9_ensemble [--n-offers 3000 --n-states 250]

It drives the UI's own engine (ui/server/engine.Engine: the states a player can type, the "Extra copies count" default of the page, enchantment inputs left at 0 as in the UI) on real game states
from the held-out test decisions, so what is compared is what the page would show:
  * every option is scored as the state carried into the NEXT floor (app.js AHEAD = 1) against the same state without the change;
  * options are ranked by the page's blend BLEND x logit P(nearest boss) + (1 - BLEND) x logit P(win), BLEND = 0 by default (win only in act 3; app.js dlt / BLEND), the shown number is the change in win probability in points;
  * the ensemble is the mean of the members' probabilities per state, then the same blend.
Tabs covered: Add card with real offers (skip = baseline), Add card with the whole pool (top 5), Remove (top 3), Upgrade (top 3), Relic with real offers. Not covered: shop, rest site, events, ancient
(they are the same kind of one-state-against-another comparison, so the picture should carry over).
For each: how often members give the same top option, overlap of top lists, rank correlation of the options, the spread of the shown win-point change for the ensemble's top option, how often the
members disagree on take-versus-skip, and the cost, in the ensemble's own win points, of following one member instead of the ensemble. Output: model_objects/bench/<name>/ui_*.csv."""
import argparse, itertools, json, os, sys
import numpy as np, pandas as pd
from scipy.stats import spearmanr
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(ROOT, "ui", "server"))
import interaction_bench as ib
from engine import Engine

BLEND, ENDS = 0.0, (17, 33)   # the page default since 2026-12-13 (was 0.75); the Options page can change it
lg = lambda p: np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))
ap = argparse.ArgumentParser()
ap.add_argument("--members", required=True); ap.add_argument("--others", default=""); ap.add_argument("--name", default="ensemble")
ap.add_argument("--n-offers", type=int, default=3000); ap.add_argument("--n-states", type=int, default=250); ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
out = f"{ib.M}/bench/{a.name}"; os.makedirs(out, exist_ok=True)
mp = lambda n: f"{ib.M}/{n}.pt"
mem_names = a.members.split(","); oth_names = [x for x in a.others.split(",") if x]
ENG = {n: Engine(mp(n)) for n in mem_names + oth_names}
K = len(mem_names); rng = np.random.default_rng(a.seed)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.float_format", lambda v: f"{v:.4f}")
CAT = json.load(open(f"{ROOT}/ui/server/data/catalog.json")); CARD = {c["id"]: c for c in CAT["cards"]}
info = pd.read_csv(f"{ib.B}/test_run_info.csv.gz", keep_default_na=False); bosses = ib.main_bosses(info)


def counts(t):
    d = {}
    for x in t:
        d[x] = d.get(x, 0) + 1
    return d


def state(r, cards, ups, relics, floor=None):
    """a UI state from a decision row; cards / ups are tuples with repeats (ups = the upgraded copies). Scored at the next floor."""
    b = {f"act{k}": r[f"boss{k}"] for k in (1, 2, 3) if r[f"boss{k}"] not in ("", "OTHER")}
    if r.get("boss3b", "") not in ("", "OTHER"):
        b["act3b"] = r["boss3b"]
    return dict(character=r["character"].replace("CHARACTER.", ""), floor=int(r["floor"] if floor is None else floor) + 1, cards=counts(cards), ups=counts(ups), relics=list(relics),
                hp=int(r["hp"]), max_hp=int(r["max_hp"]), gold=int(r["gold"]), ascension=int(r["ascension"]), boss=b)


def probs(states):
    """members' probabilities (k, n, 3), then the ensemble (mean) and the other models: dict who -> (n, 3)"""
    P = {n: np.array(ENG[n].predict(states, clamp=False)) for n in mem_names + oth_names}
    P["ENSEMBLE"] = np.mean([P[n] for n in mem_names], 0)
    return P


def blend_gain(opt, base, floor1):
    """app.js dlt: rank key and win-point change of option states against the baseline, both (n, 3) probabilities; floor1 = the scored floor (next floor)"""
    k = np.where(floor1 <= ENDS[0], 0, np.where(floor1 <= ENDS[1], 1, 2))
    near = np.take_along_axis(opt, k[:, None], 1)[:, 0]; nbase = np.take_along_axis(base, k[:, None], 1)[:, 0]
    rk = np.where(k == 2, lg(opt[:, 2]) - lg(base[:, 2]), BLEND * (lg(near) - lg(nbase)) + (1 - BLEND) * (lg(opt[:, 2]) - lg(base[:, 2])))
    return rk, (opt[:, 2] - base[:, 2]) * 100


def run(label, items, topk, skip_baseline=False, player_slot=None):
    """items: list of (decision row, [option states], baseline state, option names). Returns one summary row dict per scenario and prints it."""
    nopt = max(len(it[1]) for it in items); n = len(items)
    flat = [s for it in items for s in it[1] + [it[2]]]
    P = probs(flat)
    RK = {w: np.full((n, nopt), np.nan) for w in P}; DW = {w: np.full((n, nopt), np.nan) for w in P}
    pos = 0
    for i, it in enumerate(items):
        m = len(it[1]); f1 = np.array([s["floor"] for s in it[1]])
        for w in P:
            rk, dw = blend_gain(P[w][pos:pos + m], np.repeat(P[w][pos + m:pos + m + 1], m, 0), f1)
            RK[w][i, :m] = rk; DW[w][i, :m] = dw
        pos += m + 1
    valid = ~np.isnan(RK["ENSEMBLE"])
    top = {w: np.where(valid, RK[w], -np.inf).argmax(1) for w in RK}
    r = dict(scenario=label, states=n, options_mean=float(valid.sum(1).mean()))
    pairs = list(itertools.combinations(mem_names, 2))
    r["top1_all_members_agree"] = float(np.mean([len({top[w][i] for w in mem_names}) == 1 for i in range(n)]))
    r["top1_pairwise_agree"] = float(np.mean([(top[x] == top[y]).mean() for x, y in pairs]))
    for w in mem_names + oth_names:
        r[f"top1_agrees_with_ensemble:{w.split('/')[-1]}"] = float((top[w] == top["ENSEMBLE"]).mean())
    def topset(w, kk):
        order = np.argsort(-np.where(valid, RK[w], -np.inf), 1)[:, :kk]
        return [set(o[valid[i][o]]) for i, o in enumerate(order)]
    if topk > 1:
        sets = {w: topset(w, topk) for w in RK}
        ov = lambda x, y: np.mean([len(sets[x][i] & sets[y][i]) / max(len(sets[x][i]), 1) for i in range(n)])
        r[f"top{topk}_overlap_pairwise"] = float(np.mean([ov(x, y) for x, y in pairs]))
        r[f"top{topk}_overlap_with_ensemble"] = float(np.mean([ov(w, "ENSEMBLE") for w in mem_names]))
    sp = []
    for i in range(n):
        v = valid[i]
        if v.sum() >= 3:
            sp.append(np.nanmean([spearmanr(RK[x][i, v], RK[y][i, v])[0] for x, y in pairs]))
    r["rank_corr_pairwise_mean"] = float(np.nanmean(sp)) if sp else np.nan
    ar = np.arange(n)
    dw_top = np.stack([DW[w][ar, top["ENSEMBLE"]] for w in mem_names], 0)               # members' shown win-point change for the ensemble's top option
    rngs = dw_top.max(0) - dw_top.min(0)
    r["shown_change_range_pp_mean"] = float(rngs.mean()); r["shown_change_range_pp_p90"] = float(np.percentile(rngs, 90))
    r["ensemble_top_change_pp_mean"] = float(DW["ENSEMBLE"][ar, top["ENSEMBLE"]].mean()); r["ensemble_top_change_pp_median"] = float(np.median(DW["ENSEMBLE"][ar, top["ENSEMBLE"]]))
    r["members_agree_on_sign_of_top_change"] = float((np.sign(dw_top).min(0) == np.sign(dw_top).max(0)).mean())
    ens_dw = DW["ENSEMBLE"]
    for w in mem_names + oth_names:
        cost = ens_dw[ar, top["ENSEMBLE"]] - ens_dw[ar, top[w]]
        r[f"cost_pp_following:{w.split('/')[-1]}"] = float(cost.mean()); r[f"share_cost_gt_0.5pp:{w.split('/')[-1]}"] = float((cost > 0.5).mean())
    s2 = np.sort(np.where(valid, ens_dw, -np.inf), 1); gap = s2[:, -1] - s2[:, -2] if nopt > 1 else np.full(n, np.inf)
    r["median_gap_top_vs_second_pp"] = float(np.median(gap[np.isfinite(gap)])) if np.isfinite(gap).any() else np.nan
    r["share_gap_smaller_than_member_range"] = float((gap < rngs).mean())
    if skip_baseline:     # offers against skipping: take when the best offer's blend is above 0
        take = {w: np.nanmax(np.where(valid, RK[w], -np.inf), 1) > 0 for w in RK}
        r["members_agree_take_vs_skip"] = float(np.mean([len({take[w][i] for w in mem_names}) == 1 for i in range(n)]))
        r["ensemble_take_rate"] = float(take["ENSEMBLE"].mean())
        for w in mem_names: r[f"take_rate:{w.split('/')[-1]}"] = float(take[w].mean())
        if player_slot is not None:
            rec = np.where(take["ENSEMBLE"], top["ENSEMBLE"] + 1, 0)
            r["ensemble_matches_player_pick"] = float((rec == player_slot).mean())
            for w in mem_names:
                recw = np.where(take[w], top[w] + 1, 0); r[f"matches_player_pick:{w.split('/')[-1]}"] = float((recw == player_slot).mean())
    print(f"\n== {label} =="); print(pd.Series(r).to_string())
    return r


results = []
# ---- card rewards with real offers
dec = ib.load_decisions("card", bosses, ENG[mem_names[0]].__dict__.get("vocab") or {"cards": ENG[mem_names[0]].cards})
dec = dec.iloc[rng.choice(len(dec), min(a.n_offers, len(dec)), replace=False)].reset_index(drop=True)
items = []
for _, r in dec.iterrows():
    base = state(r, r["cards"], r["ups"], r["relics"])
    opts = [state(r, r["cards"] + (r[f"opt{s}"],), r["ups"] + ((r[f"opt{s}"],) if r[f"up{s}"] else ()), r["relics"]) for s in (1, 2, 3)]
    items.append((r, opts, base, [r[f"opt{s}"] for s in (1, 2, 3)]))
results.append(run("Add card: real offers (skip = baseline)", items, 1, skip_baseline=True, player_slot=dec["pick"].values))
# ---- relic offers
rdec = ib.load_decisions("relic", bosses, {"relics": ENG[mem_names[0]].relics})
rdec = rdec.iloc[rng.choice(len(rdec), min(a.n_offers, len(rdec)), replace=False)].reset_index(drop=True)
items = [(r, [state(r, r["cards"], r["ups"], r["relics"] + (r[f"opt{s}"],)) for s in (1, 2, 3)], state(r, r["cards"], r["ups"], r["relics"]), None) for _, r in rdec.iterrows()]
results.append(run("Relic: real offers", items, 1))
# ---- whole-deck tabs on a sample of real states
sd = dec.iloc[rng.choice(len(dec), min(a.n_states, len(dec)), replace=False)]
pool_of = lambda ch: [c["id"] for c in CAT["cards"] if c["inm"] and c["own"] in (ch.lower(), "colorless") and c["rar"] in ("Common", "Uncommon", "Rare")]
items_pool, items_rm, items_up = [], [], []
for _, r in sd.iterrows():
    base = state(r, r["cards"], r["ups"], r["relics"]); cs, us = counts(r["cards"]), counts(r["ups"]); ch = r["character"].replace("CHARACTER.", "")
    pool = pool_of(ch); items_pool.append((r, [state(r, r["cards"] + (c,), r["ups"], r["relics"]) for c in pool], base, pool))
    rm = [c for c in cs if CARD.get(c, {}).get("inm")]
    def minus(c):
        cards = list(r["cards"]); cards.remove(c); ups = list(r["ups"])
        if us.get(c, 0) and cs[c] - us[c] <= 0: ups.remove(c)       # only upgraded copies left: one of them goes
        return state(r, tuple(cards), tuple(ups), r["relics"])
    if len(rm) >= 4: items_rm.append((r, [minus(c) for c in rm], base, rm))
    upc = [c for c in cs if CARD.get(c, {}).get("up") and CARD.get(c, {}).get("inm") and cs[c] - us.get(c, 0) > 0]
    def plus(c):
        ups = list(r["ups"]) + [c]; return state(r, r["cards"], tuple(ups), r["relics"])
    if len(upc) >= 4: items_up.append((r, [plus(c) for c in upc], base, upc))
results.append(run(f"Add card: whole pool ({len(items_pool)} states, ~{int(np.mean([len(i[1]) for i in items_pool]))} cards each)", items_pool, 5))
results.append(run(f"Remove a card ({len(items_rm)} states)", items_rm, 3))
results.append(run(f"Upgrade a card ({len(items_up)} states)", items_up, 3))
pd.DataFrame(results).T.to_csv(f"{out}/ui_decisions_summary.csv", header=False)
