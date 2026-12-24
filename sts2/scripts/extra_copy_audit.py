"""Cards where an extra copy has no demonstrated benefit but the model still values it or recommends it.

  ../sts_cockpit_venv/bin/python -I scripts/extra_copy_audit.py --model ann_V6_allfloors_s0_flip --bench flip_nomod   ->  model_objects/bench/<bench>/extra_copy_audit.csv

Needs interaction_bench's copies and picks sections to have been run for the model (copy_curves.csv; cached decision scores).
 model_m2        the model's marginal log-odds (win head) of a 2nd copy on test decks holding none (copy_curves.csv marginal_2); model_m3 the 3rd
 data_2nd        observed effect of holding 2 copies instead of 1 on winning: logistic regression on finetune and test decks at floors 20, 30, 40, own-character runs only,
                 adjusted for ascension, deck size (and square), upgrades, floor; run-clustered se. data_1st is 1 copy vs none.
 dup_offers      test card rewards where this card was offered and one copy was already held; model_take_vs_skip the model's mean score of taking it minus skipping; model_top_rate
                 how often the model's top choice is that card; player_take_rate how often the player took it
"""
import argparse, os, sys, json
import numpy as np, pandas as pd, statsmodels.api as sm
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import interaction_bench as ib

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--bench", required=True)
ap.add_argument("--min-runs2", type=int, default=150)
a = ap.parse_args()
out = f"model_objects/bench/{a.bench}"
cur = pd.read_csv(f"{out}/copy_curves.csv")
cur = cur[cur["model"] == os.path.basename(a.model)].set_index("card")   # the bench file holds one block per model
assert len(cur), f"no copy curves for {a.model} in {out}/copy_curves.csv (run the bench with the copies section)"

# ---- observed effect of the 2nd copy
fr = []
for f in ["finetune_all", "test_all"]:
    for ch in pd.read_csv(f"data/snapshots/{f}.csv.gz", chunksize=500000, keep_default_na=False, dtype=str, usecols=["run_hash", "character", "ascension", "floor", "cards", "ups", "win"]):
        fr.append(ch[ch.floor.astype(int).isin([20, 30, 40])])
d = pd.concat(fr)
d["win"] = d.win.astype(int); d["asc"] = d.ascension.astype(int); d["fl"] = d.floor.astype(int)
d["deck"] = d.cards.map(lambda s: s.split("|") if s else []); d["n"] = d.deck.map(len); d["nup"] = d.ups.map(lambda s: len(s.split("|")) if s else 0)
cnt = {}
rows = []
for ch, g in d.groupby("character"):
    g = g.reset_index(drop=True)
    base = pd.DataFrame(dict(asc=g.asc, n=g.n, n2=g.n ** 2 / 100, nup=g.nup, f30=(g.fl == 30) * 1., f40=(g.fl == 40) * 1.))
    allc = pd.Series([x for dk in g.deck for x in set(dk)]).value_counts()
    for card in [c for c in allc.index if c in cur.index]:
        cp = g.deck.map(lambda dk: dk.count(card)).values
        n2 = int((cp >= 2).sum())
        if n2 < a.min_runs2 or (cp == 1).sum() < a.min_runs2:
            continue
        X = base.copy(); X["c1"] = (cp == 1) * 1.; X["c2"] = (cp >= 2) * 1.
        try:
            r = sm.Logit(g.win, sm.add_constant(X)).fit(disp=0, cov_type="cluster", cov_kwds={"groups": pd.factorize(g.run_hash)[0]})
        except Exception:
            continue
        c = r.params; V = r.cov_params()
        diff = c["c2"] - c["c1"]; se = float(np.sqrt(V.loc["c2", "c2"] + V.loc["c1", "c1"] - 2 * V.loc["c1", "c2"]))
        rows.append(dict(card=card, character=ch.replace("CHARACTER.", ""), runs_1=int((cp == 1).sum()), runs_2plus=n2, data_1st=c["c1"], data_1st_se=r.bse["c1"], data_2nd=diff, data_2nd_se=se))
D = pd.DataFrame(rows).set_index("card")

# ---- what the model recommends when a 2nd copy is offered
m = ib.load_models([a.model])[0]
info = pd.read_csv(f"{ib.B}/test_run_info.csv.gz", keep_default_na=False)
dec = ib.load_decisions("card", ib.main_bosses(info), m.vocab)
S = ib.score_decisions(m, dec, "card")[:, :, 2]
top = S.argmax(1); pick = dec["pick"].values
rec = []
for s in (1, 2, 3):
    o = dec[f"opt{s}"].values
    held = np.array([t.count(x) for t, x in zip(dec["cards"].values, o)])
    mk = held == 1
    rec.append(pd.DataFrame(dict(card=o[mk], take_vs_skip=(S[:, s] - S[:, 0])[mk], top=(top == s)[mk], taken=(pick == s)[mk])))
rec = pd.concat(rec).groupby("card").agg(dup_offers=("top", "size"), model_take_vs_skip=("take_vs_skip", "mean"), model_top_rate=("top", "mean"), player_take_rate=("taken", "mean"))

R = cur[["marginal_1", "marginal_2", "marginal_3", "cap_copies"]].rename(columns={"marginal_1": "model_m1", "marginal_2": "model_m2", "marginal_3": "model_m3"}).join(D).join(rec)   # every card with a model curve; the data columns are empty for cards with too few runs holding 2
R["data_2nd_z"] = R.data_2nd / R.data_2nd_se
R["gap_model_minus_data"] = R.model_m2 - R.data_2nd
R.sort_values("model_m2", ascending=False).to_csv(f"{out}/extra_copy_audit.csv")
print(len(R), "cards with enough runs holding 1 and 2+ copies")
