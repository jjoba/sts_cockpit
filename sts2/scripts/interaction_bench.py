"""Benchmark of how well an sts2 model handles card and relic interactions and how closely it agrees with players. Modelled on the sts1 interaction bench.

  ../sts_cockpit_venv/bin/python -I scripts/interaction_bench.py --models ann_pf_w1024d4,logistic_ft_c0.1 --name best_v1 [--sections picks,relics,combos]

Inputs (all from the test split): data/snapshots/test_all.csv.gz (every floor of every test run), data/bench/test_{card,relic}_decisions.csv.gz and test_run_info.csv.gz
(scripts/extract_decisions.py), the combination lists of scripts/bench_combos.py. Models are files in model_objects/ (scripts/train_best.py); the first model is the one the
summary is about, the others are references (the additive logistic regression shows what "no interaction learned" looks like).

Sections
  picks    Card rewards (3 offers or skip). Each of the 4 outcomes is scored by the model as a state (deck with the card added), the best win-head logit is the model's choice.
           top1 = share of decisions where that is what the player did, next to always-skip and most-popular-card baselines; by act and by the boss of the act.
           calibration: win probability the model gives the state after the player's pick vs what happened, per card (run-clustered z).
           agreement: between models, same top choice, Kendall tau of the 4 outcomes, and the correlation of each card's average effect (logit of adding it vs skipping).
  relics   Same for the Ancient's relic offer at the start of each act (3 relics, no skip).
  combos   Does the model credit combinations of cards (and card + relic pairs) beyond the sum of their parts, and what is left over?
             model_interaction  counterfactual: add the items to held-out decks that hold none of them, mixed difference of the logit (0 = additive)
             residual           logistic regression of the real outcome on item presence with the model's logit as an offset; the coefficient of "all items present" (with every
                                smaller subset as a control) is the log-odds the model leaves unexplained, run-clustered. > 0 = the model undervalues the combination.
           Groups: curated (hypothesised synergies), discovered (high-lift pairs), null (random pairs, the noise floor).
  lift     Model quality by head and by the act the row is in, with the lift of each model over a reference model (--reference, default the last model): log loss, AUC, ECE,
           Brier per subset and the paired log loss gain (reference minus model, positive = better, run-clustered z). Subsets: head x act of the row, the same restricted to
           runs whose boss for that head is known, and per boss. This is where a boss-aware model should show: run it as --models <boss model>,<current best> --reference <current best>.
  upgrades Model-implied logit change from upgrading one plain copy of each card (real test decks that hold a plain copy, 150 per card, the upgraded copy added to ups), per head. A
           card is flagged when the mean effect is below zero; split by how many finetune training rows hold an upgraded copy (well supported 1,000+, rare under 1,000). In the game an
           upgrade is almost never worse, so a negative share is a sign the model soaked up selection (upgrades go with late floors and rich decks, players upgrade the wrong card).
  copies   Marginal value of the 1st..8th plain copy of each card the character can hold (decks holding none, copies added one at a time) on the win head, against the card's cap
           (copy_caps.json: the most copies held in 1,500+ training rows). Reports the mean marginal per copy, how much value the model still gives copies above the cap, and increasing
           returns inside the support. The picks section also reports copy_picks.csv: how often the model's top choice is a card the deck already holds k+ copies of, against how
           often the player took it (a ratio well above 1 = the model asks for too many copies).
  boss     The same residuals computed separately for runs that reached each act boss, using the head that ends at that boss (act 1 boss: beat_act1_boss, act 2: beat_act2_boss,
           act 3: win), rows from before that boss. combos_by_boss.csv has one line per combination, boss and model; heterogeneity.csv tests whether the residual differs between
           the bosses of an act (Cochran Q). boss_levels.csv is the model's calibration-in-the-large per boss (does it leave a boss-level shift unexplained). Today's models have
           no boss input, so their counterfactual interaction is the same for every boss; a boss-aware model implements `boss_aware = True` and `logits(df, bosses={act: boss})`
           and the bench then computes the interaction per boss and `observed_interaction = model interaction at that boss + residual`.
           Caveat: a boss is only logged when the boss fight happened, so these strata hold runs that reached it (act 1 boss 78% of runs, act 2 47%, act 3 33%).
"""
import argparse, itertools, json, os, sys, time
import numpy as np, pandas as pd, torch
from scipy.stats import chi2, spearmanr

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_v1_v5 as c
import bench_combos as bc

D, B, M = "data", "data/bench", "model_objects"
HEADS = c.HEADS
CHARS = ["IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL"]
MIN_FLOOR = 8          # combination rows are judged on decks from this floor on
MIN_RUNS = 30          # minimum runs holding the whole combination for a residual to count
BOSS_MIN_RUNS = 100    # bosses of fewer runs (mods) are pooled as OTHER
sigmoid = lambda z: 1 / (1 + np.exp(-z))
tup = lambda x: tuple(x.split("|")) if x else ()


# ---------------------------------------------------------------- models
class AnnModel:
    """The saved pretrain + finetune ANN. logits(df) -> (n, 3) heads. df has character, ascension, floor, hp, max_hp, gold, relics, cards, ups."""
    def __init__(self, path, device="cpu"):
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.vocab, cfg, self.path = ck["vocab"], ck["config"], path
        self.version = cfg.get("features", "V5")
        self.boss_aware = self.version in ("V6", "V7", "V8", "V9", "V10")
        if cfg.get("arch") == "set":   # set transformer (set_net.py, train_set.py)
            from set_net import SetNet
            self.surv = cfg.get("head") == "survival"   # per-floor hazards: the three milestone logits are derived by set_net.milestone_logits
            self.p3b = cfg.get("p3b", 0.48)
            self.net = SetNet(ck["n_in"], cfg["n_cards"], cfg["n_relics"], cfg["d"], cfg["layers"], cfg["heads"], cfg["dropout"], pool=cfg.get("pool", "mean"), n_out=cfg.get("n_out", 3), n_ench=cfg.get("n_ench", 0), n_ek=cfg.get("n_ek", 0), n_pot=cfg.get("n_pot", 0))
        else:
            self.surv = False
            self.net = c.Net(ck["n_in"], cfg["width"], cfg["depth"], cfg["dropout"])
        self.net.load_state_dict(ck["state"]); self.net.eval()
        if ck.get("caps"):
            self.net.set_caps(*ck["caps"])
        self.dev = torch.device(device if cfg.get("arch") == "set" else "cpu"); self.net.to(self.dev)   # --device mps (set models only: the MLP is cheap and c.Net keeps its caps on the CPU): the counterfactual passes are mostly forward passes of the set models (about 6-9x faster than CPU)
        self.name = os.path.splitext(os.path.basename(path))[0]

    def logits(self, df, bosses=None, batch=32768):
        """bosses = {act: boss id}: only these bosses are shown to the model (all others hidden), as if every row were in the last act, for the per-boss counterfactuals"""
        if bosses is not None and self.boss_aware:
            df = df.copy()
            for k in (1, 2, 3):
                df[f"boss{k}"] = bosses.get(k, "")
            df["act"] = 3
            if self.version in ("V7", "V8", "V9", "V10"):   # the per-boss counterfactuals show one act-3 boss; the second one stays hidden
                df["boss3b"] = ""
        out = []
        with torch.no_grad():
            for i in range(0, len(df), batch):
                X = c.design(df.iloc[i:i + batch], self.version, self.vocab, "ann")
                o = self.net(torch.from_numpy(X.toarray()).to(self.dev))
                if self.surv:
                    from set_net import milestone_logits
                    o = milestone_logits(o, torch.from_numpy((c.canonical_floor(df["floor"].values[i:i + batch], df["act"].values[i:i + batch], c.has_compass(df.iloc[i:i + batch])) if self.version in ("V7", "V8", "V9", "V10") else df["floor"].values[i:i + batch]).astype(np.float32)).to(self.dev), self.p3b, asc=torch.from_numpy(df["ascension"].values[i:i + batch].astype(np.float32)).to(self.dev))
                out.append(o.cpu().numpy())
        return np.concatenate(out).astype(np.float64)


class LogisticModel:
    boss_aware = False
    version = "V5"

    def __init__(self, path, vocab):
        z = np.load(path)
        self.coef, self.icpt, self.vocab, self.path = z["coef"], z["intercept"], vocab, path
        self.name = os.path.splitext(os.path.basename(path))[0]

    def logits(self, df, bosses=None, batch=65536):
        out = []
        for i in range(0, len(df), batch):
            X = c.design(df.iloc[i:i + batch], "V5", self.vocab, "logit")
            out.append(X @ self.coef.T + self.icpt)
        return np.concatenate(out).astype(np.float64)


def load_models(names, device="cpu"):
    vocab = json.load(open(f"{D}/pretrain_vocab.json"))
    ms = []
    for n in names:
        p = f"{M}/{n}.pt" if os.path.exists(f"{M}/{n}.pt") else f"{M}/{n}.npz"
        ms.append(AnnModel(p, device) if p.endswith(".pt") else LogisticModel(p, vocab))
    return ms


def cached(model, tag, make, data_file):
    """scores are cached per model file AND data file (name, size, mtime): regenerated data can come out in a different row order, and stale scores would silently misalign"""
    os.makedirs(f"{B}/cache", exist_ok=True)
    ds = os.stat(data_file)
    f = f"{B}/cache/{tag}_{model.name}_{int(os.stat(model.path).st_mtime)}_{ds.st_size}_{int(ds.st_mtime)}.npy"
    if not os.path.exists(f):
        np.save(f, make())
    return np.load(f)


# ---------------------------------------------------------------- data
def main_bosses(info):
    out = {}
    for a in (1, 2, 3):
        n = info[f"boss{a}"].value_counts()
        out[a] = sorted(n[(n >= BOSS_MIN_RUNS) & (n.index != "")].index)
    return out


def pool_bosses(df, bosses):
    for a in (1, 2, 3):
        df[f"boss{a}"] = np.where(df[f"boss{a}"].isin(bosses[a]) | (df[f"boss{a}"] == ""), df[f"boss{a}"], "OTHER")
    return df


_SECOND = {}


def second_bosses():
    if not _SECOND:
        t = pd.read_csv(f"{D}/snapshots/test_all.csv.gz", usecols=["run_hash", "boss3b"], keep_default_na=False).drop_duplicates("run_hash")
        _SECOND.update(dict(zip(t["run_hash"], t["boss3b"])))
    return _SECOND


def load_decisions(kind, bosses, vocab):
    d = pd.read_csv(f"{B}/test_{kind}_decisions.csv.gz", keep_default_na=False, dtype={"relics": str, "cards": str, "ups": str})
    for col in ["relics", "cards", "ups"]:
        d[col] = d[col].map(tup)
    d = pool_bosses(d, bosses)
    d["boss3b"] = d["run_hash"].map(second_bosses())   # V7 models: the second act-3 boss of the run (the decision files predate it)
    d["boss3b"] = d["boss3b"].fillna("")
    d = d[d["character"].isin(c.CHARS)]
    key = "cards" if kind == "card" else "relics"
    known = set(vocab[key])
    ok = np.ones(len(d), bool)
    for s in (1, 2, 3):
        ok &= d[f"opt{s}"].isin(known).values
    print(f"  {kind} decisions: {len(d)}, dropped {int((~ok).sum())} with an offer outside the model vocabulary", flush=True)
    return d[ok].reset_index(drop=True)


def load_rows(bosses):
    r = pd.read_csv(f"{D}/snapshots/test_all.csv.gz", keep_default_na=False, dtype={"relics": str, "cards": str, "ups": str})
    for col in ["relics", "cards", "ups"]:
        r[col] = r[col].map(tup)
    if "boss1" not in r.columns:   # snapshot files from before the seed rebuild: use the logged bosses
        info = pd.read_csv(f"{B}/test_run_info.csv.gz", keep_default_na=False)
        r = r.merge(info[["run_hash", "boss1", "boss2", "boss3"]], on="run_hash", how="left")
    r = pool_bosses(r, bosses)
    return r[r["character"].isin(c.CHARS)].reset_index(drop=True)


# ---------------------------------------------------------------- picks and relics
STATE_COLS = ["run_hash", "character", "ascension", "floor", "act", "hp", "max_hp", "gold", "relics", "cards", "ups", "boss1", "boss2", "boss3", "boss3b"]


def option_states(dec, kind, s):
    df = dec[STATE_COLS].copy()
    if s == 0:
        return df
    opt = dec[f"opt{s}"].values
    if kind == "card":
        df["cards"] = [t + (o,) for t, o in zip(dec["cards"].values, opt)]
        df["ups"] = [t + (o,) if u else t for t, o, u in zip(dec["ups"].values, opt, dec[f"up{s}"].values)]
    else:
        df["relics"] = [t + (o,) for t, o in zip(dec["relics"].values, opt)]
    return df


def score_decisions(model, dec, kind, chunk=40000):
    """(n, slots, 3): slot 0 = skip (cards only), then offers 1..3"""
    slots = [0, 1, 2, 3] if kind == "card" else [1, 2, 3]

    def make():
        out = []
        for i in range(0, len(dec), chunk):
            part = dec.iloc[i:i + chunk]
            z = [model.logits(option_states(part, kind, s)) for s in slots]
            out.append(np.stack(z, 1))
            print(f"    {model.name} {kind}: {min(i + chunk, len(dec))}/{len(dec)}", end="\r", flush=True)
        print()
        return np.concatenate(out)

    return cached(model, f"{kind}_dec{len(dec)}", make, f"{B}/test_{kind}_decisions.csv.gz")


def clustered_z(res, run):
    g = pd.Series(res).groupby(np.asarray(run)).sum().values
    return res.sum() / max(np.sqrt((g ** 2).sum()), 1e-12)


def kendall(Sa, Sb):
    k = Sa.shape[1]
    s = [np.sign(Sa[:, i] - Sa[:, j]) * np.sign(Sb[:, i] - Sb[:, j]) for i, j in itertools.combinations(range(k), 2)]
    return float(np.mean(s))


def run_decisions(models, dec, kind, name_out):
    """Player agreement, calibration after the pick, and model-vs-model agreement for one kind of decision."""
    S = {m.name: score_decisions(m, dec, kind)[:, :, 2] for m in models}   # win head
    pick = dec["pick"].values                                              # card: 0 skip, 1..3; relic: 1..3
    slot = pick if kind == "card" else pick - 1                            # column of S
    y = dec["win"].values.astype(float)
    n = len(dec)
    act = dec["act"].values
    groups = [("all", "all", np.ones(n, bool))] + [("act", str(a), act == a) for a in (1, 2, 3)]
    for a in (1, 2, 3):
        bs = dec[f"boss{a}"].values
        groups += [(f"boss_act{a}", b, (act == a) & (bs == b)) for b in sorted(set(bs) - {""})] + [(f"boss_act{a}", "(unknown)", (act == a) & (bs == ""))]
    rows = []
    base = {}
    if kind == "card":
        pop = pd.Series(np.concatenate([dec[f"opt{s}"].values[pick == s] for s in (1, 2, 3)])).value_counts() / pd.Series(np.concatenate([dec[f"opt{s}"].values for s in (1, 2, 3)])).value_counts()
        pop = pop.fillna(0)
        offer_pop = np.stack([dec[f"opt{s}"].map(pop).values for s in (1, 2, 3)], 1)
        base["always_skip"] = np.zeros(n, int)
        base["most_popular_card (in-sample)"] = 1 + offer_pop.argmax(1)
    else:
        pop = pd.Series(np.concatenate([dec[f"opt{s}"].values[pick == s] for s in (1, 2, 3)])).value_counts() / pd.Series(np.concatenate([dec[f"opt{s}"].values for s in (1, 2, 3)])).value_counts()
        pop = pop.fillna(0)
        base["most_popular_relic (in-sample)"] = np.stack([dec[f"opt{s}"].map(pop).values for s in (1, 2, 3)], 1).argmax(1)
        base["first_offer"] = np.zeros(n, int)
    for gt, g, mk in groups:
        if mk.sum() < 200:
            continue
        for mname, S_ in S.items():
            top = S_.argmax(1)
            r = dict(model=mname, group_type=gt, group=g, decisions=int(mk.sum()), top1=float((top == slot)[mk].mean()),
                     mean_rank=float((1 + (S_ > S_[np.arange(n), slot][:, None]).sum(1))[mk].mean()))
            if kind == "card":
                r.update(top2=float((S_[np.arange(n), slot] >= np.sort(S_, 1)[:, -2])[mk].mean()),
                         model_skip=float((top == 0)[mk].mean()), player_skip=float((pick == 0)[mk].mean()),
                         top1_among_picks=float((S_[:, 1:].argmax(1) + 1 == pick)[mk & (pick > 0)].mean()) if (mk & (pick > 0)).any() else np.nan)
            rows.append(r)
        for bname, bt in base.items():
            rows.append(dict(model=bname, group_type=gt, group=g, decisions=int(mk.sum()), top1=float(((bt == (pick if kind == "card" else pick - 1))[mk]).mean())))
    agree = pd.DataFrame(rows)
    agree.to_csv(f"{name_out}/{kind}_agreement_player.csv", index=False)
    if kind == "card":
        copy_suggestions(models, dec, S, card_caps(models[0].vocab)).to_csv(f"{name_out}/copy_picks.csv", index=False)

    # calibration of the win probability after the player's pick, per item
    cal = []
    for mname, S_ in S.items():
        sel = (pick > 0) if kind == "card" else np.ones(n, bool)
        p = sigmoid(S_[np.arange(n), slot])
        ids = np.where(sel, dec[[f"opt{s}" for s in (1, 2, 3)]].values[np.arange(n), np.maximum(pick, 1) - 1], "")
        df = pd.DataFrame(dict(item=ids, p=p, y=y, run=dec["run_hash"].values))[sel]
        for item, g in df.groupby("item"):
            if len(g) >= 200:
                res = (g["y"] - g["p"]).values
                cal.append(dict(model=mname, item=item, picks=len(g), mean_p=g["p"].mean(), mean_y=g["y"].mean(), rel_err=(g["p"].mean() - g["y"].mean()) / g["y"].mean(), z=clustered_z(res, g["run"].values)))
    cal = pd.DataFrame(cal)
    cal.to_csv(f"{name_out}/{kind}_calibration.csv", index=False)

    # model vs model
    pair = []
    names = [m.name for m in models]
    for a, b in itertools.combinations(names, 2):
        Sa, Sb = S[a], S[b]
        eff = {}
        for nm, S_ in ((a, Sa), (b, Sb)):
            e = {}
            for s in (1, 2, 3):
                col = S_[:, s] - S_[:, 0] if kind == "card" else S_[:, s - 1] - S_.mean(1)
                for item, v in pd.Series(col).groupby(dec[f"opt{s}"].values):
                    e.setdefault(item, []).append(v.values)
            eff[nm] = {k: np.concatenate(v) for k, v in e.items() if sum(len(x) for x in v) >= 100}
        common = sorted(set(eff[a]) & set(eff[b]))
        ea, eb = [eff[a][i].mean() for i in common], [eff[b][i].mean() for i in common]
        pair.append(dict(a=a, b=b, same_top_choice=float((Sa.argmax(1) == Sb.argmax(1)).mean()), mean_kendall_tau=kendall(Sa, Sb), items=len(common),
                         item_effect_spearman=float(spearmanr(ea, eb)[0]) if len(common) > 2 else np.nan, item_effect_pearson=float(np.corrcoef(ea, eb)[0, 1]) if len(common) > 2 else np.nan))
    pd.DataFrame(pair).to_csv(f"{name_out}/{kind}_agreement_models.csv", index=False)
    return agree, cal, pd.DataFrame(pair)


# ---------------------------------------------------------------- combos and boss
def irls(y, X, offset, w, cid, iters=8):
    k = X.shape[1]
    b = np.zeros(k)
    for _ in range(iters):
        p = sigmoid(offset + X @ b)
        H = X.T @ (X * (w * p * (1 - p))[:, None]) + 1e-6 * np.eye(k)
        step = np.linalg.solve(H, X.T @ (w * (y - p)))
        b += step
        if np.abs(step).max() < 1e-6:
            break
    p = sigmoid(offset + X @ b)
    H = X.T @ (X * (w * p * (1 - p))[:, None]) + 1e-6 * np.eye(k)
    starts = np.flatnonzero(np.r_[True, cid[1:] != cid[:-1]])
    Sc = np.add.reduceat(X * (w * (y - p))[:, None], starts, axis=0)
    Hi = np.linalg.inv(H)
    return b, np.sqrt(np.diag(Hi @ (Sc.T @ Sc) @ Hi))


def presence(df, items):
    need, idx = set(items), {i: [] for i in items}
    for r, (cards, relics) in enumerate(zip(df["cards"].values, df["relics"].values)):
        for x in set(cards) | set(relics):
            if x in need:
                idx[x].append(r)
    out = {}
    for i, v in idx.items():
        a = np.zeros(len(df), bool); a[v] = True; out[i] = a
    return out


def mixed_difference(model, ctx, items, bosses=None):
    """inclusion-exclusion of the logit over every subset of the items added to the context decks -> (n, 3)"""
    total = 0
    for s in range(len(items) + 1):
        for sub in itertools.combinations(items, s):
            df = ctx[STATE_COLS].copy()
            cards_add = [i for i in sub if not i.startswith("RELIC.")]
            relics_add = [i for i in sub if i.startswith("RELIC.")]
            if cards_add:
                df["cards"] = [t + tuple(cards_add) for t in df["cards"].values]
            if relics_add:
                df["relics"] = [t + tuple(relics_add) for t in df["relics"].values]
            total = total + (-1) ** (len(items) - s) * model.logits(df, bosses=bosses)
    return total


def hetero(group):
    """Cochran Q of the residual coefficients over the bosses of one act (needs 2+ bosses with enough runs)"""
    g = group[(group["n_runs_all"] >= MIN_RUNS) & np.isfinite(group["se"]) & (group["se"] > 0)]
    if len(g) < 2:
        return pd.Series(dict(bosses=len(g), q=np.nan, p=np.nan, spread=np.nan))
    w = 1 / g["se"] ** 2
    mean = (w * g["residual"]).sum() / w.sum()
    q = float((w * (g["residual"] - mean) ** 2).sum())
    return pd.Series(dict(bosses=len(g), q=q, p=float(chi2.sf(q, len(g) - 1)), spread=float(g["residual"].max() - g["residual"].min())))


def run_combos(models, R, Z, combos, bosses, out, n_context, seed):
    rng = np.random.default_rng(seed)
    n = len(R)
    Y = R[HEADS].values.astype(float)
    cid = pd.factorize(R["run_hash"].values)[0]
    ch = R["character"].str.replace("CHARACTER.", "", regex=False).values
    floor, act = R["floor"].values, R["act"].values
    items = sorted({i for cb in combos for i in cb["items"]})
    pres = presence(R, items)
    u = np.random.default_rng(7).random(n)
    # strata: (name, a, boss, head index, row mask)
    strata = [("pooled", 0, "ALL", h, Y[:, h] >= 0) for h in range(3)]
    for a in (1, 2, 3):
        known = R[f"boss{a}"].values != ""
        strata.append(("act", a, "ALL", a - 1, known & (Y[:, a - 1] >= 0)))
        for b in bosses[a]:
            strata.append(("boss", a, b, a - 1, (R[f"boss{a}"].values == b) & (Y[:, a - 1] >= 0)))
    rows, ctx_rows = [], []
    t0 = time.time()
    for k, cb in enumerate(combos):
        its, char = cb["items"], cb["char"]
        in_char = (ch == char) & (floor >= MIN_FLOOR)
        P = np.stack([pres[i] for i in its], 1)
        full = P.all(1)
        subs = [s for r_ in range(1, len(its) + 1) for s in itertools.combinations(range(len(its)), r_)]
        Xfull = np.column_stack([np.ones(n)] + [P[:, list(s)].all(1) for s in subs]).astype(float)
        # counterfactual contexts
        ok = (ch == char) & (floor >= 12) & (floor <= 40) & ~P.any(1)
        ci = np.flatnonzero(ok)
        ci = rng.choice(ci, n_context, replace=False) if len(ci) > n_context else ci
        ctx = R.iloc[ci]
        mi = {m.name: mixed_difference(m, ctx, list(its)).mean(0) if len(ci) else np.full(3, np.nan) for m in models}
        mi_boss = {}
        for m in models:
            if m.boss_aware:
                for a in (1, 2, 3):
                    for b in bosses[a]:
                        mi_boss[(m.name, a, b)] = mixed_difference(m, ctx, list(its), bosses={a: b}).mean(0)
        for sname, a, b, h, mask in strata:
            sel = mask & in_char
            any_p, none = sel & P.any(1), sel & ~P.any(1)
            rate = min(1.0, 150000 / max(none.sum(), 1))
            use = any_p | (none & (u < rate))
            w = np.where(any_p[use], 1.0, 1 / rate)
            nfull, runs_full = int((sel & full).sum()), len(np.unique(cid[sel & full]))
            for m in models:
                coef = se = level = np.nan
                if runs_full >= 10:
                    bb, ss = irls(Y[use, h], Xfull[use], Z[m.name][use, h], w, cid[use])
                    coef, se, level = bb[-1], ss[-1], bb[0]
                base_mi = mi[m.name][h]
                if sname == "boss" and m.boss_aware:
                    base_mi = mi_boss[(m.name, a, b)][h]
                rows.append(dict(char=char, combo=" + ".join(its), size=len(its), kind=cb["kind"], why=cb["why"], model=m.name, stratum=sname, act=a, boss=b, head=HEADS[h],
                                 n_rows_all=nfull, n_runs_all=runs_full, model_interaction=base_mi, residual=coef, se=se, z=coef / se if se and np.isfinite(se) and se > 0 else np.nan,
                                 observed_interaction=base_mi + coef, boss_aware=m.boss_aware))
        if (k + 1) % 20 == 0:
            print(f"  combos {k + 1}/{len(combos)}  {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(f"{out}/combos_all_strata.csv", index=False)
    df[df["stratum"] == "pooled"].to_csv(f"{out}/combos.csv", index=False)
    byb = df[df["stratum"].isin(["boss", "act"])]
    byb.to_csv(f"{out}/combos_by_boss.csv", index=False)
    het = byb[byb["stratum"] == "boss"].groupby(["char", "combo", "kind", "model", "act"]).apply(hetero).reset_index()
    het.to_csv(f"{out}/heterogeneity.csv", index=False)

    # boss levels: calibration in the large per boss
    lv = []
    for m in models:
        for sname, a, b, h, mask in strata:
            if sname == "pooled" or mask.sum() < 500:
                continue
            bb, ss = irls(Y[mask, h], np.ones((int(mask.sum()), 1)), Z[m.name][mask, h], np.ones(int(mask.sum())), cid[mask])
            lv.append(dict(model=m.name, act=a, boss=b, head=HEADS[h], rows=int(mask.sum()), runs=len(np.unique(cid[mask])), mean_y=float(Y[mask, h].mean()),
                           mean_p=float(sigmoid(Z[m.name][mask, h]).mean()), level=bb[0], se=ss[0]))
    lv = pd.DataFrame(lv)
    lv["level_vs_act"] = lv["level"] - lv.groupby(["model", "act"])["level"].transform(lambda s: s[lv.loc[s.index, "boss"] == "ALL"].iloc[0])
    lv.to_csv(f"{out}/boss_levels.csv", index=False)
    return df, het, lv



def card_caps(vocab):
    f = f"{B}/copy_caps.json"
    caps = json.load(open(f)) if os.path.exists(f) else {}
    return {card: caps.get(card, [6, 6]) for card in vocab["cards"]}


def copy_suggestions(models, dec, S, caps):
    """How often the model's top choice is a card the deck already holds k or more copies of, against how often the player took that card."""
    n = len(dec)
    held = np.stack([[t.count(o) for t, o in zip(dec["cards"].values, dec[f"opt{s}"].values)] for s in (1, 2, 3)], 1)
    cap = np.stack([[caps.get(o, [6, 6])[0] for o in dec[f"opt{s}"].values] for s in (1, 2, 3)], 1)
    pick = dec["pick"].values
    rows = []
    for m in models:
        top = S[m.name].argmax(1)
        for label, mask in [(f"holds >= {k} copies", held >= k) for k in (1, 2, 3, 4, 5)] + [("holds >= cap copies", held >= cap)]:
            o = np.zeros((n, 3), bool)
            offered = mask
            top_is = np.stack([top == s for s in (1, 2, 3)], 1) & offered
            pick_is = np.stack([pick == s for s in (1, 2, 3)], 1) & offered
            rows.append(dict(model=m.name, offered_card=label, offers=int(offered.sum()), model_top_rate=float(top_is.sum() / max(offered.sum(), 1)), player_pick_rate=float(pick_is.sum() / max(offered.sum(), 1)),
                             ratio=float(top_is.sum() / max(pick_is.sum(), 1))))
    return pd.DataFrame(rows)


def run_multipicks(models, dec, out, ref=None):
    """Agreement with the player on decisions that involve a card the deck already holds (a second, third... copy).

    held[s] = copies of offer s already in the deck. Subsets: the player took a card held k or more times; any offer is held k or more times; the player picked a new card.
    Per model: top-1 agreement with the player, top-2, mean rank of the player's pick, how often the model picks a duplicate / skips. Pairwise: on decisions where two models
    disagree about the top choice, how often each one is right (with a run-clustered z for the difference)."""
    S = {m.name: score_decisions(m, dec, "card")[:, :, 2] for m in models}
    n = len(dec)
    pick = dec["pick"].values
    held = np.stack([[t.count(o) for t, o in zip(dec["cards"].values, dec[f"opt{s}"].values)] for s in (1, 2, 3)], 1)
    held_pick = np.where(pick > 0, held[np.arange(n), np.maximum(pick, 1) - 1], -1)
    caps = card_caps(models[0].vocab)
    cap = np.stack([[caps.get(o, [6, 6])[0] for o in dec[f"opt{s}"].values] for s in (1, 2, 3)], 1)
    cap_pick = np.where(pick > 0, cap[np.arange(n), np.maximum(pick, 1) - 1], 99)
    subsets = [("all decisions", np.ones(n, bool)), ("player skipped", pick == 0), ("player took a new card (0 held)", held_pick == 0)]
    subsets += [(f"player took a card already held >= {k}", held_pick >= k) for k in (1, 2, 3, 4)]
    subsets += [("player took a card at or above its cap", (pick > 0) & (held_pick >= cap_pick))]
    subsets += [(f"an offer is held >= {k}", (held >= k).any(1)) for k in (1, 2, 3)]
    subsets += [("an offer is at or above its cap", (held >= cap).any(1))]
    rows = []
    for label, mk in subsets:
        if mk.sum() < 100:
            continue
        for name, S_ in S.items():
            top = S_.argmax(1)
            top_held = np.where(top > 0, held[np.arange(n), np.maximum(top, 1) - 1], -1)
            rank = 1 + (S_ > S_[np.arange(n), pick][:, None]).sum(1)
            rows.append(dict(model=name, subset=label, decisions=int(mk.sum()), runs=int(dec["run_hash"][mk].nunique()), top1=float((top == pick)[mk].mean()),
                             top2=float((rank <= 2)[mk].mean()), mean_rank=float(rank[mk].mean()), model_skip=float((top == 0)[mk].mean()),
                             model_top_is_held=float((top_held >= 1)[mk].mean()), player_took_held=float((held_pick >= 1)[mk].mean())))
    res = pd.DataFrame(rows)
    res.to_csv(f"{out}/multipick_agreement.csv", index=False)
    pairs = []
    names = list(S)
    for a, b in itertools.combinations(names, 2):
        ta, tb = S[a].argmax(1), S[b].argmax(1)
        for label, mk in subsets:
            d = mk & (ta != tb)
            if mk.sum() < 100 or d.sum() < 20:
                continue
            ca, cb = (ta == pick)[d], (tb == pick)[d]
            diff = ca.astype(float) - cb.astype(float)
            pairs.append(dict(a=a, b=b, subset=label, decisions=int(mk.sum()), disagree=int(d.sum()), share_disagree=float(d.sum() / mk.sum()), a_right=int(ca.sum()), b_right=int(cb.sum()),
                              net_a_minus_b_per_decision=float(diff.sum() / mk.sum()), z=float(clustered_z(diff, dec["run_hash"].values[d]))))
    pd.DataFrame(pairs).to_csv(f"{out}/multipick_pairs.csv", index=False)
    return res, pd.DataFrame(pairs)


def plain_rows(R, vocab_cards):
    """card -> row indices of decks holding a plain (not upgraded) copy"""
    from collections import Counter
    idx = {c_: [] for c_ in vocab_cards}
    for r, (cards, ups) in enumerate(zip(R["cards"].values, R["ups"].values)):
        uc = Counter(ups)
        for card, k in Counter(cards).items():
            if card in idx and k > uc.get(card, 0):
                idx[card].append(r)
    return idx


def run_upgrades(models, R, out, vocab, n_per_card=150, seed=0):
    rng = np.random.default_rng(seed)
    sup = np.load(f"{B}/copy_support.npz") if os.path.exists(f"{B}/copy_support.npz") else None
    support = dict(zip(sup["cards"], sup["finetune_ups"][:, 0])) if sup is not None else {}
    idx = plain_rows(R, vocab["cards"])
    base, up, meta = [], [], []
    for card, rows in idx.items():
        if len(rows) < 30:
            continue
        sel = rng.choice(rows, min(n_per_card, len(rows)), replace=False)
        b = R.iloc[sel][STATE_COLS]
        u = b.copy(); u["ups"] = [t + (card,) for t in b["ups"].values]
        base.append(b); up.append(u); meta += [card] * len(sel)
    base, up, meta = pd.concat(base), pd.concat(up), np.array(meta)
    recs = []
    for m in models:
        eff = m.logits(up) - m.logits(base)
        df = pd.DataFrame(eff, columns=HEADS); df["card"] = meta
        g = df.groupby("card")
        t = g[HEADS].mean(); t["share_rows_negative_win"] = g["win"].agg(lambda s: (s < 0).mean()); t["contexts"] = g.size()
        t["upgraded_rows_finetune"] = [support.get(card, 0) for card in t.index]
        t["model"] = m.name
        recs.append(t.reset_index())
    eff = pd.concat(recs)
    eff.to_csv(f"{out}/upgrade_effects.csv", index=False)
    eff["support"] = np.where(eff["upgraded_rows_finetune"] >= 1000, "well supported (1000+ rows)", "rare (under 1000 rows)")
    summ = eff.groupby(["model", "support"]).agg(cards=("card", "size"), mean_effect_win=("win", "mean"), min_effect_win=("win", "min"), share_negative=("win", lambda s: (s < 0).mean()),
                                                  share_below_minus_005=("win", lambda s: (s < -0.05).mean()),
                                                  share_negative_act1=("beat_act1_boss", lambda s: (s < 0).mean())).reset_index()
    summ.to_csv(f"{out}/summary_upgrades.csv", index=False)
    return eff, summ


def run_copies(models, R, out, vocab, max_m=8, n_ctx=100, seed=0):
    rng = np.random.default_rng(seed)
    caps = card_caps(vocab)
    al = json.load(open(f"{B}/allowed.json"))
    ch = R["character"].str.replace("CHARACTER.", "", regex=False).values
    fl = R["floor"].values
    pool = {chn: np.flatnonzero((ch == chn) & (fl >= 10) & (fl <= 40)) for chn in CHARS}
    frames, meta = [], []
    for card in vocab["cards"]:
        chars = [chn for chn in CHARS if card in al.get("CHARACTER." + chn, [])]
        if not chars:
            continue
        cand = np.concatenate([rng.choice(pool[chn], min(400, len(pool[chn])), replace=False) for chn in chars])
        cand = cand[[card not in t for t in R["cards"].values[cand]]]
        if len(cand) < 30:
            continue
        sel = rng.choice(cand, min(n_ctx, len(cand)), replace=False)
        b = R.iloc[sel][STATE_COLS]
        for k in range(max_m + 1):
            f = b.copy(); f["cards"] = [t + (card,) * k for t in b["cards"].values]
            frames.append(f); meta += [(card, k)] * len(f)
    df = pd.concat(frames); meta = pd.DataFrame(meta, columns=["card", "m"])
    recs = []
    for mdl in models:
        L = mdl.logits(df)[:, 2]
        t = pd.DataFrame(dict(card=meta["card"].values, m=meta["m"].values, z=L)).groupby(["card", "m"])["z"].mean().unstack("m")
        marg = t.diff(axis=1).iloc[:, 1:]
        marg.columns = [f"marginal_{k}" for k in marg.columns]
        marg["cap_copies"] = [caps[c_][0] for c_ in marg.index]; marg["model"] = mdl.name
        recs.append(marg.reset_index())
    cur = pd.concat(recs)
    cur.to_csv(f"{out}/copy_curves.csv", index=False)
    rows = []
    for mname, g in cur.groupby("model"):
        mc = [f"marginal_{k}" for k in range(1, max_m + 1)]
        mat = g[mc].values; cap = g["cap_copies"].values
        r = dict(model=mname, cards=len(g), **{f"mean_marginal_{k}": float(mat[:, k - 1].mean()) for k in range(1, max_m + 1)})
        above1 = [mat[i, cap[i]] for i in range(len(g)) if cap[i] < max_m]          # marginal of the (cap+1)th copy
        above2 = [mat[i, cap[i] + 1] for i in range(len(g)) if cap[i] + 1 < max_m]
        r.update(cards_with_cap_below_8=len(above1), mean_marginal_cap_plus_1=float(np.mean(above1)), share_cap_plus_1_above_002=float(np.mean(np.array(above1) > 0.02)),
                 mean_marginal_cap_plus_2=float(np.mean(above2)), share_cap_plus_2_above_002=float(np.mean(np.array(above2) > 0.02)))
        inc = [(mat[i, k] - mat[i, k - 1]) > 0.05 for i in range(len(g)) for k in range(1, min(cap[i], max_m))]   # second difference inside the support
        r["share_increasing_returns_in_support"] = float(np.mean(inc)) if inc else np.nan
        rows.append(r)
    summ = pd.DataFrame(rows)
    summ.to_csv(f"{out}/summary_copies.csv", index=False)
    return cur, summ


def row_logits(models, R):
    return {m.name: cached(m, f"rows{len(R)}", lambda m=m: m.logits(R), f"{D}/snapshots/test_all.csv.gz") for m in models}


def wmetrics(y, p, w):
    """log loss, Brier, ECE (10 equal-width bins) and AUC with row weights"""
    from sklearn.metrics import roc_auc_score
    p = np.clip(p, 1e-6, 1 - 1e-6)
    ll = np.average(-(y * np.log(p) + (1 - y) * np.log(1 - p)), weights=w)
    bins = np.minimum((p * 10).astype(int), 9)
    ece = sum(abs(np.average(p[bins == k], weights=w[bins == k]) - np.average(y[bins == k], weights=w[bins == k])) * w[bins == k].sum() / w.sum() for k in range(10) if (bins == k).any())
    pos = p >= 0.5
    tp, fp, fn = (w * (pos & (y == 1))).sum(), (w * (pos & (y == 0))).sum(), (w * (~pos & (y == 1))).sum()
    prec, rec = tp / (tp + fp) if tp + fp else np.nan, tp / (tp + fn) if tp + fn else np.nan
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else np.nan
    return dict(mean_p=np.average(p, weights=w), log_loss=ll, brier=np.average((p - y) ** 2, weights=w), ece=ece, auc=roc_auc_score(y, p, sample_weight=w), precision=prec, recall=rec, f1=f1)


def run_lift(models, R, Z, bosses, out, reference):
    """Metrics per model and lift over the reference, by head and act of the row, and by boss.
    Two weightings: every_state (each row once: the states a live run passes through, so long runs count more) and run_equal (each run once, 1 / rows of the run:
    the weighting of the 4-floors-per-run training and test samples)."""
    Y = R[HEADS].values.astype(float)
    cid = pd.factorize(R["run_hash"].values)[0]
    act = R["act"].values
    per_run = 1.0 / np.bincount(cid)[cid]
    subsets = []
    for h in range(3):
        bs = R[f"boss{h + 1}"].values
        subsets.append((h, "all rows", "-", Y[:, h] >= 0))
        for a in (1, 2, 3):
            if a > h + 1 and h < 2:
                continue
            subsets.append((h, f"rows in act {a}", "-", (Y[:, h] >= 0) & (act == a)))
            subsets.append((h, f"rows in act {a}, boss of act {h + 1} known", "-", (Y[:, h] >= 0) & (act == a) & (bs != "")))
        for b in bosses[h + 1]:
            subsets.append((h, f"boss of act {h + 1}", b, (Y[:, h] >= 0) & (bs == b)))
        # the seed rebuild is least accurate at low ascension (A0-2: 65-79%, A3-9: 90-97%, A10: 97-99%), so a boss input should help most where it is most accurate
        for band, lo, hi in (("A0-2", 0, 2), ("A3-9", 3, 9), ("A10", 10, 99)):
            inb = (R["ascension"].values >= lo) & (R["ascension"].values <= hi)
            subsets.append((h, f"ascension {band}", "-", (Y[:, h] >= 0) & inb))
            for a in (1, 2, 3):
                if a > h + 1 and h < 2:
                    continue
                subsets.append((h, f"rows in act {a}, ascension {band}", "-", (Y[:, h] >= 0) & (act == a) & inb))
    rows = []
    for wname, wt in (("every_state", np.ones(len(R))), ("run_equal", per_run)):
        for h, name, boss, mask in subsets:
            if mask.sum() < 500 or len(np.unique(Y[mask, h])) < 2:
                continue
            y, w, runs = Y[mask, h], wt[mask], cid[mask]
            pr = np.clip(sigmoid(Z[reference][mask, h]), 1e-6, 1 - 1e-6)
            ll_ref = -(y * np.log(pr) + (1 - y) * np.log(1 - pr))
            auc_ref = wmetrics(y, pr, w)["auc"]
            for m in models:
                p = np.clip(sigmoid(Z[m.name][mask, h]), 1e-6, 1 - 1e-6)
                gain = ll_ref + (y * np.log(p) + (1 - y) * np.log(1 - p))
                g = pd.Series(w * gain).groupby(runs).sum().values
                se = np.sqrt((g ** 2).sum()) / w.sum()
                mt = wmetrics(y, p, w)
                rows.append(dict(weighting=wname, head=HEADS[h], subset=name, boss=boss, model=m.name, rows=int(mask.sum()), runs=len(np.unique(runs)), mean_y=np.average(y, weights=w), **mt,
                                 reference=reference, lift_log_loss=float(np.average(gain, weights=w)), lift_se=float(se), lift_z=float(np.average(gain, weights=w) / se) if se > 0 else np.nan,
                                 lift_auc=mt["auc"] - auc_ref))
    df = pd.DataFrame(rows)
    df.to_csv(f"{out}/lift_by_act.csv", index=False)
    return df


def boss_headroom(models, R, Z, bosses, out):
    """Log loss a model would gain from knowing the boss, as far as a per-boss level shift goes. Both fits share one intercept (runs that reach a boss are a selected group, so the
    model's level is off for all bosses alike); the gain is the log loss with that intercept alone minus the log loss with a per-boss shift added on top (3-6 parameters fitted in
    sample on the test rows, so the optimism is negligible). A ceiling for a main-effect boss input, not for boss x card interactions. Head a ends at the act-a boss; rows from runs
    that reached that boss; gain by the act the row is in, with both weightings."""
    Y = R[HEADS].values.astype(float)
    cid = pd.factorize(R["run_hash"].values)[0]
    per_run = 1.0 / np.bincount(cid)[cid]
    act = R["act"].values
    rows = []
    for m in models:
        for a in (1, 2, 3):
            h = a - 1
            b = R[f"boss{a}"].values
            known = (b != "") & (Y[:, h] >= 0)
            names = sorted(set(b[known]))
            X = np.stack([(b[known] == n).astype(float) for n in names[1:]], 1)
            y, off, runs = Y[known, h], Z[m.name][known, h], cid[known]
            ones = np.ones((len(y), 1))
            c0, _ = irls(y, ones, off, np.ones(len(y)), runs)
            c1, _ = irls(y, np.hstack([ones, X]), off, np.ones(len(y)), runs)
            coef = c1[1:]
            p0, p1 = np.clip(sigmoid(off + c0[0]), 1e-6, 1 - 1e-6), np.clip(sigmoid(off + c1[0] + X @ coef), 1e-6, 1 - 1e-6)
            l0, l1 = -(y * np.log(p0) + (1 - y) * np.log(1 - p0)), -(y * np.log(p1) + (1 - y) * np.log(1 - p1))
            for wname, wt in (("every_state", np.ones(len(y))), ("run_equal", per_run[known])):
                for label, mk in [("all rows of runs that reached the boss", np.ones(len(y), bool))] + [(f"rows in act {k}", act[known] == k) for k in (1, 2, 3) if k <= max(a, 1) or a == 3]:
                    if mk.sum() < 500:
                        continue
                    rows.append(dict(model=m.name, boss_of_act=a, head=HEADS[h], weighting=wname, subset=label, rows=int(mk.sum()), runs=len(np.unique(runs[mk])),
                                     log_loss=np.average(l0[mk], weights=wt[mk]), log_loss_with_boss_shift=np.average(l1[mk], weights=wt[mk]),
                                     headroom=np.average(l0[mk] - l1[mk], weights=wt[mk]), shift_sd=float(np.sqrt(np.average((X[mk] @ coef - np.average(X[mk] @ coef, weights=wt[mk])) ** 2, weights=wt[mk])))))
    df = pd.DataFrame(rows)
    df.to_csv(f"{out}/boss_headroom.csv", index=False)
    return df


def summarise_combos(df, het):
    pooled = df[(df["stratum"] == "pooled") & (df["head"] == "win") & (df["n_runs_all"] >= MIN_RUNS)]
    g = pooled.groupby(["model", "kind"]).agg(combos=("combo", "size"), model_interaction=("model_interaction", "mean"), residual=("residual", "mean"), abs_residual=("residual", lambda s: s.abs().mean()),
                                               share_z_gt2=("z", lambda s: (s > 2).mean()), share_z_lt_m2=("z", lambda s: (s < -2).mean())).reset_index()
    h = het[het["q"].notna()].groupby(["model", "kind"]).agg(hetero_tests=("p", "size"), share_p_lt_05=("p", lambda s: (s < 0.05).mean()), mean_spread=("spread", "mean")).reset_index()
    return g, h


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True)
    ap.add_argument("--name", default="bench")
    ap.add_argument("--sections", default="lift,picks,relics,combos,upgrades,copies")
    ap.add_argument("--reference", default="", help="model the lift is measured against (default: the last model)")
    ap.add_argument("--n-null", type=int, default=25)
    ap.add_argument("--n-context", type=int, default=1500)
    ap.add_argument("--device", default="cpu", help="cpu (default) or mps: where the saved networks run")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    out = f"{M}/bench/{a.name}"
    os.makedirs(out, exist_ok=True)
    models = load_models(a.models.split(","), a.device)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.float_format", lambda v: f"{v:.4f}")
    info = pd.read_csv(f"{B}/test_run_info.csv.gz", keep_default_na=False)
    bosses = main_bosses(info)
    print("bosses", bosses, flush=True)
    vocab = models[0].vocab
    sections = a.sections.split(",")
    if "picks" in sections:
        print("card picks", flush=True)
        dec = load_decisions("card", bosses, vocab)
        ag, cal, pair = run_decisions(models, dec, "card", out)
        print(ag[ag["group_type"].isin(["all", "act"])].to_string(index=False)); print(pair.to_string(index=False))
        s = cal.groupby("model").agg(cards=("item", "size"), mean_z2=("z", lambda z: (z ** 2).mean()), share_abs_z_gt2=("z", lambda z: (z.abs() > 2).mean()), rms_rel_err=("rel_err", lambda r: np.sqrt((r ** 2).mean())))
        print(s.to_string())
    if "multipicks" in sections:
        print("multiple-copy picks", flush=True)
        dec = load_decisions("card", bosses, vocab)
        res, pairs = run_multipicks(models, dec, out)
        print(res.to_string(index=False)); print(pairs.to_string(index=False))
    if "relics" in sections:
        print("ancient relic picks", flush=True)
        dec = load_decisions("relic", bosses, vocab)
        ag, cal, pair = run_decisions(models, dec, "relic", out)
        print(ag[ag["group_type"].isin(["all", "act"])].to_string(index=False)); print(pair.to_string(index=False))
    R = Z = None
    if any(x in sections for x in ("lift", "combos", "upgrades", "copies")):
        R = load_rows(bosses)
    if "lift" in sections or "combos" in sections:
        Z = row_logits(models, R)
    if "upgrades" in sections:
        print("upgrade effects", flush=True)
        eff, summ = run_upgrades(models, R, out, vocab)
        print(summ.to_string(index=False))
    if "copies" in sections:
        print("copy curves", flush=True)
        cur, summ = run_copies(models, R, out, vocab)
        print(summ.T.to_string())
    if "lift" in sections:
        ref = a.reference or models[-1].name
        print(f"lift over {ref}", flush=True)
        lf = run_lift(models, R, Z, bosses, out, ref)
        cols = ["head", "subset", "model", "rows", "mean_y", "mean_p", "log_loss", "auc", "ece", "brier", "precision", "recall", "f1", "lift_log_loss", "lift_z", "lift_auc"]
        for wname in ("every_state", "run_equal"):
            g = lf[lf["weighting"] == wname]
            print(f"\n== weighting: {wname} ==")
            print(g[(g["subset"].str.startswith("rows in act") | (g["subset"] == "all rows")) & ~g["subset"].str.contains("known")][cols].to_string(index=False))
            print(g[g["subset"].str.startswith("boss of")][["head", "boss", "model", "rows", "mean_y", "mean_p", "log_loss", "auc", "lift_log_loss", "lift_z", "lift_auc"]].to_string(index=False))
    if "lift" in sections:
        hr = boss_headroom(models, R, Z, bosses, out)
        print("\nboss headroom (log loss gain from per-boss level shifts)")
        print(hr[(hr["model"] == models[0].name) & (hr["subset"].str.startswith("all"))].drop(columns=["model", "subset"]).to_string(index=False))
        print(hr[(hr["model"] == models[0].name) & (hr["weighting"] == "run_equal") & ~hr["subset"].str.startswith("all")][["boss_of_act", "head", "subset", "rows", "log_loss", "headroom", "shift_sd"]].to_string(index=False))
    if "combos" in sections:
        print("combos and boss", flush=True)
        train = pd.read_csv(f"{D}/snapshots/finetune.csv.gz", keep_default_na=False, usecols=["character", "floor", "relics", "cards"], dtype={"relics": str, "cards": str})
        for col in ["relics", "cards"]:
            train[col] = train[col].map(tup)
        combos = bc.build(train, CHARS, a.n_null, a.seed)
        del train
        print(f"{len(combos)} combinations: {pd.Series([cb['kind'] for cb in combos]).value_counts().to_dict()}", flush=True)
        df, het, lv = run_combos(models, R, Z, combos, bosses, out, a.n_context, a.seed)
        g, h = summarise_combos(df, het)
        g.to_csv(f"{out}/summary_combos.csv", index=False); h.to_csv(f"{out}/summary_heterogeneity.csv", index=False)
        print("\nwin head, pooled\n", g.to_string(index=False)); print("\nheterogeneity across bosses of an act\n", h.to_string(index=False))
        print("\nboss levels\n", lv[lv["model"] == models[0].name].to_string(index=False))


if __name__ == "__main__":
    main()
