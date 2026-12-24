"""Logistic regression vs multi-head ANN on snapshot rows, four nested feature sets, trained on finetune, scored on test.

  ../sts_cockpit_venv/bin/python scripts/compare_v1_v5.py [--seeds 3] [--epochs 12] [--max-train-rows N]

  V1 character, floor, ascension
  V2 + cards (copies of each card in the deck on arrival, and how many of them are upgraded)
  V3 + relics held on arrival
  V4 + gold
  V5 + hp (hp fraction and max hp)

Heads: beat_act1_boss, beat_act2_boss, win (rows already past a milestone are left out of that head's loss / fit).
Logistic: one regression per head (floor and ascension one-hot, since neither is linear; the rest linear). ANN: one network, three outputs, floor and ascension as numbers.
Validation (ANN epoch choice) is the newest 10% of finetune runs by start_time; the logistic regression is fit on all finetune rows.
Reports log loss, AUC, ECE (10 equal-width bins), Brier, precision / recall / F1 at 0.5 per head, plus a constant base-rate reference.
"""
import argparse, json, os, time
import numpy as np
import pandas as pd
import scipy.sparse as sp
import torch
from torch import nn
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

D = "data"
HEADS = ["beat_act1_boss", "beat_act2_boss", "win"]
CHARS = ["CHARACTER." + c for c in ["IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL"]]   # FOOL appended 2026-12-04 (v0.113.0): models from before it have one input column fewer and cannot be loaded by this code
VERSIONS = {"V1": [], "V2": ["cards"], "V3": ["cards", "relics"], "V4": ["cards", "relics", "gold"], "V5": ["cards", "relics", "gold", "hp"], "V6": ["cards", "relics", "gold", "hp", "boss"],
            # V7 (2026-11-27) = V6 + the second act-3 boss (A10 runs have two act-3 bosses and the player sees both; 3 one-hots, visible from act 3 like boss3) + a canonical floor (Golden Compass shifts floors, see canonical_floor)
            "V7": ["cards", "relics", "gold", "hp", "boss", "boss3b", "canon"],
            # V8 (2026-11-27) = V7 + card enchantments: per card the number of copies held enchanted (n_cards columns) and per enchantment kind the number of enchanted cards (ENCH_KINDS), from the sidecar
            # data/snapshots/enchant.csv.gz (scripts/extract_enchant.py); an enchantment counts from the floor after it was applied (enchant_util.held)
            "V8": ["cards", "relics", "gold", "hp", "boss", "boss3b", "canon", "ench"],
            # V9 (2026-11-28) = V8 + which kind sits on which card: per card the kind id of its enchanted copies (0 none, 1..20 ENCH_KINDS, 21 other) and its amount / 10 (enchant2.csv.gz, ench_block2)
            "V9": ["cards", "relics", "gold", "hp", "boss", "boss3b", "canon", "ench", "ench2"],
            # V10 (2026-12-03) = V9 + held potions: a count per potion id (POT_VOCAB, then one column for every other potion) and a 'potions unknown' flag, last columns (potion_util.py, potions.csv.gz, pot_block)
            "V10": ["cards", "relics", "gold", "hp", "boss", "boss3b", "canon", "ench", "ench2", "pot"],
            # V12 (2026-12-06) = V9 + a Doormaker column in the act 3 boss one-hots (builds before v0.105.0 have it instead of Aeonglass; BOSSES12) + the build block LAST: one-hot build era (build_eras.json),
            # then one-hot of the builds in vocab["builds"] (builds with enough runs; any other build is all zero there and keeps its era only). set_net.SetNet(n_era, n_build) splits that block off first.
            "V12": ["cards", "relics", "gold", "hp", "boss", "boss3b", "canon", "ench", "ench2", "era"],
            # V13 (2026-12-23, user: "Include dread mode data in (set as its own flag like ascension so the UI can pick it up)") = V12 + one Dread column (1 = game_mode dread, 0 = standard; a frame without
            # the column is standard). It sits after the boss blocks, so it reaches the context token and the linear path like ascension; the enchantment and build blocks stay last.
            "V13": ["cards", "relics", "gold", "hp", "boss", "boss3b", "canon", "dread", "ench", "ench2", "era"]}
ENCH_KINDS = ["NIMBLE", "CLONE", "GLAM", "SWIFT", "SHARP", "TEZCATARAS_EMBER", "ADROIT", "GOOPY", "SPIRAL", "INSTINCT", "PERFECT_FIT", "STEADY", "CORRUPTED", "SOWN", "SOULS_POWER", "IMBUED",
              "VIGOROUS", "SLITHER", "ROYALLY_APPROVED", "MOMENTUM"]   # every kind with 3,000+ cards in v0.111.0; rarer ones and mod content are left out
# V6 adds the act bosses as one-hot columns (rebuilt from the seed, act_bosses.py), in the order of BOSSES. An act's boss is visible from the first floor of that act (the map shows it
# then; act 1 from the start), as in sts1; a boss that is not visible yet, or not known for the run (builds before v0.109.0, modded), is all zeros.
BOSSES = [["CEREMONIAL_BEAST_BOSS", "LAGAVULIN_MATRIARCH_BOSS", "SOUL_FYSH_BOSS", "THE_KIN_BOSS", "VANTOM_BOSS", "WATERFALL_GIANT_BOSS"],
          ["KAISER_CRAB_BOSS", "KNOWLEDGE_DEMON_BOSS", "THE_INSATIABLE_BOSS"],
          ["AEONGLASS_BOSS", "QUEEN_BOSS", "TEST_SUBJECT_BOSS"]]
BOSSES12 = [BOSSES[0], BOSSES[1], ["AEONGLASS_BOSS", "DOORMAKER_BOSS", "QUEEN_BOSS", "TEST_SUBJECT_BOSS"]]   # V12: Doormaker was the act 3 boss in place of Aeonglass up to v0.104.0
N_BOSS_COLS = sum(len(b) for b in BOSSES)
N_BOSS3B_COLS = len(BOSSES[2])   # V7: the second act-3 boss is one of the same three bosses
COMPASS = "RELIC.GOLDEN_COMPASS"
MIN_VOCAB_ROWS = 50
CARD_COL0 = len(CHARS) + 2   # first card count column of design()
MAX_FLOOR = 56
MAX_ASC = 10


def load():
    sp_ = pd.read_csv(f"{D}/splits/split.csv.gz", usecols=["run_hash", "start_time", "build_id"])
    out = {}
    for s in ["finetune", "test"]:
        df = pd.read_csv(f"{D}/snapshots/{s}.csv.gz", keep_default_na=False, dtype={"relics": str, "cards": str, "ups": str}).merge(sp_, on="run_hash", how="left")
        for c in ["relics", "cards", "ups"]:
            df[c] = df[c].map(lambda x: tuple(x.split("|")) if x else ())
        out[s] = df[df["character"].isin(CHARS)].reset_index(drop=True)
    ft = out["finetune"]
    runs = ft.drop_duplicates("run_hash")
    cuts = runs.groupby("build_id")["start_time"].quantile(0.9)   # validation = the newest 10% of every build's finetune runs (blocked by build, then date, like the test split; 2026-12-04)
    late = ft["start_time"] > ft["build_id"].map(cuts)
    out["train"], out["val"] = ft[~late].reset_index(drop=True), ft[late].reset_index(drop=True)
    return out


def vocab_of(df, col):
    """ids of a list column that appear in at least MIN_VOCAB_ROWS rows (in the rows df)"""
    c = pd.Series([r for t in df[col] for r in set(t)]).value_counts()
    return sorted(c[c >= MIN_VOCAB_ROWS].index)


def count_matrix(df, col, vocab):
    """rows x vocab matrix of how many times each id is in the row's list (relics: 0 / 1, cards: copies)"""
    idx = {r: i for i, r in enumerate(vocab)}
    indptr, indices = [0], []
    for t in df[col]:
        indices += [idx[r] for r in t if r in idx]
        indptr.append(len(indices))
    m = sp.csr_matrix((np.ones(len(indices), np.float32), indices, indptr), shape=(len(df), len(vocab)))
    m.sum_duplicates()
    return m


def canonical_floor(floor, act, compass):
    """Golden Compass (taken at the act-2 Ancient) gives act 2 eighteen map points instead of sixteen, so act 2 ends on floor 35 instead of 33 and every later floor moves by 2. The canonical floor puts
    those runs back on the usual scale: act 2 rows are stretched back (18 + round((floor - 18) * 15 / 17), so floor 35 -> 33), act 3 rows lose 2. floor, act, compass: arrays; returns an int array."""
    floor, act, compass = np.asarray(floor).astype(np.int64), np.asarray(act), np.asarray(compass, dtype=bool)
    a2 = np.where(compass & (act == 2), 18 + np.rint((floor - 18) * 15.0 / 17.0).astype(np.int64), floor)
    return np.where(compass & (act >= 3), floor - 2, a2)


def has_compass(df):
    return np.fromiter((COMPASS in t for t in df["relics"]), bool, count=len(df))


def design(df, version, vocab, kind):  # vocab = {'relics': [...], 'cards': [...]}
    """kind 'logit': one-hot floor and ascension; kind 'ann': numeric floor and ascension. Returns a sparse matrix."""
    parts = [sp.csr_matrix(np.stack([(df["character"] == c).values for c in CHARS], 1).astype(np.float32))]
    floor_raw = canonical_floor(df["floor"].values, df["act"].values, has_compass(df)) if "canon" in VERSIONS[version] else df["floor"].values
    fl, asc = np.clip(floor_raw, 1, MAX_FLOOR), df["ascension"].clip(0, MAX_ASC).values
    if kind == "logit":
        parts.append(sp.csr_matrix((np.ones(len(df), np.float32), (np.arange(len(df)), fl - 1)), shape=(len(df), MAX_FLOOR)))
        parts.append(sp.csr_matrix((np.ones(len(df), np.float32), (np.arange(len(df)), asc)), shape=(len(df), MAX_ASC + 1)))
    else:
        parts.append(sp.csr_matrix(np.stack([fl / 50.0, asc / 10.0], 1).astype(np.float32)))
    f = VERSIONS[version]
    if "cards" in f:
        parts.append(count_matrix(df, "cards", vocab["cards"]))
        parts.append(count_matrix(df, "ups", vocab["cards"]))
    if "relics" in f:
        parts.append(count_matrix(df, "relics", vocab["relics"]))
    if "gold" in f:
        parts.append(sp.csr_matrix((df["gold"].clip(0, 3000).values / 500.0).astype(np.float32)[:, None]))
    if "hp" in f:
        hp_pct = (df["hp"].clip(lower=0) / df["max_hp"].clip(lower=1)).clip(0, 1).values
        parts.append(sp.csr_matrix(np.stack([hp_pct, df["max_hp"].clip(0, 200).values / 100.0], 1).astype(np.float32)))
    bosses = BOSSES12 if version in ("V12", "V13") else BOSSES
    if "boss" in f:
        parts.append(boss_block(df, bosses))
    if "boss3b" in f:
        parts.append(sp.csr_matrix(np.stack([((df["boss3b"].values == n) & (df["act"].values >= 3)) for n in bosses[2]], 1).astype(np.float32)))
    if "dread" in f:
        dr = df["dread"].astype(float).values if "dread" in df else np.zeros(len(df))
        parts.append(sp.csr_matrix((dr > 0).astype(np.float32)[:, None]))
    if "ench" in f:
        parts.append(ench_block(df, vocab))
    if "ench2" in f:
        parts.append(ench_block2(df, vocab))
    if "pot" in f:
        parts.append(pot_block(df))
    if "era" in f:
        parts.append(era_block(df, vocab))   # must stay the last block
    return sp.hstack(parts).tocsr()


def era_block(df, vocab):
    """rows x (N_ERAS + len(vocab['builds'])): one-hot build era, then one-hot build (all zero for a build outside the vocabulary: new or rare builds use their era only). df needs build_id."""
    import build_eras
    b = df["build_id"].values
    tab = build_eras.table(vocab)   # the era table of the model's vocabulary (12.0.0 models: the legacy nine; newer vocabularies carry `era_from`)
    era = np.fromiter((build_eras.era_index(x, tab) for x in b), np.int64, count=len(b))
    n = len(b)
    e = sp.csr_matrix((np.ones(n, np.float32), (np.arange(n), era)), shape=(n, len(tab)))
    idx = {x: i for i, x in enumerate(vocab["builds"])}
    rows = [i for i, x in enumerate(b) if x in idx]
    bl = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, [idx[b[i]] for i in rows])), shape=(n, len(idx)))
    return sp.hstack([e, bl]).tocsr()


_ENCH = {}


def ench_table():
    """run_hash -> [(card, kind, from_floor)] from the sidecar (cached)"""
    if not _ENCH:
        e = pd.read_csv(f"{D}/snapshots/enchant.csv.gz", dtype=str)
        for h, s in zip(e["run_hash"], e["ench"]):
            _ENCH[h] = [(x[0], x[1], int(x[2])) for x in (t.split("~") for t in s.split("|"))]
        _ENCH[""] = []
    return _ENCH


_POT, _POTV = {}, []


def pot_vocab():
    """potion ids that get their own column (data/snapshots/potion_vocab.json, written by extract_potions.py)"""
    if not _POTV:
        _POTV.extend(json.load(open(f"{D}/snapshots/potion_vocab.json")))
    return _POTV


def n_pot_cols():
    """held count per vocab potion, one column for all other potions, then the 'potions unknown' flag"""
    return len(pot_vocab()) + 2


def pot_table():
    """run_hash -> (events [(floor, +1 | -1, id)], amb floor or None) from potions.csv.gz (cached; runs without potion events are absent)"""
    if not _POT:
        e = pd.read_csv(f"{D}/snapshots/potions.csv.gz", dtype=str, keep_default_na=False)
        for h, ev, amb in zip(e["run_hash"], e["ev"], e["amb"]):
            _POT[h] = (ev, int(amb) if amb else None)
    return _POT


def pot_block(df):
    """rows x n_pot_cols(): held potions on arrival (events of floors < floor), counts per potion id; from the first inconsistent floor on (floor > amb) the held set is not known: all counts 0 and the flag 1"""
    tab, vi = pot_table(), {k: i for i, k in enumerate(pot_vocab())}
    n = len(vi); rows, cols, vals = [], [], []
    cache = {}
    for i, (h, f) in enumerate(zip(df["run_hash"].values, df["floor"].values)):
        rec = tab.get(h)
        if rec is None:
            continue
        ev, amb = rec
        if amb is not None and f > amb:
            rows.append(i); cols.append(n + 1); vals.append(1.0); continue
        if h not in cache:
            cache = {h: [(int(a), 1 if b[0] == "+" else -1, b[1:]) for a, b in (x.split("~") for x in ev.split("|"))]}
        cnt = {}
        for fl, sg, pid in cache[h]:
            if fl < f:
                k = vi.get(pid, n); cnt[k] = cnt.get(k, 0) + sg
        for k, v in cnt.items():
            if v > 0:
                rows.append(i); cols.append(k); vals.append(float(v))
    return sp.csr_matrix((np.array(vals, np.float32), (rows, cols)), shape=(len(df), n + 2))


_ENCH2 = {}


def ench_table2():
    """run_hash -> [(card, kind, from_floor, amount)] from enchant2.csv.gz (cached)"""
    if not _ENCH2:
        e = pd.read_csv(f"{D}/snapshots/enchant2.csv.gz", dtype=str)
        for h, s in zip(e["run_hash"], e["ench"]):
            _ENCH2[h] = [(x[0], x[1], int(x[2]), float(x[3])) for x in (t.split("~") for t in s.split("|"))]
        _ENCH2[""] = []
    return _ENCH2


def ench_block2(df, vocab):
    """rows x 2 n_cards: per card (vocab order) the kind id of its enchanted copies held on arrival (the most frequent kind if copies differ; 1 + index in ENCH_KINDS, 21 = any other kind, 0 = none),
    then the amount of that kind's entry / 10 (clipped to 1)"""
    tab, ci, ki = ench_table2(), {r: i for i, r in enumerate(vocab["cards"])}, {k: i + 1 for i, k in enumerate(ENCH_KINDS)}
    n = len(vocab["cards"]); rows, cols, vals = [], [], []
    for i, (h, f) in enumerate(zip(df["run_hash"].values, df["floor"].values)):
        best = {}
        for card, kind, ff, am in tab.get(h, ()):
            if (ff < f or (f == 1 and ff == 1)) and card in ci:
                cnt = best.setdefault(card, {}); k = ki.get(kind, 21); cnt.setdefault(k, [0, am]); cnt[k][0] += 1
        for card, cnt in best.items():
            k = max(cnt, key=lambda x: cnt[x][0])
            rows += [i, i]; cols += [ci[card], n + ci[card]]; vals += [float(k), min(cnt[k][1] / 10.0, 1.0)]
    return sp.csr_matrix((np.array(vals, np.float32), (rows, cols)), shape=(len(df), 2 * n))


def ench_block(df, vocab):
    """rows x (n_cards + len(ENCH_KINDS)): enchanted copies per card (vocab order), then enchanted cards per kind, for what the row holds on arrival (from_floor < floor)"""
    tab, ci, ki = ench_table(), {r: i for i, r in enumerate(vocab["cards"])}, {k: i for i, k in enumerate(ENCH_KINDS)}
    n = len(vocab["cards"]); rows, cols = [], []
    for i, (h, f) in enumerate(zip(df["run_hash"].values, df["floor"].values)):
        for card, kind, ff in tab.get(h, ()):
            if ff < f or (f == 1 and ff == 1):
                if card in ci: rows.append(i); cols.append(ci[card])
                if kind in ki: rows.append(i); cols.append(n + ki[kind])
    m = sp.csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(len(df), n + len(ENCH_KINDS)))
    m.sum_duplicates()
    return m


def boss_block(df, bosses=BOSSES):
    """rows x N_BOSS_COLS one-hot of the act bosses that are visible on arrival (df needs act, boss1, boss2, boss3)"""
    act = df["act"].values
    cols = []
    for k, names in enumerate(bosses, 1):
        b = df[f"boss{k}"].values
        vis = act >= k
        cols += [((b == n) & vis) for n in names]
    return sp.csr_matrix(np.stack(cols, 1).astype(np.float32))


def metrics(y, p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    ll = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))
    brier = np.mean((p - y) ** 2)
    bins = np.minimum((p * 10).astype(int), 9)
    ece = sum(abs(p[bins == b].mean() - y[bins == b].mean()) * (bins == b).mean() for b in range(10) if (bins == b).any())
    pred = p >= 0.5
    tp = (pred & (y == 1)).sum()
    prec = tp / pred.sum() if pred.sum() else 0.0
    rec = tp / (y == 1).sum() if (y == 1).sum() else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    auc = roc_auc_score(y, p) if 0 < y.mean() < 1 else float("nan")
    return dict(n=len(y), base=y.mean(), log_loss=ll, auc=auc, ece=ece, brier=brier, precision=prec, recall=rec, f1=f1)


def fit_logistic(Xtr, Ytr, Xte):
    P = np.zeros((Xte.shape[0], len(HEADS)))
    for h in range(len(HEADS)):
        m = Ytr[:, h] >= 0
        clf = LogisticRegression(C=1.0, max_iter=1000).fit(Xtr[m], Ytr[m, h])
        P[:, h] = clf.predict_proba(Xte)[:, 1]
    return P


class Net(nn.Module):
    def __init__(self, n_in, width=256, depth=4, dropout=0.1):
        super().__init__()
        layers, d = [], n_in
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.ReLU(), nn.Dropout(dropout)]
            d = width
        self.body, self.out = nn.Sequential(*layers), nn.Linear(d, len(HEADS))
        self.caps = None   # hard caps on card copies, set by set_caps (not part of the state dict)

    def set_caps(self, cap_cards, cap_ups, n_cards):
        """Most copies of each card (total, and upgraded) the network sees: a copy above the cap changes nothing anywhere the model is used. Column layout of design(): character 5,
        floor and ascension 2, then n_cards card counts, n_cards upgraded counts."""
        self.caps = (CARD_COL0, CARD_COL0 + n_cards, n_cards, torch.tensor(cap_cards, dtype=torch.float32), torch.tensor(cap_ups, dtype=torch.float32))

    def forward(self, x):
        if self.caps is not None:
            c0, u0, n, cc, cu = self.caps
            cards = torch.minimum(x[:, c0:c0 + n], cc)
            ups = torch.minimum(torch.minimum(x[:, u0:u0 + n], cu), cards)
            x = torch.cat([x[:, :c0], cards, ups, x[:, u0 + n:]], 1)
        return self.out(self.body(x))


def masked_bce(logits, y, w=None):
    m = (y >= 0).float()
    if w is not None:
        m = m * w[:, None]
    l = nn.functional.binary_cross_entropy_with_logits(logits, y.clamp(min=0), reduction="none")
    return (l * m).sum() / m.sum().clamp(min=1e-9)


def predict(net, X, bs=65536):
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, X.shape[0], bs):
            out.append(torch.sigmoid(net(torch.from_numpy(X[i:i + bs].toarray()))).numpy())
    return np.concatenate(out)


def fit_ann(Xtr, Ytr, Xva, Yva, Xte, seed, epochs, bs=1024, lr=2e-3, width=256, depth=4, dropout=0.1, wd=1e-4, patience=0, weights=None, init=None, return_state=False,
            caps=None, penalty=None):
    """caps = (cap_cards, cap_ups, n_cards) hard copy caps (see Net.set_caps); penalty(net, x_batch) -> extra loss term (controls.py)"""
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = Net(Xtr.shape[1], width, depth, dropout)
    if caps is not None:
        net.set_caps(*caps)
    if init is not None:  # warm start (finetuning)
        net.load_state_dict(init)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=wd)
    steps = epochs * int(np.ceil(Xtr.shape[0] / bs))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=steps, pct_start=0.1)
    Yt = torch.from_numpy(Ytr.astype(np.float32))
    Wt = None if weights is None else torch.from_numpy(weights.astype(np.float32))
    best, best_state, best_ep = 9, None, -1
    for ep in range(epochs):
        net.train()
        order = rng.permutation(Xtr.shape[0])
        for i in range(0, len(order), bs):
            ix = order[i:i + bs]
            x = torch.from_numpy(Xtr[ix].toarray())
            loss = masked_bce(net(x), Yt[ix], None if Wt is None else Wt[ix])
            if penalty is not None:
                loss = loss + penalty(net, x)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
        pv = predict(net, Xva)
        vl = np.mean([metrics(Yva[Yva[:, h] >= 0, h], pv[Yva[:, h] >= 0, h])["log_loss"] for h in range(len(HEADS))])
        if vl < best:
            best, best_ep, best_state = vl, ep, {k: v.clone() for k, v in net.state_dict().items()}
        elif patience and ep - best_ep >= patience:
            break
    net.load_state_dict(best_state)
    if return_state:
        return predict(net, Xte), best_ep, best, best_state
    return predict(net, Xte), best_ep, best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--max-train-rows", type=int, default=0)
    ap.add_argument("--versions", default="V1,V2,V3,V4,V5")
    a = ap.parse_args()
    torch.set_num_threads(os.cpu_count() or 4)
    d = load()
    if a.max_train_rows:
        d["train"] = d["train"].sample(a.max_train_rows, random_state=0).reset_index(drop=True)
    vocab = {"relics": vocab_of(d["train"], "relics"), "cards": vocab_of(d["train"], "cards")}
    print({k: len(v) for k, v in d.items()}, "vocab", {k: len(v) for k, v in vocab.items()}, flush=True)
    Y = {k: d[k][HEADS].values for k in ["train", "val", "test"]}
    rows = []

    def add(model, version, P, extra=None):
        for h, name in enumerate(HEADS):
            m = Y["test"][:, h] >= 0
            rows.append(dict(model=model, version=version, head=name, **metrics(Y["test"][m, h], P[m, h]), **(extra or {})))

    base = np.array([Y["train"][Y["train"][:, h] >= 0, h].mean() for h in range(len(HEADS))])
    add("base_rate", "-", np.tile(base, (len(d["test"]), 1)))
    for v in a.versions.split(","):
        t = time.time()
        Xl = {k: design(d[k], v, vocab, "logit") for k in ["train", "val", "test"]}
        Xl["train"] = sp.vstack([Xl["train"], Xl["val"]]).tocsr()
        Yl = np.vstack([Y["train"], Y["val"]])
        add("logistic", v, fit_logistic(Xl["train"], Yl, Xl["test"]), dict(n_features=Xl["train"].shape[1]))
        print(f"{v} logistic done {time.time() - t:.0f}s", flush=True)
        Xa = {k: design(d[k], v, vocab, "ann") for k in ["train", "val", "test"]}
        for s in range(a.seeds):
            P, ep, vl = fit_ann(Xa["train"], Y["train"], Xa["val"], Y["val"], Xa["test"], s, a.epochs)
            add("ann", v, P, dict(seed=s, best_epoch=ep, val_log_loss=vl, n_features=Xa["train"].shape[1]))
            print(f"{v} ann seed {s}: best epoch {ep}, val {vl:.4f}, {time.time() - t:.0f}s", flush=True)
        pd.DataFrame(rows).to_csv(f"{D}/compare_v1_v5_runs.csv", index=False)
    df = pd.DataFrame(rows)
    df.to_csv(f"{D}/compare_v1_v5_runs.csv", index=False)
    cols = ["log_loss", "auc", "ece", "brier", "precision", "recall", "f1"]
    g = df.groupby(["head", "model", "version"], sort=False)[cols].mean().reset_index()
    g.to_csv(f"{D}/compare_v1_v5.csv", index=False)
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        for h in HEADS[::-1]:
            print(f"\n== {h} (test n={int(df[(df['head'] == h)]['n'].iloc[0])}, base rate {df[df['head'] == h]['base'].iloc[0]:.3f}) ==")
            print(g[g["head"] == h].drop(columns="head").to_string(index=False))


if __name__ == "__main__":
    main()
