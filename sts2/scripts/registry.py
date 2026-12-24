"""Model registry: model_objects/registry.csv (one row per registered model; the source of truth for the UI's model version).

Version x.y.z.q (user, 2026-12-07):  x major (breaks something: new characters/cards, new architecture)  y minor (patch, hyper-parameters, activations)  z new data (same recipe, retrained)
q = seed number (literal, so seed 0 is q = 0).  An ENSEMBLE has no q: 12.0.0 is the ensemble of 12.0.0.0, 12.0.0.1, 12.0.0.2 (what the UI shows); a single non-ensembled model is the 4-part form.

  python scripts/registry.py show
  python scripts/registry.py fit 12.0.0 [--n-runs 40000] [--device mps]   # train + val fit of every member present on disk, and of the ensemble when all members exist

Fit metrics: milestone log loss and Brier per head on FINISHED runs, the 8 stored floors per run weighted as in training (L_run / stored rows, so every state counts once), dropout off, a fixed random
sample of n runs per split (same runs for every member; ensemble = mean of member probabilities). Not the same rows as the older val numbers backfilled from training logs (those are the val sets of their own time)."""
import argparse, os, sys
import numpy as np, pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
REG = os.path.join(HERE, "..", "model_objects", "registry.csv")
COLS = ["version", "kind", "name", "status", "trained", "data_through", "members", "train_ll_act1", "train_ll_act2", "train_ll_win", "train_ll_mean", "train_brier_mean",
        "val_ll_act1", "val_ll_act2", "val_ll_win", "val_ll_mean", "val_brier_mean", "fit_note", "notes"]
HEADS = ["beat_act1_boss", "beat_act2_boss", "win"]; SHORT = ["act1", "act2", "win"]


def load():
    return pd.read_csv(REG, dtype=str, keep_default_na=False) if os.path.exists(REG) else pd.DataFrame(columns=COLS)


def save(df):
    df[COLS].to_csv(REG, index=False)


def fit(version, n_runs, device):
    import torch
    import compare_v1_v5 as c, pretrain_finetune as pf, train_set as ts, eval_v12 as ev
    os.chdir(os.path.join(HERE, ".."))
    df = load(); rows = df[(df["version"] == version) | (df["version"].str.startswith(version + "."))]
    members = rows[rows["kind"] == "member"]
    if members.empty:
        sys.exit(f"no member rows for {version} in the registry")
    sp = pd.read_csv("data/splits/split.csv.gz"); L = sp.set_index("run_hash")["floors"]; sp = sp[sp["abandoned"] == 0]
    rng = np.random.default_rng(0)
    keep = {g: set(rng.choice(sp[sp["split"] == g]["run_hash"].values, n_runs, replace=False)) for g in ("train", "val")}
    dev = torch.device(device); nets = {}
    for _, r in members.iterrows():
        p = f"runs/{r['name']}"
        if os.path.exists(f"model_objects/{p}.pt"):
            nets[r["version"]] = ev.load_member(p, dev)
    if not nets:
        sys.exit("no member model files on disk yet")
    out = {}
    for g in ("train", "val"):
        P = {v: [] for v in nets}; M = []
        for ch in pf.chunks(f"data/snapshots/{g}.csv.gz", 200_000):
            x = ch[ch["run_hash"].isin(keep[g])]
            if not len(x):
                continue
            for v, (net, vocab) in nets.items():
                P[v].append(ts.predict(net, dev, c.design(x, net.features, vocab, "ann"), surv=True))
            M.append(x[["run_hash", "floor"] + c.HEADS])
        m = pd.concat(M, ignore_index=True); w = (m["run_hash"].map(L) / m.groupby("run_hash")["floor"].transform("size")).values
        P = {v: np.clip(np.concatenate(p), 1e-6, 1 - 1e-6) for v, p in P.items()}
        if len(P) == len(members) and len(P) > 1:
            P[version] = np.clip(np.mean(list(P.values()), axis=0), 1e-6, 1 - 1e-6)
        for v, p in P.items():
            ll, br = [], []
            for h, head in enumerate(c.HEADS):
                k = m[head].values >= 0; y = m[head].values[k]; q = p[k, h]; ww = w[k]
                ll.append(float((ww * -(y * np.log(q) + (1 - y) * np.log(1 - q))).sum() / ww.sum())); br.append(float((ww * (y - q) ** 2).sum() / ww.sum()))
            out.setdefault(v, {})[g] = (ll, br)
        print(g, "scored", {v: round(float(np.mean(t[g][0])), 4) for v, t in out.items()}, flush=True)
    for v, t in out.items():
        i = df.index[df["version"] == v][0]
        for g in ("train", "val"):
            ll, br = t[g]
            for s, x in zip(SHORT, ll): df.loc[i, f"{g}_ll_{s}"] = f"{x:.4f}"
            df.loc[i, f"{g}_ll_mean"] = f"{np.mean(ll):.4f}"; df.loc[i, f"{g}_brier_mean"] = f"{np.mean(br):.4f}"
        df.loc[i, "fit_note"] = f"weighted, finished runs, 8 stored floors, {n_runs}-run sample per split"
    save(df); print(df[df["version"].str.startswith(version)][["version", "train_ll_mean", "val_ll_mean", "train_brier_mean", "val_brier_mean"]].to_string(index=False))


def backfill_v11(n_runs, device):
    """Train / val fit of the V11 members and ensemble on the V11 data (data/archive_pre_v12: finetune_all pool; val = newest 10% of every build's finetune runs, the V11 rule; train = the rest of the finetune
    pool, i.e. the finetune stage's rows, NOT the pretrain pool). Finished runs, every floor, weights L_run / stored rows, same metrics as fit(). V9c cannot be backfilled: its data snapshot was overwritten."""
    os.chdir(os.path.join(HERE, "..")); import torch
    import compare_v1_v5 as c, interaction_bench as ib
    A = "data/archive_pre_v12"
    sp = pd.read_csv(f"{A}/split.csv.gz", usecols=["run_hash", "start_time", "build_id", "floors", "abandoned"]).set_index("run_hash")
    df = pd.read_csv(f"{A}/snapshots/finetune_all.csv.gz", keep_default_na=False, dtype={"relics": str, "cards": str, "ups": str})
    df = df.join(sp[["start_time", "build_id", "floors", "abandoned"]], on="run_hash")
    for k in ["relics", "cards", "ups"]:
        df[k] = df[k].map(lambda x: tuple(x.split("|")) if x else ())
    df = df[df["character"].isin(c.CHARS)].reset_index(drop=True)
    runs = df.drop_duplicates("run_hash"); cuts = runs.groupby("build_id")["start_time"].quantile(0.9)
    late = df["start_time"] > df["build_id"].map(cuts)
    groups = {"train": df[~late], "val": df[late]}
    reg = load(); names = [f"set_V11_d128L4attn_surv_pre10_s{s}_1204" for s in (0, 1, 2)]
    ms = ib.load_models([f"runs/{n}" for n in names], device); rng = np.random.default_rng(0); out = {}
    for g, d in groups.items():
        d = d[d["abandoned"] == 0]; hs = d["run_hash"].unique(); keep = set(rng.choice(hs, min(n_runs, len(hs)), replace=False)); d = d[d["run_hash"].isin(keep)].reset_index(drop=True)
        w = (d["floors"] / d.groupby("run_hash")["floor"].transform("size")).values.astype(float)
        P = [np.clip(1 / (1 + np.exp(-m.logits(d))), 1e-6, 1 - 1e-6) for m in ms]; P.append(np.clip(np.mean(P, axis=0), 1e-6, 1 - 1e-6))
        for v, p in zip(["11.0.0.0", "11.0.0.1", "11.0.0.2", "11.0.0"], P):
            ll, br = [], []
            for h, head in enumerate(c.HEADS):
                k = d[head].values >= 0; y = d[head].values[k].astype(float); q = p[k, h]; ww = w[k]
                ll.append(float((ww * -(y * np.log(q) + (1 - y) * np.log(1 - q))).sum() / ww.sum())); br.append(float((ww * (y - q) ** 2).sum() / ww.sum()))
            out.setdefault(v, {})[g] = (ll, br, int(d["run_hash"].nunique()))
        print(g, "runs", d["run_hash"].nunique(), {v: round(float(np.mean(t[g][0])), 4) for v, t in out.items()}, flush=True)
    for v, t in out.items():
        i = reg.index[reg["version"] == v][0]
        for g in ("train", "val"):
            ll, br, n = t[g]
            for s_, x in zip(SHORT, ll): reg.loc[i, f"{g}_ll_{s_}"] = f"{x:.4f}"
            reg.loc[i, f"{g}_ll_mean"] = f"{np.mean(ll):.4f}"; reg.loc[i, f"{g}_brier_mean"] = f"{np.mean(br):.4f}"
        reg.loc[i, "fit_note"] = f"V11 data (archive_pre_v12 finetune pool), finished runs, every floor, weighted; train = finetune-stage train rows (not the pretrain pool), val = newest 10% per build; {t['train'][2]}/{t['val'][2]} runs. Not comparable with 12.x"
    save(reg); print(reg[reg["version"].str.startswith("11")][["version", "train_ll_mean", "val_ll_mean", "train_brier_mean", "val_brier_mean"]].to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["show", "fit", "backfill-v11"]); ap.add_argument("version", nargs="?"); ap.add_argument("--n-runs", type=int, default=40000); ap.add_argument("--device", default="mps")
    a = ap.parse_args()
    if a.cmd == "show":
        pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 60)
        print(load()[["version", "kind", "status", "trained", "train_ll_mean", "val_ll_mean", "name"]].to_string(index=False))
    elif a.cmd == "backfill-v11":
        backfill_v11(a.n_runs, a.device)
    else:
        fit(a.version, a.n_runs, a.device)
