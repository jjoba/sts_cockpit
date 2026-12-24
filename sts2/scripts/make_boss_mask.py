"""Writes scripts/boss_mask.json from the accuracy of the boss rebuild per build x ascension x act against the logged bosses (data/bench/run_seeds.csv.gz from scan_seeds.py, non-modded solo runs).

  ../sts_cockpit_venv/bin/python -I scripts/make_boss_mask.py [--per-cell 600] [--threshold 0.9] [--min-cell-n 30] [--floor-asc 0] [--from-cells]
Also writes data/bench/boss_mask_cells.csv (build, ascension, act, n, accuracy); --from-cells skips the rebuild and reads that file.
Rule (user decision 2026-12-06: mask by confidence, same cells in training and in the UI): a cell (build, ascension, act) with at least --min-cell-n runs is BAD when its accuracy is clearly below --threshold
(accuracy + one standard error < threshold, so tiny noisy cells do not mask a whole build); min_asc of a build and act = 1 + the highest bad ascension (below 10), at least --floor-asc, and 11 (never trusted)
when A10 itself is bad. The beta builds from v0.113.0 are 96-100% right even at A0; the main-branch builds (v0.111.1 and older) are not (the game shows unseen bosses first, which needs history)."""
import argparse, collections, json, math, os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import boss_mask

CELLS_CSV = "data/bench/boss_mask_cells.csv"


def compute_cells(per_cell):
    import act_bosses as ab
    d = pd.read_csv("data/bench/run_seeds.csv.gz")
    mod = set(pd.read_csv("data/modded_runs.csv.gz").run_hash)
    d = d[d.acts.isin(["ACT.OVERGROWTH|ACT.HIVE|ACT.GLORY", "ACT.UNDERDOCKS|ACT.HIVE|ACT.GLORY"]) & ~d.run_hash.isin(mod) & ~d.seed.str.lower().str.startswith("old")]
    d = d.sample(frac=1, random_state=0).groupby(["build_id", "ascension"]).head(per_cell)
    cells = collections.defaultdict(lambda: [0, 0])
    for r in d.itertuples():
        run = {"seed": r.seed, "ascension": r.ascension, "build_id": r.build_id, "acts": r.acts.split("|"), "game_mode": "standard", "modifiers": [], "players": [1]}
        if not ab.rebuildable(run):
            continue
        lab = ab.rebuilt_boss_labels(run)
        for act, logged in enumerate([r.boss1, r.boss2, r.boss3], 1):
            if not isinstance(logged, str) or not lab[act - 1]:
                continue
            ok = logged in ([lab[2], lab[3]] if act == 3 and r.ascension >= 10 else [lab[act - 1]])
            c = cells[(r.build_id, r.ascension, act)]; c[0] += 1; c[1] += ok
    df = pd.DataFrame([(b, asc, act, n, ok / n) for (b, asc, act), (n, ok) in sorted(cells.items(), key=lambda kv: (boss_mask._vkey(kv[0][0]), kv[0][1], kv[0][2]))],
                      columns=["build", "ascension", "act", "n", "accuracy"])
    df.to_csv(CELLS_CSV, index=False)
    return df


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--per-cell", type=int, default=600); ap.add_argument("--threshold", type=float, default=0.9)
    ap.add_argument("--min-cell-n", type=int, default=30); ap.add_argument("--floor-asc", type=int, default=0); ap.add_argument("--from-cells", action="store_true")
    a = ap.parse_args()
    df = pd.read_csv(CELLS_CSV) if a.from_cells else compute_cells(a.per_cell)
    cell = {(r.build, int(r.ascension), int(r.act)): (int(r.n), float(r.accuracy)) for r in df.itertuples()}
    out, n_out = {}, {}
    for b in sorted(df["build"].unique(), key=boss_mask._vkey):
        mins = []
        for act in (1, 2, 3):
            good = [(asc, cell[(b, asc, act)]) for asc in range(0, 11) if (b, asc, act) in cell and cell[(b, asc, act)][0] >= a.min_cell_n]
            if not good:
                mins.append(None); continue
            bad = [asc for asc, (n, acc) in good if acc + math.sqrt(max(acc * (1 - acc), 1e-4) / n) < a.threshold]
            mins.append(11 if 10 in bad else max(a.floor_asc, (max(bad) + 1) if bad else 0))
        out[b] = mins; n_out[b] = int(sum(cell[(b, asc, 1)][0] for asc in range(11) if (b, asc, 1) in cell))
    known = [b for b in out if all(m is not None for m in out[b]) and n_out[b] >= 1000]   # builds with under 1,000 usable runs have noisy cells and borrow the nearest older build with an entry
    for b in out:
        if n_out[b] < 1000:
            out[b] = [None, None, None]
    for b in out:   # builds without a trusted cell (tiny builds) borrow the nearest older build that has an entry
        out[b] = [m if m is not None else out[max([k for k in known if boss_mask._vkey(k) <= boss_mask._vkey(b)] or known, key=boss_mask._vkey)][i] for i, m in enumerate(out[b])]
    json.dump({"threshold": a.threshold, "rule": "bad cell: accuracy + 1 standard error < threshold (cells with >= min_cell_n runs)", "min_cell_n": a.min_cell_n, "floor_asc": a.floor_asc, "min_asc": out, "runs_used": n_out}, open(boss_mask.PATH, "w"), indent=1)
    for b, m in out.items():
        print(b, m, n_out[b])


if __name__ == "__main__":
    main()
