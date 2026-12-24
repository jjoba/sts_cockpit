"""How much training data supports each card's copies and upgraded copies, and which cards each character can have.

  ../sts_cockpit_venv/bin/python -I scripts/copy_support.py   ->  data/bench/copy_support.npz, copy_caps.json

Counts rows (finetune training runs, every floor; and the pretrain sample) holding at least k copies (k = 1..10) of a card and at least k upgraded copies, plus per character the rows
holding each card. copy_caps.json: for each card the most copies (and upgraded copies) held in at least MIN_ROWS rows of the finetune training rows plus the pretrain rows, the cap the
model is allowed to see (a copy above the cap is worth exactly nothing more to the model). allowed.json: the cards each character can hold (in at least ALLOWED_ROWS of its finetune rows: its own cards plus colorless).
"""
import json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import compare_v1_v5 as c
import pretrain_finetune as pf

D, B = "data", "data/bench"
MIN_ROWS = 1500
ALLOWED_ROWS = 8000   # native cards have 40k+ rows of their character, cards of other classes a few hundred to ~3k, colorless ~10k+
K = 10


def tally(path, vocab, keep, n_cards, acc):
    for ch in pf.chunks(path):
        if keep is not None:
            ch = ch[ch["run_hash"].isin(keep)]
        if not len(ch):
            continue
        Mr = c.count_matrix(ch, "cards", vocab["cards"]).tocsr(); M = Mr.tocsc(); U = c.count_matrix(ch, "ups", vocab["cards"]).tocsc()
        for k in range(1, K + 1):
            acc["cards"][:, k - 1] += np.asarray((M >= k).sum(0)).ravel(); acc["ups"][:, k - 1] += np.asarray((U >= k).sum(0)).ravel()
        for ci, chn in enumerate(c.CHARS):
            m = (ch["character"] == chn).values
            if m.any():
                acc["char"][ci] += np.asarray((Mr[m] >= 1).sum(0)).ravel()


def main():
    d = c.load(); vocab = json.load(open(pf.VOCAB)); n = len(vocab["cards"])
    train_runs = set(d["train"]["run_hash"])
    out = {}
    for name, path, keep in [("finetune", f"{D}/snapshots/finetune_all.csv.gz", train_runs), ("pretrain", pf.PRE, None)]:
        acc = dict(cards=np.zeros((n, K), np.int64), ups=np.zeros((n, K), np.int64), char=np.zeros((len(c.CHARS), n), np.int64))
        tally(path, vocab, keep, n, acc)
        out[name] = acc
        print(name, "done", flush=True)
    np.savez(f"{B}/copy_support.npz", cards=vocab["cards"], **{f"{nm}_{k}": v for nm, a in out.items() for k, v in a.items()})
    tot_c = out["finetune"]["cards"] + out["pretrain"]["cards"]; tot_u = out["finetune"]["ups"] + out["pretrain"]["ups"]
    caps = {card: [int(max(1, (tot_c[i] >= MIN_ROWS).sum())), int(max(1, (tot_u[i] >= MIN_ROWS).sum()))] for i, card in enumerate(vocab["cards"])}
    json.dump(caps, open(f"{B}/copy_caps.json", "w"))
    allowed = {chn: [card for i, card in enumerate(vocab["cards"]) if out["finetune"]["char"][ci, i] >= ALLOWED_ROWS] for ci, chn in enumerate(c.CHARS)}
    json.dump(allowed, open(f"{B}/allowed.json", "w"))
    cc = np.array([v[0] for v in caps.values()])
    print("cap (total copies) distribution:", pd.Series(cc).value_counts().sort_index().to_dict())
    print("allowed cards per character:", {k: len(v) for k, v in allowed.items()})


if __name__ == "__main__":
    main()
