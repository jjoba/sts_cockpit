"""How much do ensemble members agree, and does it change decisions? (companion of ensemble_eval.py)

  ../sts_cockpit_venv/bin/python -I scripts/ensemble_agreement.py --members <m1>,<m2>,<m3> [--others production/current] --name v9_ensemble --device mps

Everything is on the held-out test data, on the win head (the three heads are reported for the row-level part). Per-model scores come from interaction_bench (cached files are reused).
  A. rows: per row, the spread of the members' win probabilities (max - min, in percentage points) overall and by predicted-probability band, and the correlation of their logits.
  B. adding a card: for every real card offer (test_card_decisions) the members' win probability with that card added, and its change against skipping, per member: spread of the absolute
     probability, spread of the change, how often all members agree on the sign, correlation of the changes between members, and the spread relative to the size of the change.
  C. decisions: for card offers (skip + 3) and relic offers (3) the top option of each member and of the ensemble (mean probability): unanimity, pairwise and member-vs-ensemble agreement,
     agreement with what the player took, and the cost in the ensemble's own win probability of following a single member instead of the ensemble (percentage points, mean and by disagreement).
Output: model_objects/bench/<name>/agreement_*.csv and a printed summary."""
import argparse, itertools, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import interaction_bench as ib

sig = ib.sigmoid
ap = argparse.ArgumentParser()
ap.add_argument("--members", required=True); ap.add_argument("--others", default=""); ap.add_argument("--name", default="ensemble"); ap.add_argument("--device", default="cpu")
a = ap.parse_args()
out = f"{ib.M}/bench/{a.name}"; os.makedirs(out, exist_ok=True)
members = ib.load_models(a.members.split(","), a.device); others = ib.load_models([x for x in a.others.split(",") if x], a.device)
names = [m.name for m in members]; k = len(members)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); pd.set_option("display.float_format", lambda v: f"{v:.4f}")
info = pd.read_csv(f"{ib.B}/test_run_info.csv.gz", keep_default_na=False); bosses = ib.main_bosses(info)
q = lambda x, ps=(50, 90, 99): {f"p{p}": float(np.percentile(x, p)) for p in ps}

# ---------------------------------------------------------------- A. rows
R = ib.load_rows(bosses)
Z = ib.row_logits(members, R)
rows = []
for h, head in enumerate(ib.HEADS):
    P = np.stack([sig(Z[n][:, h]) for n in names], 1); L = np.stack([Z[n][:, h] for n in names], 1)
    m = P.mean(1); rng_ = (P.max(1) - P.min(1)) * 100
    corr = np.mean([np.corrcoef(L[:, i], L[:, j])[0, 1] for i, j in itertools.combinations(range(k), 2)])
    for band, lo, hi in [("all", 0, 1.01), ("<5%", 0, .05), ("5-15%", .05, .15), ("15-30%", .15, .30), ("30-50%", .30, .50), (">50%", .50, 1.01)]:
        mk = (m >= lo) & (m < hi)
        if mk.sum() >= 200:
            rows.append(dict(head=head, band=band, rows=int(mk.sum()), mean_p=float(m[mk].mean()), range_pp_mean=float(rng_[mk].mean()), **{f"range_pp_{kk}": v for kk, v in q(rng_[mk]).items()},
                             share_range_gt_2pp=float((rng_[mk] > 2).mean()), share_range_gt_5pp=float((rng_[mk] > 5).mean()), logit_corr=float(corr)))
A = pd.DataFrame(rows); A.to_csv(f"{out}/agreement_rows.csv", index=False)
print("\n== A. spread of the members' probabilities on test rows (range = max - min over members, percentage points) ==")
print(A.to_string(index=False))

# ---------------------------------------------------------------- B and C. decisions
vocab = members[0].vocab
summary = []
for kind in ("card", "relic"):
    dec = ib.load_decisions(kind, bosses, vocab)
    allm = members + others
    S = {m.name: ib.score_decisions(m, dec, kind)[:, :, 2] for m in allm}     # (n, slots) win logits; card: slot 0 = skip
    Pm = np.stack([sig(S[n]) for n in names], 0)                                # (k, n, slots)
    Pe = Pm.mean(0)                                                              # ensemble: mean probability
    pick = dec["pick"].values; slot = pick if kind == "card" else pick - 1
    n = len(dec)
    if kind == "card":
        # ---- B. adding a card: offers 1..3 against skip
        rows = []
        add = Pm[:, :, 1:]; delta = (Pm[:, :, 1:] - Pm[:, :, :1]) * 100          # percentage points
        rng_abs = (add.max(0) - add.min(0)) * 100; rng_d = delta.max(0) - delta.min(0)
        sign_agree = (np.sign(delta).min(0) == np.sign(delta).max(0))
        mean_abs_d = np.abs(delta.mean(0))
        pairs = list(itertools.combinations(range(k), 2))
        dcorr = np.mean([np.corrcoef(delta[i].ravel(), delta[j].ravel())[0, 1] for i, j in pairs])
        from scipy.stats import spearmanr
        dsp = np.mean([spearmanr(delta[i].ravel(), delta[j].ravel())[0] for i, j in pairs])
        B = dict(offers=int(rng_abs.size), win_prob_range_pp_mean=float(rng_abs.mean()), **{f"win_prob_range_pp_{kk}": v for kk, v in q(rng_abs).items()},
                 delta_range_pp_mean=float(rng_d.mean()), **{f"delta_range_pp_{kk}": v for kk, v in q(rng_d).items()}, mean_abs_ensemble_delta_pp=float(mean_abs_d.mean()),
                 share_members_agree_on_sign=float(sign_agree.mean()), delta_corr_between_members=float(dcorr), delta_spearman_between_members=float(dsp),
                 share_offers_where_range_exceeds_delta=float((rng_d > mean_abs_d).mean()))
        pd.DataFrame([B]).T.to_csv(f"{out}/agreement_add_card.csv", header=["value"])
        print("\n== B. adding a card (real offers vs skip, win head, percentage points) =="); print(pd.DataFrame([B]).T.to_string(header=False))
        ex = np.random.default_rng(0).choice(n, 6, replace=False)
        tab = pd.DataFrame([dict(floor=int(dec["floor"].values[i]), card=dec[f"opt{s}"].values[i], skip=" / ".join(f"{100 * Pm[j, i, 0]:.1f}" for j in range(k)),
                                 added=" / ".join(f"{100 * Pm[j, i, s]:.1f}" for j in range(k))) for i in ex for s in (1,)])
        print("\nexamples, win % per member (seed order):"); print(tab.to_string(index=False)); tab.to_csv(f"{out}/agreement_add_card_examples.csv", index=False)
    # ---- C. decisions
    tops = Pm.argmax(2); top_e = Pe.argmax(1)                                    # (k, n), (n,)
    unanimous = (tops == tops[0]).all(0)
    pair_ag = np.mean([(tops[i] == tops[j]).mean() for i, j in itertools.combinations(range(k), 2)])
    best_e = Pe.max(1)
    rows = []
    for idx, nm in enumerate(names):
        cost = (best_e - Pe[np.arange(n), tops[idx]]) * 100
        rows.append(dict(who=nm, top1_matches_player=float((tops[idx] == slot).mean()), agrees_with_ensemble=float((tops[idx] == top_e).mean()), cost_pp_mean=float(cost.mean()),
                         cost_pp_mean_when_differs=float(cost[tops[idx] != top_e].mean()) if (tops[idx] != top_e).any() else 0.0, share_cost_gt_0p5pp=float((cost > 0.5).mean()), share_cost_gt_1pp=float((cost > 1).mean())))
    rows.append(dict(who="ENSEMBLE", top1_matches_player=float((top_e == slot).mean()), agrees_with_ensemble=1.0, cost_pp_mean=0.0, cost_pp_mean_when_differs=0.0, share_cost_gt_0p5pp=0.0, share_cost_gt_1pp=0.0))
    for m in others:
        t = S[m.name].argmax(1); cost = (best_e - Pe[np.arange(n), t]) * 100
        rows.append(dict(who=f"{m.name} (not in ensemble)", top1_matches_player=float((t == slot).mean()), agrees_with_ensemble=float((t == top_e).mean()), cost_pp_mean=float(cost.mean()),
                         cost_pp_mean_when_differs=float(cost[t != top_e].mean()) if (t != top_e).any() else 0.0, share_cost_gt_0p5pp=float((cost > 0.5).mean()), share_cost_gt_1pp=float((cost > 1).mean())))
    C = pd.DataFrame(rows); C.to_csv(f"{out}/agreement_decisions_{kind}.csv", index=False)
    srt = np.sort(Pe, 1); margin = (srt[:, -1] - srt[:, -2]) * 100
    extra = dict(decisions=n, members_unanimous_on_top_option=float(unanimous.mean()), pairwise_top_agreement=float(pair_ag), median_gap_best_vs_second_pp=float(np.median(margin)),
                 share_gap_below_0p5pp=float((margin < 0.5).mean()))
    if kind == "card":
        take = (tops > 0); extra["members_unanimous_take_vs_skip"] = float((take == take[0]).all(0).mean()); extra["ensemble_skip_rate"] = float((top_e == 0).mean()); extra["player_skip_rate"] = float((pick == 0).mean())
    print(f"\n== C. {kind} decisions (win head) =="); print(pd.Series(extra).to_string()); print(C.to_string(index=False))
    summary.append((kind, extra))
pd.DataFrame({kind: e for kind, e in summary}).to_csv(f"{out}/agreement_decisions_summary.csv")
