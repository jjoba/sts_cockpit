"""Builds data/bench/v12_copy_probe/summary.html (charts embedded) from the probe outputs. No model inference."""
import base64, io, json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
O = "data/bench/v12_copy_probe"
def img(fig):
    b = io.BytesIO(); fig.savefig(b, format="png", dpi=130, bbox_inches="tight"); plt.close(fig); return base64.b64encode(b.getvalue()).decode()
def tag(fig, cap): return f'<figure><img src="data:image/png;base64,{img(fig)}" style="max-width:100%"><figcaption>{cap}</figcaption></figure>'
cur = pd.read_csv(f"{O}/copy_curves.csv"); ens = cur[(cur["model"] == "ensemble")]
figs = []
# 1 mean marginal by copy, win and act-1 heads
fig, ax = plt.subplots(figsize=(7.5, 4))
for head, col in [("win", "#c0392b"), ("beat_act1_boss", "#2980b9"), ("beat_act2_boss", "#27ae60")]:
    g = ens[ens["head"] == head]; ks = range(1, 9)
    ax.plot(ks, [g[f"m{k}"].mean() for k in ks], marker="o", color=col, label=head + " (mean)")
    ax.plot(ks, [g[f"m{k}"].median() for k in ks], ls="--", color=col, alpha=.5)
ax.axhline(0, color="k", lw=.6); ax.set_xlabel("k-th plain copy added"); ax.set_ylabel("marginal log-odds"); ax.legend(fontsize=8); ax.grid(alpha=.25)
ax.set_title("480 cards x 100 real decks: marginal value of the k-th copy (dashed = median)")
figs.append(tag(fig, "The win head's dip at copies 4-5 and jump at 7 is the same for nearly every card (median tracks mean), so it is a shared count effect, not card knowledge."))
# 2 beyond support
w = ens[ens["head"] == "win"]
fig, ax = plt.subplots(figsize=(7.5, 4)); bins = np.linspace(-0.6, 0.6, 41)
ax.hist([r["m%d" % min(r["cap"] + 1, 8)] for _, r in w.iterrows()], bins=bins, color="#c0392b", alpha=.8)
ax.axvline(0, color="k", lw=.8); ax.set_xlabel("marginal log-odds of the first copy beyond the data (cap+1)"); ax.set_ylabel("cards"); ax.set_title("Win head: first unsupported copy, per card (29% above +0.02, 11% above +0.10)")
figs.append(tag(fig, "Cap = most copies held in at least ~1,500 training rows."))
# 3 taunt / bludgeon mature
tb = pd.read_csv(f"{O}/taunt_bludgeon_mature.csv"); tb = tb[tb["head"] == "win"]
fig, ax = plt.subplots(figsize=(7.5, 4))
for _, r in tb.iterrows():
    ax.plot(range(9), [r[f"z{k}"] - r["z0"] for k in range(9)], marker="o", label=r["card"].title())
ax.axhline(0, color="k", lw=.6); ax.set_xlabel("plain copies in a mature Ironclad deck (floors 25-45, ~26 cards)"); ax.set_ylabel("win log-odds vs 0 copies"); ax.legend(); ax.grid(alpha=.25)
ax.set_title("Taunt and Bludgeon on mature decks (300 held-out decks, ensemble of 2)")
figs.append(tag(fig, "Taunt's best count is 8 in 97% of decks; Bludgeon's best is 0 in 82% but 8 in 14%."))
# 4 bludgeon upgraded
bu = pd.read_csv(f"{O}/bludgeon_upgraded_curve.csv")
fig, ax = plt.subplots(figsize=(7.5, 4))
for v, col in [("all copies upgraded", "#c0392b"), ("extra copies plain", "#7f8c8d")]:
    g = bu[bu["variant"] == v]; ax.plot(g["copies"], g["win"], marker="o", color=col, label=v)
ax.set_xlabel("Bludgeon copies (1 already upgraded in the deck)"); ax.set_ylabel("mean win probability"); ax.legend(); ax.grid(alpha=.25)
ax.set_title(f"Decks that already hold an upgraded Bludgeon, floors 28-45 (n={int(bu['n'].iloc[0])})")
figs.append(tag(fig, "Reproduces the observed shape: with copies upgraded, win rises to a peak at 4-5 copies, dips at 6-8, then rises again at 9. Plain extra copies trough at 5 then climb steeply. Cap in the data is 2 copies."))
# 5 deck size chart
figs.append(f'<figure><img src="data:image/png;base64,{base64.b64encode(open(O + "/decksize_a10.png", "rb").read()).decode()}" style="max-width:100%"><figcaption>A10 win rate by deck size on arrival at act 2 / act 3 (solid observed, dashed model).</figcaption></figure>')
# 6 deck-size hypothesis
ra = pd.read_csv(f"{O}/decksize_residual_by_relsize.csv"); rb = pd.read_csv(f"{O}/decksize_residual_by_abs.csv")
fig, axs = plt.subplots(1, 2, figsize=(13, 4))
x = range(len(ra)); axs[0].errorbar(x, ra["resid"] * 100, yerr=1.96 * ra["resid_se"] * 100, marker="o", color="#2c3e50", capsize=3)
axs[0].set_xticks(list(x)); axs[0].set_xticklabels(ra["relbin"]); axs[0].axhline(0, color="k", lw=.6); axs[0].set_xlabel("deck size relative to median for character x floor band"); axs[0].set_ylabel("observed minus model win (points)")
axs[0].set_title("Calibration by relative deck size (376k test rows)"); axs[0].grid(alpha=.25)
axs[1].plot(range(len(rb)), rb["add_random_card"] * 100, marker="o", color="#c0392b", label="add a random card"); axs[1].plot(range(len(rb)), rb["remove_random_card"] * 100, marker="o", color="#2980b9", label="remove a random non-basic card")
axs[1].set_xticks(range(len(rb))); axs[1].set_xticklabels(["<=15", "16-18", "19-21", "22-24", "25-27", "28-30", "31+"]); axs[1].axhline(0, color="k", lw=.6)
axs[1].set_xlabel("deck size"); axs[1].set_ylabel("model win change (points)"); axs[1].legend(); axs[1].grid(alpha=.25); axs[1].set_title("Model's counterfactual effect of one card")
figs.append(tag(fig, "Left: the model over-predicts about 0.9 points everywhere (uncalibrated; production applies Platt) but no more for big decks. Right: adding a random card costs about 0.6 points beyond 22 cards and the cost plateaus; removing a random non-basic still looks harmful even at 31+."))
html = """<html><head><meta charset=utf-8><title>V12 card copies and deck size</title><style>body{font:15px/1.5 -apple-system,sans-serif;max-width:900px;margin:30px auto;padding:0 16px}img{border:1px solid #ddd}figcaption{color:#555;font-size:13px;margin-bottom:24px}table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:3px 8px}</style></head><body>
<h1>V12: card copies, upgrades and deck size</h1>
<p>All results are inference only (no training), on the 1211 V12 members s0 and s1 (ensemble = mean probability) with held-out validation / test rows. Scripts are in <code>sts2/scripts/v12_*.py</code>, data in <code>sts2/data/bench/v12_copy_probe/</code>.</p>
<h2>1. The problem</h2><ul>
<li>On the win head the average extra copy is mildly negative, but the pattern by copy number is the same for nearly every card: dip at copies 4-5, jump at copy 7 (median +0.18 log-odds). A shared count effect, not card knowledge.</li>
<li>29% of cards still gain more than +0.02 log-odds from the first copy beyond the data (11% more than +0.10). The act-1 boss head is worse: 38% gain, mean marginal positive for copies 1-2.</li>
<li>Marginal returns increase (second difference above +0.05) in 21% of steps inside the data's support and 39% beyond it.</li>
<li>Likely causes (untested): a per-card linear term on raw counts and a shared count embedding trained only where data exist.</li></ul>
<h2>2. Taunt and Bludgeon</h2><ul>
<li>Mature decks: Taunt's best count of 0-8 is 8 copies in 97% of decks (marginals -0.10, -0.16 for copies 3-4 then +0.36 at copy 7). Bludgeon's best is 0 copies in 82%, 8 in 14%, 4+ in 15%.</li>
<li>The user's observation: very mature decks do not recommend Bludgeon, but a deck that took and upgraded one early gets strong support for more later. Confirmed in decks holding an upgraded Bludgeon: with all copies upgraded, win peaks at 4-5 copies (0.484), dips to 0.468 at 8, then rises at 9; with extra plain copies the curve troughs at 5 (0.369) and climbs to 0.487 at 9. The data caps Bludgeon at 2 copies, so everything past 2 is extrapolation, and the jagged shape is the shared count artefact on top of a large upgrade effect.</li></ul>
<h2>3. How counts are encoded</h2><ul>
<li>One token per distinct card, with an embedding of the card id, of the total copies and of the upgraded copies (each clamped at 9). Two Taunts and a Taunt+ = Taunt, 3 copies, 1 upgraded. Raw counts also feed a linear path.</li>
<li>Enchantments: a count of enchanted copies per card (at most copies held) and a single enchantment kind id per card, so two different kinds on copies of one card cannot both be shown.</li>
<li>Upgrades matter a lot: Taunt x3 averages 50.3% win with 0 upgraded and 54.6 / 58.8 / 61.9% with 1 / 2 / 3 upgraded (Bludgeon x3: 47.6% to 54.2%). About +4 points per Taunt upgrade looks large; unverified against the game.</li></ul>
<h2>4. Optimal deck size</h2><ul>
<li>At A10 most characters have their highest observed win rate with small decks (about 14-18 cards entering act 2, 19-22 entering act 3), declining steadily after. Defect is the exception: small decks do worst and it peaks near 21 entering act 2. The model follows these shapes closely. Association only, no skill adjustment.</li></ul>
<h2>5. Hypothesis: the model under-penalizes big decks</h2><ul>
<li>Not supported by calibration. Observed minus model win is about -0.9 points at every relative deck size (an uncalibrated offset); the largest decks (+7 or more cards over the median) are at -0.15 points, no worse. Floors 34-45 big decks show +0.7 points (observed higher than the model).</li>
<li>Counterfactual: adding a random card the character could hold changes the model's win by +0.3 points at 14 cards, about 0 at 17, then -0.3 at 20 and -0.6 beyond 23, plateauing rather than worsening. That is comparable to the observed slope in the A10 chart (about -0.5 to -1 point per card) but does not grow for the biggest decks.</li>
<li>Removing a random non-basic card costs the model -1.7 points at 15 cards and still -0.5 at 31+. The model thinks a typical non-basic card in a very large deck is slightly net positive; a thinning-favouring prior would aim for about 0 there. Weak and not conclusive: real removals are not random.</li>
<li>Not done: a decision-level check (model's take rate vs the player's skip rate on card offers by deck size). The test decision file <code>data/bench/test_card_decisions.csv.gz</code> is missing after the data refresh.</li></ul>
<h2>6. Proposed prior (not built)</h2><ul>
<li>A training-time penalty on synthetic decks: add 0-3 extra copies of a random allowed card and penalize each step where the marginal fails to shrink and drift down, <code>w * relu(d_{j+1} - (lambda * relu(d_j) - delta))</code>. The weight w falls with the number of training rows holding that many copies, so real cases with data (and synergy cards) are left to the data.</li>
<li>Add a card-independent term for the shared count artefact (counts above about 4), and apply it to the milestone logits, especially the act-1 boss head.</li>
<li>Acceptance: share of cards gaining past their cap, mean marginals at copies 3-6, held-out log loss on rows with 2+ copies not worse, and the Taunt, Bludgeon and Perfected Strike curves.</li></ul>
<h2>Charts</h2>""" + "".join(figs) + """
<h2>Caveats</h2><ul><li>Models: the production 1206 members use an older vocabulary than the refreshed data, so the 1211 members were probed (s2 was still training). Two members only; their copy-3 marginals correlate 0.86 across cards.</li><li>Observed deck-size curves are associations. Contexts for the copy curves are real decks with the card swapped in, which can be unrealistic at high counts.</li></ul></body></html>"""
open(f"{O}/summary.html", "w").write(html); print("ok")
