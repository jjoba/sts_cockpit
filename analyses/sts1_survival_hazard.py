"""Survival and hazard by floor for sts1 finetuning-style runs (no trial/daily/seeded/endless/beta, post 2020-07 patch, A0-A20).
Input: pickled Counter {(character, ascension, floor_reached, victory): n} built by scanning data/raw. Usage: python sts1_survival_hazard.py counts.pkl outdir [min_ascension max_ascension]  (default 0 20; use 20 20 for A20 only)"""
import pickle, sys, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
t = pickle.load(open(sys.argv[1], 'rb')); out = sys.argv[2]
LO, HI = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, 20)
TAG = '' if (LO, HI) == (0, 20) else f'_a{LO}' if LO == HI else f'_a{LO}-{HI}'
ASC = 'A0-A20 pooled' if not TAG else (f'A{LO} only' if LO == HI else f'A{LO}-A{HI}')
CH = [('IRONCLAD', 'Ironclad', '#2a78d6'), ('THE_SILENT', 'Silent', '#eb6834'), ('DEFECT', 'Defect', '#1baf7a'), ('WATCHER', 'Watcher', '#eda100')]
BOSS = {16: 'Act 1 boss', 33: 'Act 2 boss', 50: 'Act 3 boss'}
F = np.arange(1, 51)
def hazard(chars):
  # hazard(f) = non-victory runs ending on floor f / runs that reached floor f (victory runs end at 51 or 56, outside the plotted range)
  tot, end = np.zeros(60), np.zeros(60)
  for (c, a, f, w), n in t.items():
    if c in chars and LO <= a <= HI and 1 <= f < 60:
      tot[f] += n; end[f] += 0 if w else n
  return (end / np.maximum(tot[::-1].cumsum()[::-1], 1))[1:51], tot[1:].sum()
series = [(lab, col, *hazard({c})) for c, lab, col in CH]
allh, n_all = hazard({c for c, _, _ in CH})
print('runs', int(n_all))
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e6e5e1'
def style(ax, ylabel, title):
  ax.set_facecolor('#fcfcfb'); ax.figure.set_facecolor('#fcfcfb')
  for s in ('top', 'right'): ax.spines[s].set_visible(False)
  for s in ('left', 'bottom'): ax.spines[s].set_color(GRID)
  ax.grid(axis='y', color=GRID, lw=0.8); ax.set_axisbelow(True)
  ax.tick_params(colors=MUTED, length=0); ax.set_xlabel('Floor', color=MUTED); ax.set_ylabel(ylabel, color=MUTED)
  ax.set_title(title, loc='left', color=INK, fontsize=13, fontweight='bold', pad=26)
  ax.set_xlim(1, 51); ax.set_xticks([1, 5, 10, 16, 20, 25, 30, 33, 40, 45, 50])
def bosses(ax, top):
  for f, lab in BOSS.items():
    ax.axvline(f, color='#9a9992', lw=1, ls=(0, (3, 3)), zorder=1)
    ax.text(f, top * 1.02, lab, ha='center', va='bottom', color=MUTED, fontsize=9)
def finish(fig, ax, name, sub):
  ax.legend(frameon=False, loc='upper right', labelcolor=MUTED, fontsize=9, ncol=2)
  fig.text(0.01, 0.01, sub, color=MUTED, fontsize=8)
  fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(f'{out}/{name}', dpi=200); plt.close(fig)
sub = f'{n_all/1e6:.1f}M standard sts1 runs, {ASC}. Dashed lines = boss floors. Run ends at floor reached (victories excluded from deaths).'

# 1 survival
fig, ax = plt.subplots(figsize=(10, 5.5)); style(ax, 'Share of runs still alive after the floor', f'Survival by floor ({ASC})')
for lab, col, h, _ in series:
  S_ = np.cumprod(1 - h); ax.plot(F, S_, color=col, lw=2, label=lab)
  ax.plot(list(BOSS), [S_[f - 1] for f in BOSS], 'D', color=col, ms=7, mec='#fcfcfb', mew=1.5, zorder=3)
ax.set_ylim(0, 1); ax.yaxis.set_major_formatter(lambda v, _: f'{v:.0%}'); bosses(ax, 1)
finish(fig, ax, f'sts1_survival_by_floor{TAG}.png', sub)

# 2 hazard
fig, ax = plt.subplots(figsize=(10, 5.5)); style(ax, 'Share of runs reaching the floor that end there', f'Hazard (death rate) by floor ({ASC})')
for lab, col, h, _ in series:
  ax.plot(F, h, color=col, lw=2, label=lab)
  ax.plot(list(BOSS), [h[f - 1] for f in BOSS], 'D', color=col, ms=7, mec='#fcfcfb', mew=1.5, zorder=3)
ax.set_ylim(0, 0.36); ax.yaxis.set_major_formatter(lambda v, _: f'{v:.0%}'); bosses(ax, 0.36)
finish(fig, ax, f'sts1_hazard_by_floor{TAG}.png', sub)
for lab, col, h, _ in series: print(lab, {BOSS[f]: round(h[f-1], 3) for f in BOSS})
