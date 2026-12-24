"""Survival by floor, one curve per ascension level (all characters pooled). Usage: python sts1_survival_by_ascension.py counts.pkl outdir"""
import pickle, sys, numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.cm import ScalarMappable
t = pickle.load(open(sys.argv[1], 'rb')); out = sys.argv[2]
BOSS = {16: 'Act 1 boss', 33: 'Act 2 boss', 50: 'Act 3 boss'}
F = np.arange(1, 51)
def hazard(asc):
  tot, end = np.zeros(60), np.zeros(60)
  for (c, a, f, w), n in t.items():
    if a == asc and 1 <= f < 60:
      tot[f] += n; end[f] += 0 if w else n
  return (end / np.maximum(tot[::-1].cumsum()[::-1], 1))[1:51], tot[1:].sum()
cmap = LinearSegmentedColormap.from_list('seq', ['#c5dcf7', '#2a78d6', '#0b2f63'])
INK, MUTED, GRID = '#0b0b0b', '#52514e', '#e6e5e1'
fig, ax = plt.subplots(figsize=(10, 5.8)); fig.set_facecolor('#fcfcfb'); ax.set_facecolor('#fcfcfb')
rows = []
for a in range(21):
  h, n = hazard(a); S = np.cumprod(1 - h); rows.append((a, int(n), S[15], S[32], S[49]))
  ax.plot(F, S, color=cmap(a / 20), lw=2.6 if a == 20 else 1.4, zorder=3 if a == 20 else 2)
for f, lab in BOSS.items():
  ax.axvline(f, color='#9a9992', lw=1, ls=(0, (3, 3)), zorder=1)
  ax.text(f, 1.02, lab, ha='center', va='bottom', color=MUTED, fontsize=9)
for s in ('top', 'right'): ax.spines[s].set_visible(False)
for s in ('left', 'bottom'): ax.spines[s].set_color(GRID)
ax.grid(axis='y', color=GRID, lw=0.8); ax.set_axisbelow(True)
ax.tick_params(colors=MUTED, length=0); ax.set_xlabel('Floor', color=MUTED); ax.set_ylabel('Share of runs still alive after the floor', color=MUTED)
ax.set_title('Survival by floor, by ascension level', loc='left', color=INK, fontsize=13, fontweight='bold', pad=26)
ax.set_xlim(1, 51); ax.set_ylim(0, 1); ax.set_xticks([1, 5, 10, 16, 20, 25, 30, 33, 40, 45, 50]); ax.yaxis.set_major_formatter(lambda v, _: f'{v:.0%}')
cb = fig.colorbar(ScalarMappable(cmap=cmap, norm=plt.Normalize(0, 20)), ax=ax, pad=0.02, fraction=0.03, ticks=[0, 5, 10, 15, 20])
cb.set_label('Ascension level', color=MUTED); cb.outline.set_visible(False); cb.ax.tick_params(colors=MUTED, length=0)
fig.text(0.01, 0.01, 'Standard sts1 runs, all characters pooled. Dashed lines = boss floors. A20 drawn thicker.', color=MUTED, fontsize=8)
fig.tight_layout(rect=(0, 0.03, 1, 1)); fig.savefig(f'{out}/sts1_survival_by_ascension.png', dpi=200)
print('asc runs S16 S33 S50')
for r in rows: print(r[0], r[1], *(f'{x:.3f}' for x in r[2:]))
