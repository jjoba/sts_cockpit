'''Convergence of the 40 epoch set transformer: one parameter by epoch plus how much all parameters move per epoch. Reads the epoch checkpoints (one per epoch, no finer history is saved).'''
import sys, glob, re, numpy as np, torch
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, 'ui/server'); import engine
D = 'model_objects/dev/fnn_v27b_st_hp_gold_boss_asc_ep40'
files = sorted(glob.glob(f'{D}/finetuning_epoch_*.pth'), key = lambda p: int(re.search(r'epoch_(\d+)\.pth', p).group(1)))
files = [f for f in files if '_ema' not in f]
sds = [torch.jit.load(f, map_location = 'cpu').state_dict() for f in files]
ep = np.arange(1, len(sds) + 1)
cols = engine.COLS_929
ci = lambda name: cols.index(name)
CARD = 'corruption'
w_heart = np.array([s['linear_relu_stack.linear.weight'][4, ci(CARD)].item() for s in sds])   # additive Heart head weight of Corruption
w_act2 = np.array([s['linear_relu_stack.linear.weight'][1, ci(CARD)].item() for s in sds])
emb = np.array([s['linear_relu_stack.item.weight'][ci(CARD), 0].item() for s in sds])          # first coordinate of Corruption's token embedding
keys = [k for k, v in sds[0].items() if v.dtype.is_floating_point and 'buf' not in k and 'input_' not in k and k.startswith('linear_relu_stack')]
flat = lambda s: torch.cat([s[k].flatten() for k in keys]).numpy()
V = np.stack([flat(s) for s in sds]); step = np.linalg.norm(np.diff(V, axis = 0), axis = 1); rel = step / np.linalg.norm(V[1:], axis = 1)
fig, ax = plt.subplots(1, 3, figsize = (16, 4.4))
ax[0].plot(ep, w_heart, 'o-', label = f'{CARD} -> Heart head'); ax[0].plot(ep, w_act2, 's-', label = f'{CARD} -> act 2 head'); ax[0].set_title('Additive weight of one card, by epoch'); ax[0].set_xlabel('epoch'); ax[0].set_ylabel('weight (logit per copy)'); ax[0].legend()
ax[1].plot(ep, emb, 'o-', color = 'tab:green'); ax[1].set_title(f'Token embedding of {CARD}, coordinate 0'); ax[1].set_xlabel('epoch')
ax[2].plot(ep[1:], rel, 'o-', color = 'tab:red'); ax[2].set_title('Change of all parameters per epoch (relative norm)'); ax[2].set_xlabel('epoch'); ax[2].set_yscale('log')
for a in ax: a.grid(alpha = .3)
fig.suptitle(f'fnn_v27b_st_hp_gold_boss_asc_ep40, epochs 1-{len(sds)} of 40 (cosine learning rate still high)'); fig.tight_layout(); fig.savefig('analyses/st40_param_convergence.png', dpi = 130)
print('epochs', len(sds)); print('heart weight', np.round(w_heart, 3)); print('rel change', np.round(rel, 4))
