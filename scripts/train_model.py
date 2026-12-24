'''
    Trains model to predict how likely a given deck is to win

    The network has one output (head) per milestone of a run, all sharing the hidden layers (see HEAD_NAMES / process_data.py LABEL_COLS):
    beat the act 1 boss, act 2 boss, first act 3 boss, second act 3 boss (A20 only) and kill the Heart. Heart kill is the last head and the one the cockpit uses and every
    metric below is reported for. The other heads are extra training signal (far more positives than the Heart). A row already past a
    milestone, or for one the run doesn't have (the second act 3 boss below A20), has label -1 for it, which is left out of that head's loss.
    head_weights sets the weight of each head in the loss, a weight of 0 turns a head off, so head_weights=[0,0,0,0,1] is the old single target model.

    Everything needed to compare model / architecture choices is written to model_objects/dev/<model_version>/:
      config.json       settings, data stats, git commit, parameter count
      baselines.json    what simple models score on the same finetuning test rows (is the network moving the needle?)
      metrics.csv       one row per epoch: train vs test gap, ranking (AUC, average precision, lift), calibration, grad / weight norms
      segments.csv      per epoch finetuning test metrics by character and floor range
      calibration.csv   per epoch predicted vs actual win rate by prediction decile
      summary.json      best epochs and final numbers
      learning_curves.png
    and one line per run is appended to model_objects/experiments.csv so runs can be compared side by side.

    Usage (from the project root):
      python scripts/train_model.py
      python scripts/train_model.py --set model_version=fnn_v17_wide hidden_width=1400 dropout=0.3
      python scripts/train_model.py --set model_version=fnn_v17_no_pretrain stages=finetuning
    Any key in DEFAULT_CONFIG can be overridden with --set key=value (values are read as json where possible).
'''
import torch
import os
import sys
import json
import copy
import gc
import shutil
import subprocess
import threading
import queue

from time import time

import numpy as np
import pandas as pd

from torch import nn
from torch.utils.data import Dataset

from sklearn.linear_model import LogisticRegression
from run_state import BOSS_ACTS, EXTRA_GROUPS
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_curve

# Cards + relics + characters + floor, must match process_data.py and starting_decks.csv
N_FEATURES = 929

# Heads of the network, in the order process_data.py writes the label columns that follow the features in every row
HEAD_NAMES = ['beat_act1_boss', 'beat_act2_boss', 'beat_act3_boss', 'beat_act3_second_boss', 'heart_kill']
N_HEADS = len(HEAD_NAMES)
HEART = N_HEADS - 1
N_COLS = N_FEATURES + N_HEADS

# Data written by process_data.py since v24 has extra run state columns (HP, max HP, gold) between the 929 features and the labels, described by layout.json in the
# data folder. extra_features in the config picks which groups the network gets; set_layout() sets the globals below before any data is read
EXTRA_SCALES = {'hp_pct': 1 / 100, 'max_hp': 1 / 100, 'gold_25': 1 / 20, **{c: 1.0 for _, cols, _ in BOSS_ACTS for c in cols}, 'ascension': 1 / 20, 'asc_a20': 1.0} # brings the stored int8 values to about 0-1 (boss columns are already 0 / 1)
N_COLS_FILE = N_COLS
INPUT_COLS = np.arange(N_FEATURES)
INPUT_SCALE = np.ones(N_FEATURES, dtype = np.float32)
ASC_COL = None # column of the ascension level in a data row (None when the data folder has none)
ASC_INPUT_IDX = None # position of the ascension level in the network input (None when the ascension group is not an input)
BOSS_INPUT_IDX = [] # per act, positions of its three boss columns in the network input (empty when the boss group is not an input)

def set_layout(data_dir, extra_features):
    global N_COLS, INPUT_COLS, INPUT_SCALE, BOSS_INPUT_IDX, ASC_COL, ASC_INPUT_IDX
    layout_path = f'{data_dir}/layout.json'
    extra_cols = json.load(open(layout_path))['extra_cols'] if os.path.exists(layout_path) else []
    N_COLS = N_FEATURES + len(extra_cols) + N_HEADS
    ASC_COL = N_FEATURES + extra_cols.index('ascension') if 'ascension' in extra_cols else None
    chosen = [c for g in extra_features for c in EXTRA_GROUPS[g]]
    missing = [c for c in chosen if c not in extra_cols]
    if missing:
        raise SystemExit(f'extra_features {extra_features} need columns {missing} that {data_dir} does not have')
    INPUT_COLS = np.concatenate([np.arange(N_FEATURES), [N_FEATURES + extra_cols.index(c) for c in chosen]]).astype(int)
    INPUT_SCALE = np.concatenate([np.ones(N_FEATURES), [EXTRA_SCALES[c] for c in chosen]]).astype(np.float32)
    ASC_INPUT_IDX = N_FEATURES + chosen.index('ascension') if 'ascension' in chosen else None
    BOSS_INPUT_IDX = [[N_FEATURES + chosen.index(c) for c in cols] for _, cols, _ in BOSS_ACTS] if all(c in chosen for _, cols, _ in BOSS_ACTS for c in cols) else []

# Last feature columns of a row are floor, then the one hot characters (see process_data.py)
FLOOR_COL = N_FEATURES - 5
CHARACTERS = ['defect', 'ironclad', 'the_silent', 'watcher']
CHARACTER_COLS = list(range(N_FEATURES - 4, N_FEATURES))

# Floor ranges metrics are broken out by
FLOOR_BUCKETS = [('floor_01_10', 1, 10), ('floor_11_25', 11, 25), ('floor_26_40', 26, 40), ('floor_41_plus', 41, 127)]

DEFAULT_CONFIG = {
    'model_version': 'fnn_v20',
    'seed': 0,

    # Architecture: n_hidden layers of hidden_width units (ReLU, dropout) then a sigmoid output
    'n_hidden': 4,
    'hidden_width': N_FEATURES,
    'dropout': 0.5,
    # mlp = the fully connected network above. fm = an interaction limited network (v27): an additive term per head over every input (cards, relics, floor, character, run state)
    # plus a floor bias plus a low rank pairwise term, sum over factors f of lambda[head, f] * ((x V)_f^2 - (x^2 V^2)_f) / 2 with fm_rank factors shared by the heads.
    # Every card pair interacts only through the rank fm_rank factor space, so it cannot fit a separate effect for each deck
    'architecture': 'mlp',
    'fm_rank': 32,
    # fm only: a small residual MLP added to the FM logits (0 = none). Depth x width ReLU layers with dropout, the output layer starts at zero so training starts as the plain FM
    'fm_mlp_width': 0,
    'fm_mlp_depth': 2,
    'fm_mlp_dropout': 0.3,
    # architecture=set: a Set Transformer (v27). Cards and relics held are tokens (plain or upgraded column + count embedding), floor / character / run state is one context token.
    # set_layers = 0 is a Deep Set (token MLP, mean pool). Output = additive linear term + floor bias + zero initialised set readout, per head
    'set_dim': 64, 'set_layers': 2, 'set_heads': 4, 'set_dropout': 0.1, 'set_max_tokens': 72, 'set_size': False, # set_size: the readout also sees how many tokens (deck + relics) there are, mean pooling alone loses the set size

    # How upgraded cards enter the network: split = a copy is in either card (plain) or card_u (upgraded), cumulative = an upgraded copy is in BOTH, so card is
    # the total copies and card_u how many of them are upgraded (what Searing Blow's columns already do). The data and the cockpit inputs stay as they are,
    # the model adds the upgraded columns onto their plain ones as its first step
    'upgrade_encoding': 'cumulative',

    # Folder under data/ holding the training files, and which extra run state groups (see run_state.EXTRA_GROUPS: hp, gold) the network gets as inputs.
    # The default folder has no extra columns (the 929 column layout of v21-v23)
    'data_dir_name': 'training_data',
    'extra_features': [],
    # With the boss group as an input: the share of rows in which each act's boss columns are zeroed (each act independently, regardless of the row's outcome), so a
    # network used with an unknown boss (the act 1 boss is known from floor 1 in the data) has seen that case. 0 = never. Ignored without the boss group
    'boss_dropout': 0.15,
    # Finetuning rows from runs below this ascension are not trained on (0 = all). Data folders with lower ascension rows in finetuning come from process_data.py with
    # FINETUNE_MIN_ASCENSION (the test file stays A20), e.g. min_ascension=1 drops the A0 runs. Other stages are not filtered
    'min_ascension': 0,
    # v27 data (process_data.py ALL_FLOORS_A20=1): the finetuning files hold EVERY floor of each A20 run and a train.pool side file flags those rows (the rest, runs below A20, are
    # always used). With epoch_floor_rate > 0 every epoch trains on all unflagged rows plus a fresh uniform sample of this share of the flagged ones, so a run of last floor L
    # contributes about rate * L floors (0.25 = L / 4) and every floor is seen over the epochs, with equal weights for every row. 0 = every row every epoch (the v26 behaviour)
    'epoch_floor_rate': 0.0,
    # Loss weight of finetuning rows below A20 (1 = as A20 rows, 0.25 = a quarter as much). The row weights apply to every head's average, so the A20 rows count for
    # more of each batch's loss. Needs the ascension group as an input
    'lower_asc_weight': 1.0,

    # Priors that upgrading a card should not lower the win probability (cumulative encoding only). upgrade_l2 penalizes the squared first layer weights of the
    # upgraded columns, which pulls an upgraded copy toward the plain card. upgrade_flip_weight adds a hinge on the logit: in upgrade_flip_rows rows of each batch
    # one upgraded card is made plain again and the model is penalized, on every head, when that raises the logit by more than upgrade_flip_margin (evaluated
    # without dropout, as the model is used)
    'upgrade_l2': 0.0,
    'upgrade_flip_weight': 1.0,
    'upgrade_flip_rows': 32,
    'upgrade_flip_margin': 0.0,

    # Diminishing returns prior for duplicate copies (outstanding_experiments.md item 21). copy_flip_weight > 0 adds, on every copy_flip_every th batch (weight times that
    # number), a hinge on the second difference of every head's logit in the number of copies of a card: a real deck gets plain copies of a random card (capped cards of
    # copy_caps.json only, whose counts above the cap have little data) added until it holds m = cap - 1 + 0..3 copies, and the logit at m + 2 copies minus m + 1 should
    # not be more than the logit at m + 1 minus m by more than copy_flip_margin. Evaluated without dropout. Needs upgrade_flip_mode synthetic (shares its card sampling)
    'copy_flip_weight': 0.0,
    'copy_flip_margin': 0.05,
    'copy_flip_synth_rows': 32,
    'copy_flip_every': 1,
    'copy_caps_path': 'ui/server/data/copy_caps.json',

    # Marginal cap for every capped card of copy_caps.json (the cards whose counts above the cap have little data): cap_marginal_weight > 0 adds, on every
    # cap_marginal_every th batch (weight times that number), a hinge on the logit change of every head from adding a copy beyond the card's cap (m = cap + 0..2 copies held,
    # plain copy added), so a copy above the cap is worth nothing more than cap_marginal_margin logit unless the data pushes it there. Evaluated without dropout
    'cap_marginal_weight': 0.0,
    'cap_marginal_margin': 0.1,
    'cap_marginal_rows': 32,
    'cap_marginal_every': 1,

    # Hard caps on the copies of a card the network sees (item 21, option C): hard_cap_cards = cards whose second copy has no effect at all (cap 1 copy and 1 upgraded
    # copy), hard_cap_all = every card of copy_caps.json capped at the number of copies (and upgraded copies) its training data supports. The cap is applied inside the
    # network after the upgraded copies are added onto their plain column, so the effect of a copy above the cap is exactly zero everywhere the model is used
    'hard_cap_cards': [],
    'hard_cap_all': False,

    # Weight averaging: with ema_decay > 0 a moving average of the weights is kept (updated every step) and evaluated and saved next to the raw model every epoch
    # (columns ema_ft_*, files <stage>_epoch_<n>_ema.pth). The raw model stays the one sent to production unless ema_production is true
    'ema_decay': 0.0,
    'ema_production': False,

    # How the flip is aimed at rare upgrade states (needs upgrade_flip_weight > 0). synthetic is the default since 2026-11-04 (cumulative encoding, flip weight 1,
    # synthetic mode: no negative upgrade effects left on any card, see outstanding_experiments.md item 11). rows = the flipped card is any upgraded card of a random row (the old default,
    # common cards dominate). inv_freq = rows and cards are drawn with probability inversely proportional to how many finetuning training rows hold that upgraded
    # card. synthetic = rows as above plus upgrade_flip_synth_rows extra tests per batch: a real deck gets a copy of a random card (same character or colorless,
    # every card equally likely) added as the plain card and as the upgraded card, and the upgraded copy should not score lower
    'upgrade_flip_mode': 'synthetic',
    'upgrade_flip_synth_rows': 32,
    # The flip penalty is added on every upgrade_flip_every th batch only, with its weight multiplied by that number so its average strength is unchanged (it costs
    # about 2.8x the time of a plain step)
    'upgrade_flip_every': 1,

    # Regularization: l2 is the optimizer weight decay, l1 is a penalty on the absolute value of the weights added to the loss
    'l1': 0.0,
    'l2': 0.0,

    # Optimization
    'optimizer': 'sgd', # sgd or adam
    'lr': 1e-2,
    'momentum': 0.0, # sgd only
    'batch_size': 64,

    # Learning rate over each stage: constant, cosine or linear decay from lr down to lr * lr_final_factor
    'lr_schedule': 'constant',
    'lr_final_factor': 0.01,

    # Linear warmup over this share of each stage (0 = none), from lr * lr_final_factor
    'warmup_fraction': 0.0,

    # Start from the weights of a saved TorchScript model (same n_hidden / hidden_width), e.g. a pre training checkpoint to compare finetuning settings
    'init_from': None,

    # Weight of each head (HEAD_NAMES order) in the loss, which is the weighted average of the heads' mean log losses over their labelled rows. 0 turns a head off
    'head_weights': [1.0, 1.0, 1.0, 1.0, 1.0],

    # Optional head weights for individual stages, e.g. {"pre_training_beta": [0, 0, 1, 0, 0]} pretrains on beating the first act 3 boss only. Stages not listed use head_weights
    'stage_head_weights': {},

    # Which data sets to train on in order, and for how many epochs each. Set stages=finetuning to see if pre training helps
    'stages': ['pre_training_alpha', 'pre_training_beta', 'finetuning'],
    'epochs': {'pre_training_alpha': 8, 'pre_training_beta': 20, 'finetuning': 20},

    # Finetuning epoch that goes to production is the best one on this finetuning test metric
    'select_metric': 'log_loss', # log_loss, brier, ece (lower is better) or auc, avg_precision, lift_top_decile (higher is better)

    # Rows used for evaluation each epoch (fixed random subsets of the test and train files)
    'eval_rows': 500000,
    'ft_eval_rows': 2000000,
    'train_eval_rows': 200000,

    # Caps the rows seen per epoch (a fresh random subset each epoch), for quick architecture trials. null = the whole file
    'max_train_rows': None,
    # Batches read ahead by a background thread (0 = read in the training loop). The batches and their order are the same, only the disk read overlaps the gpu step
    'resume_epoch': 0, # 2026-11-09: epochs of a single finetuning stage run already saved in the run folder, training continues from there (weights, weight average, optimizer state if saved, metrics)
    'stop_epoch': 0, # exit cleanly after this many epochs so a driver can restart the process (the process grows about 50 MB a minute in its small allocations), 0 = run to the end
    'mps_flush_every': 0, # 2026-11-09: steps between gc.collect() and torch.mps.empty_cache(), 0 = never (memory growth check)
    'prefetch_batches': 0, # 2026-11-05 benchmark: no speedup at 8 (the read is not the bottleneck), results bit-identical

    'baselines': True,
    'reuse_baselines': False, # 2026-11-11: load baselines.json from the run folder when it exists even on a fresh start (the baselines step peaks at about 12 GB), copied there from an earlier run on the same data
    'save_production': True,

    # False when several runs go at once (the experiments file is not safe to append to in parallel)
    'log_experiment': True,
}

LOWER_IS_BETTER = {'log_loss', 'brier', 'ece'}

class BinDataset(Dataset):
    # Rows are fixed width int8 (features then one label per head) written by process_data.py, no header, so the file is memory mapped
    # The OS pages rows in as they are asked for, so shuffling works on files far larger than RAM
    def __init__(self, file_path):
        self.data = np.memmap(file_path, dtype = np.int8, mode = 'r').reshape(-1, N_COLS)
        self.keep = None # row numbers trained on, None = every row (see min_ascension)
        pool_path = os.path.splitext(file_path)[0] + '.pool' # one byte per row, 1 = row of an all floor run (see epoch_floor_rate), written by process_data.py ALL_FLOORS_A20=1
        self.pool = np.memmap(pool_path, dtype = np.int8, mode = 'r') if os.path.exists(pool_path) else None
        if self.pool is not None and len(self.pool) != len(self.data):
            raise SystemExit(f'{pool_path} has {len(self.pool)} rows, {file_path} has {len(self.data)}')

    def keep_min_ascension(self, min_ascension):
        # Trains on the rows of runs at this ascension or above only (the ascension column of the data folder)
        self.keep = np.concatenate([i + np.flatnonzero(np.asarray(self.data[i:i + 2000000, ASC_COL]) >= min_ascension) for i in range(0, len(self.data), 2000000)])

    def __len__(self):
        return self.data.shape[0]

    def epoch_rows(self, rate, rng, chunk = 4000000):
        '''Row numbers (sorted) for one epoch: every unflagged row, a fresh Bernoulli(rate) sample of the flagged ones, within the min_ascension rows if that is set.'''
        allowed = None
        if self.keep is not None:
            allowed = np.zeros(len(self), bool)
            allowed[self.keep] = True
        out = []
        for lo in range(0, len(self), chunk):
            pooled = np.asarray(self.pool[lo:lo + chunk]) > 0
            take = ~pooled | (rng.random(len(pooled)) < rate)
            if allowed is not None:
                take &= allowed[lo:lo + chunk]
            out.append(lo + np.flatnonzero(take))
        return np.concatenate(out)

    def take(self, idx):
        # idx should be sorted, which keeps the reads close to sequential
        rows = torch.from_numpy(np.asarray(self.data[idx]))
        return rows[:, INPUT_COLS], rows[:, -N_HEADS:]

class EvalSet:
    # A fixed random subset of a data set, labels and segment columns are read once and the features are read at eval time
    def __init__(self, dataset, max_rows, seed):
        rng = np.random.default_rng(seed)
        n = len(dataset)
        self.dataset = dataset
        self.idx = np.sort(rng.choice(n, min(n, max_rows), replace = False))

        meta = np.asarray(dataset.data[self.idx][:, [FLOOR_COL] + CHARACTER_COLS + list(range(N_COLS - N_HEADS, N_COLS))])
        self.floor = meta[:, 0].astype(np.int16)
        self.character = meta[:, 1:5].argmax(axis = 1)
        self.labels = meta[:, 5:].astype(np.int8) # every head's label, -1 where the row is past that milestone
        self.y = self.labels[:, HEART] # Heart kill, what all the metrics are about

# Define model. Output is one probability per head (HEAD_NAMES order), the Heart kill is the last
class NeuralNetwork(nn.Module):
    def __init__(self, n_hidden = 4, hidden_width = N_FEATURES, dropout = 0.5):
        super().__init__()
        self.flatten = nn.Flatten()

        layers = []
        self.register_buffer('input_scale', torch.tensor(INPUT_SCALE))
        width_in = len(INPUT_SCALE)
        for _ in range(n_hidden):
            layers += [nn.Linear(width_in, hidden_width), nn.ReLU(), nn.Dropout(dropout)]
            width_in = hidden_width

        layers += [nn.Linear(width_in, N_HEADS), nn.Sigmoid()]
        self.linear_relu_stack = nn.Sequential(*layers)

    def forward(self, x):
        x = self.flatten(x) * self.input_scale
        logits = self.linear_relu_stack(x)
        return logits

class CumulativeUpgradeNetwork(NeuralNetwork):
    # Same network, but each upgraded copy is also counted in its plain column before the first layer (base_idx[i] is the plain column of upgraded column up_idx[i])
    def __init__(self, base_idx, up_idx, n_hidden = 4, hidden_width = N_FEATURES, dropout = 0.5):
        super().__init__(n_hidden, hidden_width, dropout)
        self.register_buffer('base_idx', torch.tensor(base_idx, dtype = torch.long))
        self.register_buffer('up_idx', torch.tensor(up_idx, dtype = torch.long))
        # Most copies of a card (plain column: total copies, upgraded column: upgraded copies) the network sees, a hard cap, 1e9 = none (set_hard_caps)
        self.register_buffer('input_cap', torch.full((len(INPUT_SCALE),), 1e9))

    def forward(self, x):
        x = self.flatten(x)
        x = torch.minimum(x.index_add(1, self.base_idx, x.index_select(1, self.up_idx)), self.input_cap) * self.input_scale
        return self.linear_relu_stack(x)

class FMStack(nn.Module):
    # linear term + floor bias + low rank pairwise term. Called like the Sequential of the MLP: stack(x) is the probability, stack[:-1](x) the logits
    def __init__(self, n_in, rank, floor_col = None, mlp_width = 0, mlp_depth = 2, mlp_dropout = 0.3):
        super().__init__()
        self.has_mlp = mlp_width > 0
        if self.has_mlp:
            layers, w = [], n_in
            for _ in range(mlp_depth):
                layers += [nn.Linear(w, mlp_width), nn.ReLU(), nn.Dropout(mlp_dropout)]
                w = mlp_width
            layers.append(nn.Linear(w, N_HEADS))
            nn.init.zeros_(layers[-1].weight); nn.init.zeros_(layers[-1].bias)
            self.mlp = nn.Sequential(*layers)
        self.linear = nn.Linear(n_in, N_HEADS)
        self.V = nn.Parameter(torch.randn(n_in, rank) * 0.1)
        self.lam = nn.Parameter(torch.randn(N_HEADS, rank) * 0.1)
        self.floor_bias = nn.Embedding(128, N_HEADS)
        nn.init.zeros_(self.floor_bias.weight)
        self.floor_col = FLOOR_COL if floor_col is None else floor_col

    def logits(self, x):
        xv = x @ self.V
        pair = 0.5 * ((xv * xv - (x * x) @ (self.V * self.V)) @ self.lam.t())
        floor = torch.clamp(x[:, self.floor_col].round().long(), 0, 127)
        out = self.linear(x) + pair + self.floor_bias(floor)
        if self.has_mlp:
            out = out + self.mlp(x)
        return out

    def forward(self, x):
        return torch.sigmoid(self.logits(x))

    @torch.jit.unused
    def __getitem__(self, i):
        return self.logits

class FMNetwork(CumulativeUpgradeNetwork):
    def __init__(self, base_idx, up_idx, rank = 32, mlp_width = 0, mlp_depth = 2, mlp_dropout = 0.3):
        super().__init__(base_idx, up_idx, 1, 1, 0.0)
        self.linear_relu_stack = FMStack(len(INPUT_SCALE), rank, None, mlp_width, mlp_depth, mlp_dropout)

class SetBlock(nn.Module):
    def __init__(self, d, heads, dropout):
        super().__init__()
        self.heads = heads
        self.ln1 = nn.LayerNorm(d); self.ln2 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d); self.proj = nn.Linear(d, d)
        self.ff = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.drop = nn.Dropout(dropout)

    def forward(self, h, bias):
        b, n, d = h.shape
        q, k, v = self.qkv(self.ln1(h)).reshape(b, n, 3, self.heads, d // self.heads).permute(2, 0, 3, 1, 4).unbind(0)
        att = torch.softmax((q @ k.transpose(-1, -2)) * (float(d // self.heads) ** -0.5) + bias, dim = -1)
        h = h + self.drop(self.proj((att @ v).transpose(1, 2).reshape(b, n, d)))
        return h + self.drop(self.ff(self.ln2(h)))

class SetStack(nn.Module):
    # Called like the FM stack: stack(x) is the probability, stack[:-1](x) the logits
    def __init__(self, n_in, d = 64, layers = 2, heads = 4, dropout = 0.1, max_tokens = 72, floor_col = None, size_feature = False):
        super().__init__()
        self.size_feature = size_feature
        self.n_items = N_FEATURES - 5 # cards and relics, then floor and the four characters
        self.k = max_tokens
        self.floor_col = FLOOR_COL if floor_col is None else floor_col
        self.item = nn.Embedding(self.n_items, d); self.count = nn.Embedding(10, d)
        nn.init.normal_(self.item.weight, std = 0.1); nn.init.normal_(self.count.weight, std = 0.1)
        self.ctx = nn.Linear(n_in - self.n_items - 1, d) # characters and the extras, the floor col has its own embedding
        self.floor_emb = nn.Embedding(128, d); nn.init.normal_(self.floor_emb.weight, std = 0.1)
        self.phi = nn.Sequential(nn.Linear(d, 2 * d), nn.GELU(), nn.Linear(2 * d, d))
        self.blocks = nn.ModuleList([SetBlock(d, heads, dropout) for _ in range(layers)])
        self.ln = nn.LayerNorm(d)
        self.read = nn.Sequential(nn.Linear(2 * d + (2 if size_feature else 0), 2 * d), nn.GELU(), nn.Dropout(dropout), nn.Linear(2 * d, N_HEADS))
        nn.init.zeros_(self.read[-1].weight); nn.init.zeros_(self.read[-1].bias)
        self.linear = nn.Linear(n_in, N_HEADS)
        self.floor_bias = nn.Embedding(128, N_HEADS); nn.init.zeros_(self.floor_bias.weight)

    def logits(self, x):
        outs = [] # evaluation passes huge batches and attention memory grows with the batch
        for c in x.split(2048):
            outs.append(self.chunk_logits(c))
        return torch.cat(outs, 0)

    def chunk_logits(self, x):
        items = x[:, :self.n_items]
        val, idx = torch.topk((items > 0).to(x.dtype), self.k, dim = 1)
        cnt = torch.clamp(items.gather(1, idx).round().long(), 0, 9)
        valid = val > 0
        floor = torch.clamp(x[:, self.floor_col].round().long(), 0, 127)
        rest = torch.cat([x[:, self.n_items + 1:], ], 1)
        c = (self.ctx(rest) + self.floor_emb(floor)).unsqueeze(1)
        t = self.phi(self.item(idx) + self.count(cnt))
        h = torch.cat([c, t], 1)
        ok = torch.cat([torch.ones_like(valid[:, :1]), valid], 1)
        bias = ((~ok).to(x.dtype) * -1e4).unsqueeze(1).unsqueeze(1)
        for blk in self.blocks:
            h = blk(h, bias)
        h = self.ln(h)
        w = ok.to(x.dtype)[:, 1:].unsqueeze(-1)
        pooled = (h[:, 1:] * w).sum(1) / torch.clamp(w.sum(1), min = 1.0)
        r = torch.cat([h[:, 0], pooled], 1)
        if self.size_feature:
            n = w.sum(1)
            r = torch.cat([r, n / 20.0, torch.log1p(n) / 3.0], 1)
        out = self.linear(x) + self.floor_bias(floor) + self.read(r)
        return out

    def forward(self, x):
        return torch.sigmoid(self.logits(x))

    @torch.jit.unused
    def __getitem__(self, i):
        return self.logits

class SetNetwork(CumulativeUpgradeNetwork):
    def __init__(self, base_idx, up_idx, d = 64, layers = 2, heads = 4, dropout = 0.1, max_tokens = 72, size_feature = False):
        super().__init__(base_idx, up_idx, 1, 1, 0.0)
        self.linear_relu_stack = SetStack(len(INPUT_SCALE), d, layers, heads, dropout, max_tokens, None, size_feature)

    @torch.jit.export
    def raw_logits(self, x):
        # logits from the raw (unscaled, un-accumulated) input, for the UI engine
        x = torch.minimum(x.index_add(1, self.base_idx, x.index_select(1, self.up_idx)), self.input_cap) * self.input_scale
        return self.linear_relu_stack.logits(x)

FLIP_INFO = {} # set in main for the inv_freq and synthetic modes: 'inv' = 1 / training rows holding each upgraded column, 'allowed' = card may be added to a character's deck

def upgrade_flip_stats(dataset, model, device, chunk = 500000):
    # Finetuning training rows holding each upgraded column, and which characters have the card in their decks (a card used by under a tenth of the share of the
    # character that uses it most belongs to the other one; cards nobody uses much are allowed for all)
    up, base = model.up_idx.cpu().numpy(), model.base_idx.cpu().numpy()
    rows_with = np.zeros(len(up))
    by_char = np.zeros((4, len(up)))
    char_rows = np.zeros(4)
    for lo in range(0, len(dataset), chunk):
        block = np.asarray(dataset.data[lo:lo + chunk])
        held = (block[:, up] > 0) | (block[:, base] > 0)
        rows_with += (block[:, up] > 0).sum(0)
        chars = block[:, CHARACTER_COLS].argmax(1)
        for c in range(4):
            by_char[c] += held[chars == c].sum(0)
            char_rows[c] += (chars == c).sum()
    share = by_char / np.maximum(char_rows[:, None], 1)
    allowed = (share >= 0.1 * share.max(0, keepdims = True)) | (share.max(0, keepdims = True) < 0.001)
    return {'inv': torch.tensor(1 / np.maximum(rows_with, 1), dtype = torch.float32, device = device),
            'allowed': torch.tensor(allowed.T, dtype = torch.float32, device = device), 'rows_with': rows_with}

def upgrade_flip_penalty(model, X, n_rows, margin, mode = 'rows', n_synth = 0):
    # Rows with an upgraded card get one random upgraded copy turned back into a plain one (card total unchanged, so the cumulative model sees one fewer upgrade).
    # The logit of every head should not go up when that happens, the hinge is the average amount it does
    has_upgrade = X[:, model.up_idx] > 0
    rows = has_upgrade.any(1).nonzero().squeeze(1)
    if len(rows) == 0:
        return X.new_zeros((), dtype = torch.float32)

    if mode == 'rows' or mode == 'synthetic':
        rows = rows[torch.randperm(len(rows), device = X.device)[:n_rows]]
        pick = (torch.rand(len(rows), len(model.up_idx), device = X.device) * has_upgrade[rows]).argmax(1)
    else:
        # Rows are drawn by the summed rarity of their upgraded cards, then the card within the row by rarity
        w = has_upgrade[rows].float() * FLIP_INFO['inv']
        rows_i = torch.multinomial(w.sum(1), min(n_rows, len(rows)), replacement = False)
        rows, w = rows[rows_i], w[rows_i]
        pick = torch.multinomial(w, 1).squeeze(1)
    upgraded = X[rows].float()
    plain = upgraded.clone()
    r = torch.arange(len(rows), device = X.device)
    plain[r, model.up_idx[pick]] -= 1
    plain[r, model.base_idx[pick]] += 1

    # Dropout off for both passes, the way the model is used and measured
    was_training = model.training
    model.eval()
    x = torch.cat([upgraded, plain])
    x = torch.minimum(x.index_add(1, model.base_idx, x.index_select(1, model.up_idx)), model.input_cap) * model.input_scale
    logits = model.linear_relu_stack[:-1](x)
    model.train(was_training)

    gain = logits[len(rows):] - logits[:len(rows)] # plain minus upgraded
    penalty = torch.relu(gain - margin).mean()

    if mode == 'synthetic' and n_synth > 0:
        penalty = penalty + synthetic_add_penalty(model, X, n_synth, margin)
    return penalty

def synthetic_add_penalty(model, X, n_rows, margin):
    # A copy of a random upgradable card added to real decks, as the plain card or as the upgraded one: the upgraded copy should not lower the logit of any head
    r = torch.randperm(len(X), device = X.device)[:n_rows]
    deck = X[r].float()
    chars = deck[:, CHARACTER_COLS].argmax(1)
    card = torch.multinomial(FLIP_INFO['allowed'][:, chars].T, 1).squeeze(1)
    plain, up = deck.clone(), deck.clone()
    k = torch.arange(len(r), device = X.device)
    plain[k, model.base_idx[card]] += 1
    up[k, model.up_idx[card]] += 1

    was_training = model.training
    model.eval()
    x = torch.cat([plain, up])
    x = torch.minimum(x.index_add(1, model.base_idx, x.index_select(1, model.up_idx)), model.input_cap) * model.input_scale
    logits = model.linear_relu_stack[:-1](x)
    model.train(was_training)
    return torch.relu(logits[:len(r)] - logits[len(r):] - margin).mean()

def copy_flip_penalty(model, X, n_rows, margin):
    # Second difference of the logits in the number of plain copies of a card, from the card's supported count on: it should not grow (diminishing returns)
    r = torch.randperm(len(X), device = X.device)[:n_rows]
    deck = X[r].float()
    chars = deck[:, CHARACTER_COLS].argmax(1)
    card = torch.multinomial((FLIP_INFO['allowed'] * FLIP_INFO['capped'][:, None])[:, chars].T, 1).squeeze(1)
    k = torch.arange(len(r), device = X.device)
    held = deck[k, model.base_idx[card]] + deck[k, model.up_idx[card]]
    m = torch.maximum(FLIP_INFO['cap'][card] - 1 + torch.randint(0, 4, (len(r),), device = X.device), held)
    xs = []
    for j in range(3):
        d = deck.clone()
        d[k, model.base_idx[card]] += m - held + j
        xs.append(d)
    was_training = model.training
    model.eval()
    x = torch.cat(xs)
    x = torch.minimum(x.index_add(1, model.base_idx, x.index_select(1, model.up_idx)), model.input_cap) * model.input_scale
    logits = model.linear_relu_stack[:-1](x)
    model.train(was_training)
    f0, f1, f2 = logits[:len(r)], logits[len(r):2 * len(r)], logits[2 * len(r):]
    return torch.relu((f2 - f1) - (f1 - f0) - margin).mean()

def cap_marginal_penalty(model, X, n_rows, margin):
    # One more plain copy of a random capped card, on decks already holding at least its cap: the logit of every head should go up by at most the margin
    r = torch.randperm(len(X), device = X.device)[:n_rows]
    deck = X[r].float()
    chars = deck[:, CHARACTER_COLS].argmax(1)
    card = torch.multinomial((FLIP_INFO['allowed'] * FLIP_INFO['capped'][:, None])[:, chars].T, 1).squeeze(1)
    k = torch.arange(len(r), device = X.device)
    held = deck[k, model.base_idx[card]] + deck[k, model.up_idx[card]]
    m = torch.maximum(FLIP_INFO['cap'][card] + torch.randint(0, 3, (len(r),), device = X.device), held)
    at, more = deck.clone(), deck.clone()
    at[k, model.base_idx[card]] += m - held
    more[k, model.base_idx[card]] += m - held + 1

    was_training = model.training
    model.eval()
    x = torch.cat([at, more])
    x = torch.minimum(x.index_add(1, model.base_idx, x.index_select(1, model.up_idx)), model.input_cap) * model.input_scale
    logits = model.linear_relu_stack[:-1](x)
    model.train(was_training)
    return torch.relu(logits[len(r):] - logits[:len(r)] - margin).mean()

def set_hard_caps(model, project_dir, config):
    # Fills model.input_cap from hard_cap_all (copy_caps.json: [max copies, max upgraded copies]) and hard_cap_cards (1, 1), cards given by column name
    with open(f'{project_dir}/data/master_lists/master_card_list.txt') as f:
        names = [line.strip() for line in f]
    caps = {}
    if config['hard_cap_all']:
        caps.update({k: tuple(v) for k, v in json.load(open(f"{project_dir}/{config['copy_caps_path']}"))['caps'].items()})
    caps.update({k: (1, 1) for k in config['hard_cap_cards']})
    base, up = model.base_idx.cpu().numpy(), model.up_idx.cpu().numpy()
    column = {names[b]: (b, u) for b, u in zip(base, up)}
    missing = [k for k in config['hard_cap_cards'] if k not in column]
    if missing:
        raise SystemExit(f'hard_cap_cards not upgradable cards of the model: {missing}')
    cap = model.input_cap.clone()
    for k, (n_total, n_up) in caps.items():
        if k in column:
            cap[column[k][0]], cap[column[k][1]] = float(n_total), float(n_up)
    model.input_cap.copy_(cap)
    return int((cap < 1e8).sum()) // 2

def copy_flip_info(model, project_dir, caps_path, device):
    # Supported copies of each upgradable card (index as model.base_idx) and whether it is capped at all (the cards of copy_caps.json)
    with open(f'{project_dir}/data/master_lists/master_card_list.txt') as f:
        names = [line.strip() for line in f]
    caps = json.load(open(f'{project_dir}/{caps_path}'))['caps']
    base = model.base_idx.cpu().numpy()
    cap = np.array([caps[names[b]][0] if names[b] in caps else 8 for b in base], dtype = np.float32)
    capped = np.array([names[b] in caps for b in base], dtype = np.float32)
    return {'cap': torch.tensor(cap, device = device), 'capped': torch.tensor(capped, device = device)}

def upgrade_column_pairs(project_dir):
    # (plain column, upgraded column) of every card with a card_u column. Searing Blow is left out, its columns are cumulative already
    with open(f'{project_dir}/data/master_lists/master_card_list.txt') as f:
        cards = [line.strip() for line in f]
    with open(f'{project_dir}/data/master_lists/master_relic_list.txt') as f:
        names = cards + [line.strip() for line in f]

    index = {name: i for i, name in enumerate(names)}
    pairs = [(index[name[:-2]], i) for i, name in enumerate(names) if name.endswith('_u') and not name.startswith('searingblow') and name[:-2] in index]
    return [b for b, _ in pairs], [u for _, u in pairs]

############### METRICS ##############

def calibration_bins(y, p, n_bins = 10):
    # Equal frequency bins of predictions: mean predicted vs actual win rate
    order = np.argsort(p)
    rows = []
    for b, chunk in enumerate(np.array_split(order, n_bins)):
        rows.append({'bin': b, 'n': len(chunk), 'mean_pred': p[chunk].mean(), 'actual': y[chunk].mean()})
    return rows

def compute_metrics(y, p, base_rate = None):
    # base_rate = win rate of the training data, gives the log loss of always predicting the base rate to measure skill against
    p = np.clip(p.astype(np.float64), 1e-7, 1 - 1e-7)
    out = {'n': len(y), 'win_rate': y.mean(), 'mean_pred': p.mean(), 'pred_std': p.std()}

    out['log_loss'] = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    out['brier'] = float(np.mean((p - y) ** 2))

    bins = calibration_bins(y, p)
    out['ece'] = float(sum(b['n'] * abs(b['mean_pred'] - b['actual']) for b in bins) / len(y))

    if base_rate is not None:
        const_loss = -(y.mean() * np.log(base_rate) + (1 - y.mean()) * np.log(1 - base_rate))
        out['log_loss_skill'] = float(1 - out['log_loss'] / const_loss)

    out['acc_at_0.5'] = float(((p > 0.5) == y).mean())

    # Precision, recall and F1 at the standard 0.5 threshold (not a tuned one)
    tp = float(((p > 0.5) & (y == 1)).sum())
    out['precision_at_0.5'] = tp / max(float((p > 0.5).sum()), 1)
    out['recall_at_0.5'] = tp / max(float((y == 1).sum()), 1)
    out['f1_at_0.5'] = 2 * out['precision_at_0.5'] * out['recall_at_0.5'] / max(out['precision_at_0.5'] + out['recall_at_0.5'], 1e-12)

    if 0 < y.sum() < len(y):
        out['auc'] = float(roc_auc_score(y, p))
        out['avg_precision'] = float(average_precision_score(y, p))

        precision, recall, thresholds = precision_recall_curve(y, p)
        f1 = 2 * precision[:-1] * recall[:-1] / np.maximum(precision[:-1] + recall[:-1], 1e-12)
        out['best_f1'] = float(f1.max())
        out['best_f1_threshold'] = float(thresholds[f1.argmax()])

        # Share of all wins found in the top 10% of predictions, 1 = random, 10 = perfect for a 10% win rate
        top = np.argsort(-p)[:max(1, len(p) // 10)]
        out['lift_top_decile'] = float(y[top].sum() / y.sum() / 0.1)
    else:
        for k in ['auc', 'avg_precision', 'best_f1', 'best_f1_threshold', 'lift_top_decile']:
            out[k] = np.nan

    return out, bins

@torch.no_grad()
def predict(model, dataset, idx, device, chunk = 65536):
    # Probabilities of every head, shape rows x N_HEADS
    model.eval()
    preds = []
    for i in range(0, len(idx), chunk):
        X, _ = dataset.take(idx[i:i + chunk])
        preds.append(model(X.float().to(device)).cpu().numpy())
    return np.concatenate(preds)

def head_metrics(eval_set, p_all, prefix):
    # Log loss and AUC of the milestone heads on the rows still ahead of the milestone (Heart is reported by the main metrics)
    out = {}
    for h, name in enumerate(HEAD_NAMES[:HEART]):
        valid = eval_set.labels[:, h] >= 0
        if not valid.any():
            out[f'{prefix}{name}_log_loss'] = out[f'{prefix}{name}_auc'] = np.nan
            continue

        y, p = eval_set.labels[valid, h], np.clip(p_all[valid, h].astype(np.float64), 1e-7, 1 - 1e-7)
        out[f'{prefix}{name}_log_loss'] = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
        out[f'{prefix}{name}_auc'] = float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else np.nan
    return out

def segment_masks(eval_set):
    masks = {'all': np.ones(len(eval_set.y), dtype = bool)}
    for i, name in enumerate(CHARACTERS):
        masks[f'char_{name}'] = eval_set.character == i
    for name, low, high in FLOOR_BUCKETS:
        masks[name] = (eval_set.floor >= low) & (eval_set.floor <= high)
    return masks

############### BASELINES ##############

def read_rows(dataset, n_rows, seed):
    rng = np.random.default_rng(seed)
    idx = np.sort(rng.choice(len(dataset), min(len(dataset), n_rows), replace = False))
    return np.asarray(dataset.data[idx])

def run_baselines(ft_train, ft_eval, base_rate, out_dir):
    # Simple models scored on the same rows as the network. If the network can't beat these it is not learning much about decks
    results = {}
    y = ft_eval.y

    results['constant_base_rate'], _ = compute_metrics(y, np.full(len(y), base_rate), base_rate)

    # Win rate by character and floor range only, no deck information at all
    train_rows = read_rows(ft_train, 1000000, 1)
    def segment_ids(floor, character):
        bucket = np.digitize(floor, [11, 26, 41])
        return character * 4 + bucket

    train_ids = segment_ids(train_rows[:, FLOOR_COL], train_rows[:, CHARACTER_COLS].argmax(axis = 1))
    rate_by_segment = np.array([train_rows[train_ids == s, -1].mean() if (train_ids == s).any() else base_rate for s in range(16)])
    results['character_floor_lookup'], _ = compute_metrics(y, rate_by_segment[segment_ids(ft_eval.floor, ft_eval.character)], base_rate)

    # Logistic regression on the full feature set (floor scaled so it is on a similar scale to card counts)
    fit_rows = train_rows[:500000]
    def features(rows):
        X = rows[:, :N_FEATURES].astype(np.float32)
        X[:, FLOOR_COL] /= 50
        return X

    start = time()
    log_reg = LogisticRegression(max_iter = 300)
    log_reg.fit(features(fit_rows), fit_rows[:, -1])

    X_eval = np.concatenate([features(np.asarray(ft_eval.dataset.data[ft_eval.idx[i:i + 200000]])) for i in range(0, len(ft_eval.idx), 200000)])
    results['logistic_regression'], _ = compute_metrics(y, log_reg.predict_proba(X_eval)[:, 1], base_rate)
    results['logistic_regression']['fit_seconds'] = time() - start

    with open(f'{out_dir}/baselines.json', 'w') as f:
        json.dump(results, f, indent = 2, default = float)

    for name, m in results.items():
        print(f'baseline {name}: log_loss {m["log_loss"]:.4f}, auc {m["auc"]:.4f}, avg_precision {m["avg_precision"]:.4f}')

    return results

############### TRAINING ##############

def lr_at(config, progress):
    # progress = share of the stage's training completed, 0 to 1
    floor = config['lr_final_factor']
    if config['lr_schedule'] == 'cosine':
        scale = floor + (1 - floor) * 0.5 * (1 + np.cos(np.pi * progress))
    elif config['lr_schedule'] == 'linear':
        scale = 1 - (1 - floor) * progress
    else:
        scale = 1.0
    if config['warmup_fraction'] > 0 and progress < config['warmup_fraction']:
        scale *= max(progress / config['warmup_fraction'], floor)
    return config['lr'] * scale

def read_batches(dataset, perm, batch_size, prefetch):
    # Yields (start index, features, labels) of consecutive batches of perm. With prefetch > 0 a thread reads up to that many batches ahead
    # Sorting inside a batch doesn't change the batch but keeps the disk reads closer together
    starts = range(0, len(perm), batch_size)
    if prefetch <= 0:
        for i in starts:
            yield (i, *dataset.take(np.sort(perm[i:i + batch_size])))
        return
    q = queue.Queue(maxsize = prefetch)
    stop = threading.Event()
    def work():
        try:
            for i in starts:
                if stop.is_set():
                    return
                q.put((i, *dataset.take(np.sort(perm[i:i + batch_size]))))
            q.put(None)
        except BaseException as e: # hand the error to the training loop
            q.put(e)
    t = threading.Thread(target = work, daemon = True)
    t.start()
    try:
        while True:
            item = q.get()
            if item is None:
                break
            if isinstance(item, BaseException):
                raise item
            yield item
    finally:
        stop.set()
        while not q.empty(): # let a blocked put finish
            q.get_nowait()

def train_epoch(model, dataset, optimizer, loss_fn, config, device, rng, epoch, n_epochs, head_weights, ema = None):
    model.train()
    if config['epoch_floor_rate'] > 0 and dataset.pool is not None:
        perm = rng.permutation(dataset.epoch_rows(config['epoch_floor_rate'], rng))[:config['max_train_rows']]
    else:
        perm = (rng.permutation(len(dataset)) if dataset.keep is None else rng.permutation(dataset.keep))[:config['max_train_rows']]
    batch_size = config['batch_size']

    head_weights = torch.tensor(head_weights, dtype = torch.float32, device = device)
    head_bce_sum = torch.zeros(N_HEADS, device = device)
    head_rows = torch.zeros(N_HEADS, device = device)
    loss_sum = torch.zeros((), device = device)
    n_batches = 0
    grad_norms = []

    for i, X, y in read_batches(dataset, perm, batch_size, config['prefetch_batches']):
        if config['lr_schedule'] != 'constant' or config['warmup_fraction'] > 0:
            for group in optimizer.param_groups:
                group['lr'] = float(lr_at(config, (epoch + i / len(perm)) / n_epochs))

        X, y = X.to(device), y.to(device)

        if BOSS_INPUT_IDX and config['boss_dropout'] > 0:
            X = X.clone()
            for idx in BOSS_INPUT_IDX:
                keep = (torch.rand(len(X), device = device) >= config['boss_dropout']).to(X.dtype)
                X[:, idx] = X[:, idx] * keep[:, None]

        pred = model(X.float())

        # Log loss of each head over the rows with a label for it (-1 = already past the milestone), then the weighted average of the heads
        labelled = (y >= 0).float()
        bce = loss_fn(pred, y.clamp(min = 0).float()) * labelled
        if config['lower_asc_weight'] != 1 and ASC_INPUT_IDX is not None:
            row_w = torch.where(X[:, ASC_INPUT_IDX] < 20, config['lower_asc_weight'], 1.0)[:, None]
            head_mean = (bce * row_w).sum(0) / (labelled * row_w).sum(0).clamp(min = 1e-6)
        else:
            head_mean = bce.sum(0) / labelled.sum(0).clamp(min = 1)
        loss = (head_weights * head_mean).sum() / head_weights.sum()

        if config['l1'] > 0:
            loss = loss + config['l1'] * sum(p.abs().sum() for p in model.parameters() if p.dim() > 1)

        if config['upgrade_l2'] > 0:
            loss = loss + config['upgrade_l2'] * (model.linear_relu_stack[0].weight[:, model.up_idx] ** 2).sum()

        if config['upgrade_flip_weight'] > 0 and n_batches % config['upgrade_flip_every'] == 0:
            loss = loss + config['upgrade_flip_weight'] * config['upgrade_flip_every'] * upgrade_flip_penalty(model, X, config['upgrade_flip_rows'], config['upgrade_flip_margin'],
                                                                                   config['upgrade_flip_mode'], config['upgrade_flip_synth_rows'])

        if config['copy_flip_weight'] > 0 and n_batches % config['copy_flip_every'] == 0:
            loss = loss + config['copy_flip_weight'] * config['copy_flip_every'] * copy_flip_penalty(model, X, config['copy_flip_synth_rows'], config['copy_flip_margin'])

        if config['cap_marginal_weight'] > 0 and n_batches % config['cap_marginal_every'] == 0:
            loss = loss + config['cap_marginal_weight'] * config['cap_marginal_every'] * cap_marginal_penalty(model, X, config['cap_marginal_rows'], config['cap_marginal_margin'])

        loss.backward()

        # Gradient norm is sampled because reading it forces a sync with the gpu
        if n_batches % 200 == 0:
            grad_norms.append(float(torch.sqrt(sum((p.grad ** 2).sum() for p in model.parameters()))))

        optimizer.step()
        optimizer.zero_grad()

        if ema is not None:
            with torch.no_grad():
                torch._foreach_lerp_(list(ema.parameters()), [p.detach() for p in model.parameters()], 1 - config['ema_decay'])

        head_bce_sum += bce.detach().sum(0)
        head_rows += labelled.sum(0)
        loss_sum += loss.detach()
        n_batches += 1

        if config['mps_flush_every'] > 0 and n_batches % config['mps_flush_every'] == 0:
            gc.collect()
            torch.mps.empty_cache()

        if n_batches % 20000 == 0:
            print(f'  batch {n_batches}/{len(perm) // batch_size}, running loss {float(loss_sum) / n_batches:.5f}, heart {float(head_bce_sum[HEART] / head_rows[HEART]):.5f}')

    weight_norm = float(torch.sqrt(sum((p ** 2).sum() for p in model.parameters() if p.dim() > 1)))
    # train_loss_running is the Heart head's, comparable with single target runs. train_loss_total is what is optimized
    head_loss = (head_bce_sum / head_rows.clamp(min = 1)).cpu().numpy()
    return {'epoch_rows': len(perm), 'train_loss_running': float(head_loss[HEART]), 'train_loss_total': float(loss_sum) / n_batches,
            **{f'train_loss_{name}': float(head_loss[h]) for h, name in enumerate(HEAD_NAMES[:HEART])}, 'grad_norm_mean': float(np.mean(grad_norms)), 'weight_norm': weight_norm}

def parse_overrides(argv):
    config = json.loads(json.dumps(DEFAULT_CONFIG))

    if '--set' in argv:
        for item in argv[argv.index('--set') + 1:]:
            key, value = item.split('=', 1)
            if key not in config:
                raise SystemExit(f'Unknown setting {key}, options are {list(config)}')

            try:
                value = json.loads(value)
            except json.JSONDecodeError:
                pass

            # stages=finetuning or stages=pre_training_beta,finetuning
            if key == 'stages' and isinstance(value, str):
                value = value.split(',')

            config[key] = value

    return config

def git_commit(project_dir):
    try:
        return subprocess.check_output(['git', 'rev-parse', '--short', 'HEAD'], cwd = project_dir, text = True).strip()
    except Exception:
        return 'unknown'

def save_learning_curves(metrics, out_dir):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return

    fig, axes = plt.subplots(2, 2, figsize = (13, 8))
    panels = [('ft_log_loss', 'Finetuning test log loss'), ('ft_auc', 'Finetuning test AUC'),
              ('ft_avg_precision', 'Finetuning test average precision'), ('ft_ece', 'Finetuning test calibration error')]

    boundaries = metrics.groupby('stage')['global_epoch'].min().sort_values()

    for ax, (col, title) in zip(axes.flatten(), panels):
        ax.plot(metrics['global_epoch'], metrics[col], marker = 'o', markersize = 3, label = 'test')

        if col == 'ft_log_loss' and 'train_eval_log_loss' in metrics:
            ax.plot(metrics['global_epoch'], metrics['train_eval_log_loss'], marker = 'o', markersize = 3, label = 'train (current stage data)')
            ax.legend()

        for stage, start in boundaries.items():
            ax.axvline(start - 0.5, color = 'gray', linestyle = ':')
            ax.text(start, ax.get_ylim()[1], stage.replace('pre_training_', 'pre_'), fontsize = 7, va = 'top')

        ax.set_title(title)
        ax.set_xlabel('epoch')

    fig.tight_layout()
    fig.savefig(f'{out_dir}/learning_curves.png', dpi = 120)
    plt.close(fig)

############### RUN ##############

if __name__ == '__main__':

    project_dir = os.getcwd()
    config = parse_overrides(sys.argv[1:])
    version = config['model_version']
    set_layout(f"{project_dir}/data/{config['data_dir_name']}", config['extra_features'])

    for weights in [config['head_weights']] + list(config['stage_head_weights'].values()):
        if len(weights) != N_HEADS or min(weights) < 0 or sum(weights) <= 0:
            raise SystemExit(f'head weights need {N_HEADS} non negative weights (one per head in {HEAD_NAMES}), not all 0, not {weights}')

    # Makes directory for model training if it doesn't exist already
    out_dir = f'{project_dir}/model_objects/dev/{version}'
    os.makedirs(out_dir, exist_ok = True)

    resume = config['resume_epoch']
    if resume and (config['stages'] != ['finetuning'] or resume >= config['epochs']['finetuning']):
        raise SystemExit('resume_epoch needs a run with stages ["finetuning"] and fewer epochs completed than epochs')
    torch.manual_seed(config['seed'] + resume)
    rng = np.random.default_rng(config['seed'] + resume)

    # Where is training to take place?
    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if torch.backends.mps.is_available()
        else "cpu"
    )

    print(f'Using device: {device}')

    # Instantiate Model
    if config['upgrade_encoding'] == 'cumulative':
        base_idx, up_idx = upgrade_column_pairs(project_dir)
        print(f'Cumulative upgrade encoding: {len(up_idx)} upgraded columns added onto their plain columns')
        if config['architecture'] == 'set':
            model = SetNetwork(base_idx, up_idx, config['set_dim'], config['set_layers'], config['set_heads'], config['set_dropout'], config['set_max_tokens'], config['set_size'])
        elif config['architecture'] == 'fm':
            model = FMNetwork(base_idx, up_idx, config['fm_rank'], config['fm_mlp_width'], config['fm_mlp_depth'], config['fm_mlp_dropout'])
        else:
            model = CumulativeUpgradeNetwork(base_idx, up_idx, config['n_hidden'], config['hidden_width'], config['dropout'])
    elif config['upgrade_encoding'] == 'split':
        model = NeuralNetwork(config['n_hidden'], config['hidden_width'], config['dropout'])
    else:
        raise SystemExit(f"upgrade_encoding is split or cumulative, not {config['upgrade_encoding']}")
    if (config['upgrade_l2'] > 0 or config['upgrade_flip_weight'] > 0) and config['upgrade_encoding'] != 'cumulative':
        raise SystemExit('upgrade_l2 and upgrade_flip_weight need upgrade_encoding=cumulative')
    if config['init_from'] and not resume:
        saved = torch.jit.load(f"{project_dir}/{config['init_from']}", map_location = 'cpu').state_dict()
        state = model.state_dict()

        # A single target checkpoint has a one row output layer: it becomes the Heart head, the other heads start from the fresh initialisation
        for key, value in saved.items():
            if state[key].shape == value.shape:
                state[key] = value
            elif value.shape[0] == 1 and state[key].shape[1:] == value.shape[1:]:
                state[key][HEART] = value[0]
                print(f'  {key}: single target weights copied to the Heart head')
            else:
                raise SystemExit(f'init_from does not fit the model: {key} is {tuple(value.shape)}, expected {tuple(state[key].shape)}')

        model.load_state_dict(state)
        print(f"Initialised from {config['init_from']}")
    model = model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    print(f'Model has {n_params:,} parameters')

    # Setup optimization
    loss_fn = nn.BCELoss(reduction = 'none') # per head, averaged in train_epoch
    if config['optimizer'] == 'adam':
        optimizer = torch.optim.Adam(model.parameters(), lr = config['lr'], weight_decay = config['l2'])
    else:
        optimizer = torch.optim.SGD(model.parameters(), lr = config['lr'], momentum = config['momentum'], weight_decay = config['l2'])

    # Data and fixed evaluation subsets. Finetuning test is what every epoch is judged on, whichever stage is training
    data_dir = f"{project_dir}/data/{config['data_dir_name']}"
    ft_train = BinDataset(f'{data_dir}/finetuning/train/train.bin')
    ft_test = BinDataset(f'{data_dir}/finetuning/test/test.bin')
    if config['min_ascension'] > 0:
        if ASC_COL is None:
            raise SystemExit('min_ascension needs a data folder with the ascension column')
        ft_train.keep_min_ascension(config['min_ascension'])
        print(f"min_ascension {config['min_ascension']}: training on {len(ft_train.keep)} of {len(ft_train)} finetuning rows")
    ft_eval = EvalSet(ft_test, config['ft_eval_rows'], 100)

    ft_base_rate = float(read_rows(ft_train, 1000000, 2)[:, -1].mean())

    if config['upgrade_flip_every'] < 1:
        raise SystemExit('upgrade_flip_every is 1 or more')
    if config['upgrade_flip_mode'] not in ('rows', 'inv_freq', 'synthetic'):
        raise SystemExit(f"upgrade_flip_mode is rows, inv_freq or synthetic, not {config['upgrade_flip_mode']}")
    if config['upgrade_flip_mode'] != 'rows':
        if config['upgrade_flip_weight'] <= 0:
            raise SystemExit('upgrade_flip_mode needs upgrade_flip_weight > 0')
        FLIP_INFO.update(upgrade_flip_stats(ft_train, model, device))
        print(f"Flip statistics: {int((FLIP_INFO['rows_with'] < 1000).sum())} of {len(FLIP_INFO['rows_with'])} upgraded columns have under 1000 training rows")

    if config['copy_flip_weight'] > 0 or config['cap_marginal_weight'] > 0:
        if config['upgrade_flip_mode'] == 'rows' or config['upgrade_encoding'] != 'cumulative':
            raise SystemExit('copy_flip_weight and cap_marginal_weight need the cumulative encoding and upgrade_flip_mode synthetic or inv_freq')
        if config['copy_flip_every'] < 1 or config['cap_marginal_every'] < 1:
            raise SystemExit('copy_flip_every and cap_marginal_every are 1 or more')
        FLIP_INFO.update(copy_flip_info(model, project_dir, config['copy_caps_path'], device))
        print(f"Copy flip: {int(FLIP_INFO['capped'].sum())} capped cards, mean cap {float(FLIP_INFO['cap'][FLIP_INFO['capped'] > 0].mean()):.2f}")
    if config['hard_cap_all'] or config['hard_cap_cards']:
        if config['upgrade_encoding'] != 'cumulative':
            raise SystemExit('hard caps need upgrade_encoding=cumulative')
        print(f'Hard cap on {set_hard_caps(model, project_dir, config)} cards (hard_cap_all {config["hard_cap_all"]}, hard_cap_cards {config["hard_cap_cards"]})')
    if config['lower_asc_weight'] != 1 and ASC_INPUT_IDX is None:
        raise SystemExit('lower_asc_weight needs extra_features with asc')

    # The weight average is copied after the hard caps are set so it carries them (before 2026-11-09 it was copied first and ran uncapped)
    ema = None
    if config['ema_decay'] > 0:
        ema = copy.deepcopy(model)
        for p_ in ema.parameters():
            p_.requires_grad_(False)

    out_dir_resume = f'{out_dir}/finetuning_epoch_{resume - 1}'
    if resume:
        for net, path in [(model, f'{out_dir_resume}.pth')] + ([(ema, f'{out_dir_resume}_ema.pth')] if ema is not None else []):
            saved = torch.jit.load(path, map_location = 'cpu').state_dict()
            state = net.state_dict()
            state.update({k: v for k, v in saved.items() if k != 'input_cap'}) # the cap comes from this run's settings
            net.load_state_dict(state)
        if os.path.exists(f'{out_dir_resume}_opt.pt'):
            optimizer.load_state_dict(torch.load(f'{out_dir_resume}_opt.pt', map_location = 'cpu', weights_only = False))
            print(f'Resumed from epoch {resume} with the optimizer state')
        else:
            print(f'Resumed from epoch {resume}, no optimizer state saved: momentum starts empty')


    data_stats = {}
    for d in dict.fromkeys(config['stages'] + ['finetuning']):
        for split in ['train', 'test']:
            ds = BinDataset(f'{data_dir}/{d}/{split}/{split}.bin')
            sample = read_rows(ds, 200000, 3)
            labels = sample[:, -N_HEADS:]
            data_stats[f'{d}_{split}'] = {'rows': len(ds), 'win_rate': float(sample[:, -1].mean()),
                                          'positive_rate_by_head': {name: float(labels[labels[:, h] >= 0, h].mean()) if (labels[:, h] >= 0).any() else None for h, name in enumerate(HEAD_NAMES)},
                                          'share_past_milestone_by_head': {name: float((labels[:, h] < 0).mean()) for h, name in enumerate(HEAD_NAMES)}}

    with open(f'{out_dir}/config.json', 'w') as f:
        json.dump({'config': config, 'n_params': n_params, 'device': device, 'torch': torch.__version__, 'git_commit': git_commit(project_dir),
                   'started': time(), 'data': data_stats, 'ft_eval_rows': len(ft_eval.y)}, f, indent = 2)

    if (resume or config['reuse_baselines']) and os.path.exists(f'{out_dir}/baselines.json'):
        with open(f'{out_dir}/baselines.json') as f:
            baselines = json.load(f)
    else:
        baselines = run_baselines(ft_train, ft_eval, ft_base_rate, out_dir) if config['baselines'] else {}

    metric_rows = []
    segment_rows = []
    calibration_rows = []
    global_epoch = resume
    if resume:
        for rows, name in [(metric_rows, 'metrics'), (segment_rows, 'segments'), (calibration_rows, 'calibration')]:
            old = pd.read_csv(f'{out_dir}/{name}.csv')
            rows += old[old['epoch'] < resume].to_dict('records')
    run_start = time()

    for destination in config['stages']:
        print(f'Training on destination: {destination}')

        # Finetuning reuses the data set opened above, which carries the min_ascension row filter (a new BinDataset here would train on every row whatever min_ascension says)
        training_data = ft_train if destination == 'finetuning' else BinDataset(f'{data_dir}/{destination}/train/train.bin')
        testing_data = ft_test if destination == 'finetuning' else BinDataset(f'{data_dir}/{destination}/test/test.bin')

        train_eval = EvalSet(training_data, config['train_eval_rows'], 200)
        own_eval = ft_eval if destination == 'finetuning' else EvalSet(testing_data, config['eval_rows'], 300)
        own_base_rate = ft_base_rate if destination == 'finetuning' else float(read_rows(training_data, 500000, 4)[:, -1].mean())

        for t in range(resume, config['epochs'][destination]):
            print(f"{destination} epoch {t + 1}/{config['epochs'][destination]}\n-------------------------------")
            epoch_start = time()

            row = {'stage': destination, 'epoch': t, 'global_epoch': global_epoch}
            row.update(train_epoch(model, training_data, optimizer, loss_fn, config, device, rng, t, config['epochs'][destination],
                                   config['stage_head_weights'].get(destination, config['head_weights']), ema))
            row['epoch_seconds'] = time() - epoch_start
            row['rows_per_second'] = row['epoch_rows'] / row['epoch_seconds']

            # Same data the model trained on, in eval mode (no dropout): the gap to test shows over fitting
            m, _ = compute_metrics(train_eval.y, predict(model, training_data, train_eval.idx, device)[:, HEART], own_base_rate)
            row.update({f'train_eval_{k}': v for k, v in m.items()})

            # Test set of the data being trained on
            if destination != 'finetuning':
                p_own = predict(model, testing_data, own_eval.idx, device)
                m, _ = compute_metrics(own_eval.y, p_own[:, HEART], own_base_rate)
                row.update({f'own_{k}': v for k, v in m.items()})
                row.update(head_metrics(own_eval, p_own, 'own_'))

            # Finetuning test: overall, then by character and floor range, and calibration
            p_ft_all = predict(model, ft_test, ft_eval.idx, device)
            p_ft = p_ft_all[:, HEART]
            row.update(head_metrics(ft_eval, p_ft_all, 'ft_'))
            for name, mask in segment_masks(ft_eval).items():
                m, bins = compute_metrics(ft_eval.y[mask], p_ft[mask], ft_base_rate)
                segment_rows.append({'stage': destination, 'epoch': t, 'global_epoch': global_epoch, 'segment': name, **m})

                if name == 'all':
                    row.update({f'ft_{k}': v for k, v in m.items()})
                    calibration_rows += [{'stage': destination, 'epoch': t, 'global_epoch': global_epoch, **b} for b in bins]

            # Skill relative to simple models on the same rows
            for name, base in baselines.items():
                if name != 'constant_base_rate':
                    row[f'ft_auc_vs_{name}'] = row['ft_auc'] - base['auc']
                    row[f'ft_log_loss_vs_{name}'] = row['ft_log_loss'] - base['log_loss']

            if ema is not None:
                p_ema = predict(ema, ft_test, ft_eval.idx, device)
                m_ema, _ = compute_metrics(ft_eval.y, p_ema[:, HEART], ft_base_rate)
                row.update({f'ema_ft_{k}': v for k, v in m_ema.items()})
                row.update(head_metrics(ft_eval, p_ema, 'ema_ft_'))
                torch.jit.script(ema).save(f'{out_dir}/{destination}_epoch_{t}_ema.pth')
                print(f"  ema: log_loss {row['ema_ft_log_loss']:.5f}, auc {row['ema_ft_auc']:.4f}")

            metric_rows.append(row)

            # Save out the model
            model_path = f'{out_dir}/{destination}_epoch_{t}.pth'
            model_scripted = torch.jit.script(model) # Export to TorchScript
            model_scripted.save(model_path) # Save

            print(f"  train loss {row['train_loss_running']:.5f} | finetuning test: log_loss {row['ft_log_loss']:.5f}, auc {row['ft_auc']:.4f}, "
                  f"avg_precision {row['ft_avg_precision']:.4f}, ece {row['ft_ece']:.5f} | {row['epoch_seconds'] / 60:.1f} min")

            # Written every epoch so a crashed or stopped run still leaves its curves
            metrics = pd.DataFrame(metric_rows)
            metrics.to_csv(f'{out_dir}/metrics.csv', index = False)
            pd.DataFrame(segment_rows).to_csv(f'{out_dir}/segments.csv', index = False)
            pd.DataFrame(calibration_rows).to_csv(f'{out_dir}/calibration.csv', index = False)

            global_epoch += 1

            torch.save(optimizer.state_dict(), f'{out_dir}/{destination}_epoch_{t}_opt.pt')
            if config['stop_epoch'] and t + 1 >= config['stop_epoch'] and t + 1 < config['epochs'][destination]:
                print(f'Stopped after {t + 1} epochs (stop_epoch), resume with resume_epoch={t + 1}')
                sys.exit(0)

    save_learning_curves(metrics, out_dir)

    # Best finetuning epoch by the chosen metric (for runs without finetuning, the last stage)
    final_stage = 'finetuning' if 'finetuning' in config['stages'] else config['stages'][-1]
    stage_metrics = metrics[metrics['stage'] == final_stage].reset_index(drop = True)
    select_col = f"ft_{config['select_metric']}"
    best = stage_metrics[select_col].idxmin() if config['select_metric'] in LOWER_IS_BETTER else stage_metrics[select_col].idxmax()
    best_row = stage_metrics.loc[best]

    print(f"Best {final_stage} epoch was {int(best_row['epoch'])} by {config['select_metric']}")
    print(stage_metrics[['epoch', 'ft_log_loss', 'ft_auc', 'ft_avg_precision', 'ft_lift_top_decile', 'ft_ece']].to_string(index = False))

    summary = {
        'model_version': version,
        'best_stage': final_stage,
        'best_epoch': int(best_row['epoch']),
        'select_metric': config['select_metric'],
        'best_metrics': {k: float(v) for k, v in best_row.items() if k.startswith('ft_') or k.startswith('train_eval_')},
        'baselines': {name: {k: v for k, v in m.items() if k in ['log_loss', 'auc', 'avg_precision', 'ece']} for name, m in baselines.items()},
        'train_minutes': (time() - run_start) / 60,
    }

    with open(f'{out_dir}/summary.json', 'w') as f:
        json.dump(summary, f, indent = 2)

    # One line per run so architectures can be compared across runs
    experiment = {'model_version': version, 'git_commit': git_commit(project_dir), 'n_params': n_params,
                  **{k: (json.dumps(v) if isinstance(v, (list, dict)) else v) for k, v in config.items() if k != 'model_version'},
                  'best_stage': final_stage, 'best_epoch': summary['best_epoch'], 'train_minutes': summary['train_minutes']}
    experiment.update({f'best_{k}': v for k, v in summary['best_metrics'].items() if k in
                       [f'ft_{m}' for m in ['log_loss', 'brier', 'ece', 'auc', 'avg_precision', 'lift_top_decile', 'log_loss_skill', 'best_f1', 'precision_at_0.5', 'recall_at_0.5', 'f1_at_0.5'] + [f'{h}_log_loss' for h in HEAD_NAMES[:HEART]]] + ['train_eval_log_loss', 'train_eval_auc']})
    experiment.update({f'baseline_logreg_{k}': v for k, v in summary['baselines'].get('logistic_regression', {}).items()})

    if config['log_experiment']:
        experiments_path = f'{project_dir}/model_objects/experiments.csv'
        experiment_df = pd.DataFrame([experiment])
        if os.path.exists(experiments_path):
            experiment_df = pd.concat([pd.read_csv(experiments_path), experiment_df], ignore_index = True)
        experiment_df.to_csv(experiments_path, index = False)
        # Refresh the results table of outstanding_experiments.md from experiments.csv so every logged run is tracked without a manual step
        try:
            subprocess.run([sys.executable, f'{project_dir}/scripts/v24_record.py'], cwd = project_dir, check = True, capture_output = True)
            print('Results table in outstanding_experiments.md refreshed')
        except Exception as e:
            print(f'Results table not refreshed: {e}')

    # Move the top performing finetuned model to production
    if config['save_production'] and final_stage == 'finetuning':
        shutil.copy(
            f"{out_dir}/finetuning_epoch_{int(best_row['epoch'])}{'_ema' if config['ema_production'] and ema is not None else ''}.pth",
            f'{project_dir}/model_objects/production/{version}.pth')
