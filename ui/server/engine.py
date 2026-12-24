'''
Model loading and batched prediction for the UI.

Every v20+ model takes the 929 columns of starting_decks.csv (cards with a _u column for upgraded copies, relics, floor, then the four one hot characters). The
v17-v19 models take the same columns without the nine Searing Blow level columns beyond searingblow_u (920). v14-v16 take an older 863 column layout (cards,
relics and the four characters, no floor) that build_legacy_layouts.py rebuilds from git history into data/legacy_layouts.json. Those models were trained on final
decks to predict whether the run won at all (any victory), so the floor does not change their output and it is not a Heart kill probability.

The forward pass is rebuilt from each model's weights, as scripts/interaction_bench.py does, rather than calling the saved TorchScript: the cumulative
upgrade models (v22 *_cum) fold each upgraded copy onto its plain column inside forward, and that saved graph does not run reliably across devices.
v24 and later models also take run state after the 929 columns (see scripts/run_state.py): HP as a percentage of max HP, max HP and gold in units of 25, as the integers
the training files hold (the network rescales them with its input_scale buffer). Which of them a model takes is in experiments.csv (extra_features). A state that gives no
HP or gold gets the neutral values the training data uses for missing ones. v24+ models need real HP and gold to be at their best.
Models output logits for every head, sigmoid gives the probability. v21+ models have five heads (act 1 boss, act 2 boss, act 3 boss, act 3 second boss at A20, Heart kill),
earlier ones just the Heart head. Single target (_st) models only trained the Heart head, so only that output is meaningful.
'''

import glob
import json
import os
import re
import sys
import threading
import time

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, f"{os.getcwd()}/scripts")
from run_state import BOSS_ACTS, BOSS_VISIBLE_FROM, EXTRA_GROUPS, NEUTRAL, ascension_state, boss_state # the run state columns and the values used when a run has none

ROOT = os.getcwd()
HERE = os.path.dirname(os.path.abspath(__file__))
FLOOR_COL = 929 - 5 # floor is the fifth from last of the 929 feature columns (process_data.py)
PROD = f'{ROOT}/model_objects/production'
HEADS = ['act1_boss', 'act2_boss', 'act3_boss', 'act3_second_boss', 'heart']
SEARING_EXTRA = [f'searingblow_u{n}plus' for n in range(2, 11)]
CHARACTERS = ['ironclad', 'the_silent', 'defect', 'watcher']

COPY_CAPS_PATH = f'{HERE}/data/copy_caps.json'
COPY_CAPS = json.load(open(COPY_CAPS_PATH))['caps'] if os.path.exists(COPY_CAPS_PATH) else {} # {card column: [max copies, max upgraded copies]} the training data covers (build_copy_support.py)

def clamp_copies(cards, caps = None):
    '''
    Returns (cards, clamped): the deck with the copies the training data does not cover left out, and {column: [copies held, copies counted]} for the cards that were cut.
    The models extrapolate the effect of a duplicate linearly where no deck had one (a 4th Shockwave or Corruption can score as a big gain), so a card counts for at most the
    copies in the data and an upgrade for at most the upgraded copies in the data: an upgraded copy beyond the cap counts as plain, a copy beyond the total cap is dropped
    (plain ones first). The extra copy is scored as no benefit, not as a harm.
    '''
    caps = COPY_CAPS if caps is None else caps
    out, clamped = dict(cards), {}
    for col, (max_total, max_up) in caps.items():
        plain, up = cards.get(col, 0), cards.get(col + '_u', 0)
        if plain + up <= max_total and up <= max_up:
            continue
        new_up = min(up, max_up)
        new_plain = plain + (up - new_up)
        over = new_plain + new_up - max_total
        if over > 0:
            cut = min(over, new_plain)
            new_plain -= cut
            new_up -= over - cut
        out[col] = new_plain
        if col + '_u' in cards or new_up:
            out[col + '_u'] = new_up
        clamped[col] = [plain + up, new_plain + new_up]
    return out, clamped

DEVICE = 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'

COLS_929 = list(pd.read_csv(f'{ROOT}/starting_decks.csv', nrows = 0).columns)
LAYOUTS = {929: COLS_929, 920: [c for c in COLS_929 if c not in SEARING_EXTRA]}
LEGACY_PATH = f'{HERE}/data/legacy_layouts.json'
LEGACY = json.load(open(LEGACY_PATH)) if os.path.exists(LEGACY_PATH) else {'candidates': {}, 'models': {}}
LEGACY_LABEL = {'master_lists@0f5490b': 'underscore card names (master lists of 2024-08-27)', 'master_lists@3f8c2e6': 'one word card names (master lists of 2024-09-08)'}

def layout_columns(name, n_in, extras = ()):
    '''Current column name (None where the current data has no such column) at each input position of a model.'''
    if extras:
        return COLS_929 + list(extras)
    if n_in in LAYOUTS:
        return LAYOUTS[n_in]
    info = LEGACY['models'].get(name)
    return LEGACY['candidates'][info['layout']]['columns'] if info and n_in == 863 else None

def _experiments():
    path = f'{ROOT}/model_objects/experiments.csv'
    if not os.path.exists(path):
        return {}
    df = pd.read_csv(path).drop_duplicates('model_version', keep = 'last').set_index('model_version')
    return df.to_dict('index')

class Net:
    def __init__(self, path):
        sd = torch.jit.load(path, map_location = 'cpu').state_dict()
        self.base_idx = sd['base_idx'].to(DEVICE) if 'base_idx' in sd else None
        self.up_idx = sd['up_idx'].to(DEVICE) if 'up_idx' in sd else None
        self.scale = sd['input_scale'].to(DEVICE) if 'input_scale' in sd else None
        self.cap = sd['input_cap'].to(DEVICE) if 'input_cap' in sd else None
        self.fm = None
        self.script = None
        if 'linear_relu_stack.item.weight' in sd: # set model (train_model.py SetNetwork): run the scripted module itself, raw_logits does the upgrade accumulation and scaling
            self.script = torch.jit.load(path, map_location = DEVICE).eval()
            self.n_in, self.n_out = int(sd['input_scale'].shape[0]), int(sd['linear_relu_stack.linear.weight'].shape[0])
            self.layers = []
            return
        if 'linear_relu_stack.V' in sd: # interaction limited network (train_model.py FMStack): linear + floor bias + low rank pairwise term
            g = lambda k: sd['linear_relu_stack.' + k].to(DEVICE)
            self.fm = {'W': g('linear.weight'), 'b': g('linear.bias'), 'V': g('V'), 'lam': g('lam'), 'floor': g('floor_bias.weight')}
            mk = sorted({k.split('.')[2] for k in sd if k.startswith('linear_relu_stack.mlp.')}, key = int) # optional residual MLP (fm_mlp_width): Linear layers, ReLU between
            self.fm['mlp'] = [(g(f'mlp.{i}.weight'), g(f'mlp.{i}.bias')) for i in mk]
            self.n_in, self.n_out = self.fm['W'].shape[1], self.fm['W'].shape[0]
            self.layers = []
            return
        sd = {k: v for k, v in sd.items() if k.startswith('linear_relu_stack')}
        keys = sorted({k.rsplit('.', 1)[0] for k in sd}, key = lambda s: int(s.split('.')[-1]))
        self.layers = [(sd[k + '.weight'].to(DEVICE), sd[k + '.bias'].to(DEVICE)) for k in keys]
        self.n_in = self.layers[0][0].shape[1]
        self.n_out = self.layers[-1][0].shape[0]

    @torch.no_grad()
    def logits(self, X, batch = 20000):
        out = []
        for i in range(0, len(X), batch):
            x = torch.as_tensor(X[i:i + batch], dtype = torch.float32).to(DEVICE)
            if self.script is not None:
                out.append(self.script.raw_logits(x).float().cpu())
                continue
            if self.base_idx is not None:
                x = x.index_add(1, self.base_idx, x.index_select(1, self.up_idx))
                if self.cap is not None:
                    x = torch.minimum(x, self.cap)
            if self.scale is not None:
                x = x * self.scale
            if self.fm is not None:
                f = self.fm
                xv = x @ f['V']
                pair = 0.5 * ((xv * xv - (x * x) @ (f['V'] * f['V'])) @ f['lam'].T)
                z = x
                for j, (Wm, bm) in enumerate(f['mlp']):
                    z = z @ Wm.T + bm
                    if j < len(f['mlp']) - 1:
                        z = torch.relu(z)
                x = x @ f['W'].T + f['b'] + pair + f['floor'][torch.clamp(x[:, FLOOR_COL].round().long(), 0, 127)] + (z if f['mlp'] else 0)
            for j, (W, b) in enumerate(self.layers):
                x = x @ W.T + b
                if j < len(self.layers) - 1:
                    x = torch.relu(x)
            out.append(x.float().cpu())
        return torch.cat(out).numpy().astype(np.float64)

def model_version(name):
    m = re.match(r'(?:fnn|ensemble)_v(\d+)', name)
    return int(m.group(1)) if m else 0

def _json_list(value):
    return json.loads(value) if isinstance(value, str) else None

def extra_columns(row):
    '''Run state columns a model takes after the 929 columns, in the order train_model.py builds them (groups in the order of extra_features).'''
    groups = _json_list(row.get('extra_features')) or []
    return [c for g in groups for c in EXTRA_GROUPS[g]]

def name_extras(name):
    '''Run state columns of a model without an experiments row (still training), from the input groups its name carries (_hp, _gold, _boss, _asc).'''
    tokens = set(name.split('_'))
    return [c for g in ('hp', 'gold', 'boss', 'asc') if g in tokens for c in EXTRA_GROUPS[g]]

def describe(name, net_shape, experiments):
    '''Registry entry for one model file, from its weights (input / output width) and the experiments log (how it was trained).'''
    n_in, n_out = net_shape
    row = experiments.get(name, {})
    stages = _json_list(row.get('stages'))
    hw = _json_list(row.get('head_weights'))
    extras = extra_columns(row) if row else name_extras(name) # a model still in training has no experiments row yet: its inputs are in its name
    legacy = n_in == 863
    if n_out == 5 and hw is not None:
        heads = [h for h, w in zip(HEADS, hw) if w > 0] # a head with weight 0 was never trained, its output means nothing
    elif n_out == 5:
        heads = HEADS
    else:
        heads = ['heart']
    supported = (n_in == 929 + len(extras) and (extras or n_in in LAYOUTS)) or n_in in LAYOUTS and not extras or (legacy and name in LEGACY['models'])
    enc = row.get('upgrade_encoding') if isinstance(row.get('upgrade_encoding'), str) else ('cumulative' if not row and model_version(name) >= 22 else 'split' if n_in == 929 else None)
    flip_w = row.get('upgrade_flip_weight')
    flip = None
    if enc == 'cumulative' and isinstance(flip_w, (int, float)) and not pd.isna(flip_w) and flip_w > 0:
        mode = row.get('upgrade_flip_mode')
        flip = mode if isinstance(mode, str) else 'rows'
    return {
        'id': name, 'version': model_version(name), 'inputs': n_in, 'outputs': n_out,
        'supported': bool(supported),
        'reason': None if supported else f'Takes {n_in} input columns, a layout that could not be rebuilt.',
        'floor_input': not legacy, 'target': 'win' if legacy else 'heart',
        'layout_note': (f"Input layout rebuilt from git history: {LEGACY_LABEL.get(LEGACY['models'][name]['layout'], LEGACY['models'][name]['layout'])}, chosen by held-out AUC (gap {LEGACY['models'][name]['auc_gap_vs_other']:.3f} over the other candidate)") if legacy and name in LEGACY['models'] else None,
        'heads': heads,
        'extras': extras, 'uses_hp': 'hp_pct' in extras, 'uses_gold': 'gold_25' in extras, 'uses_boss': 'boss_hexaghost' in extras, 'uses_asc': 'ascension' in extras,
        'stages': [x.replace('pre_training_', '') for x in stages] if stages else None,
        'upgrade_encoding': enc, 'upgrade_flip': flip,
        'train_minutes': None if row.get('train_minutes') is None or pd.isna(row.get('train_minutes')) else round(float(row['train_minutes'])),
        'git_commit': row.get('git_commit') if isinstance(row.get('git_commit'), str) else None,
    }

def boss_variants(state):
    '''The boss settings a state is scored under, as a list of {act: name}. An act whose boss is visible at the state's floor (BOSS_VISIBLE_FROM) and not chosen counts each of
    its three bosses equally; the player sees the act 3 boss as the first one, the A20 second boss is not an input (it is one of the other two, the heads already average
    over it). One unknown act is three scorings, two are nine, three use a Latin square of nine (every pair of bosses once) rather than all 27.'''
    chosen = dict(state.get('boss') or {})
    floor = state.get('floor') or 1
    unknown = [(act, names) for act, _, names in BOSS_ACTS if chosen.get(act) not in names and floor >= BOSS_VISIBLE_FROM[act]]
    if not unknown:
        return [chosen]
    if len(unknown) < 3:
        combos = [[i, j][:len(unknown)] for i in range(3) for j in (range(3) if len(unknown) == 2 else [0])]
    else:
        combos = [[i, j, (i + j) % 3] for i in range(3) for j in range(3)]
    return [{**chosen, **{act: names[k] for (act, names), k in zip(unknown, combo)}} for combo in combos]

def run_state_values(state):
    '''The integer run state columns for one state, by the rules of run_state.py: HP as a percentage of max HP, max HP (1 to 127), gold in units of 25 (up to 3000).'''
    out = dict(NEUTRAL)
    max_hp, hp, gold = state.get('max_hp'), state.get('hp'), state.get('gold')
    if isinstance(max_hp, (int, float)) and max_hp > 0:
        out['max_hp'] = int(min(max(max_hp, 1), 127))
        if isinstance(hp, (int, float)):
            out['hp_pct'] = int(round(100 * min(max(hp, 0), max_hp) / max_hp))
    if isinstance(gold, (int, float)):
        out['gold_25'] = int(min(max(gold, 0), 3000) // 25)
    # state['boss'] = {'act1': 'Hexaghost', 'act2': 'Champ', 'act3': ...} with the bosses the player can see; a missing one is unknown (all zeros), and an act's boss
    # only counts from the floor its map is first seen, as in the training rows (run_state.BOSS_VISIBLE_FROM)
    out.update(boss_state(state.get('boss'), state.get('floor') or 1))
    out.update(ascension_state(state.get('ascension', 20))) # the cockpit default is A20
    return out

# The averaging option: one entry in the model list that scores every state with each of these finished v26 models and averages the probabilities. The members are the
# distinct recipes that are results in their own right (see FEATURED in app.py). The server also returns each member's own numbers so the page can say when they disagree.
ENSEMBLE_ID = 'ensemble_v26'
ENSEMBLE_MEMBERS = ['fnn_v26_final_pre2', 'fnn_v26_final_pre4', 'fnn_v26_final', 'fnn_v26_hardcap6_w15', 'fnn_v26_hardcap6', 'fnn_v26_ft_mt_hp_gold_boss_fixrecipe_every4_b256_ep40']

DEV = f'{ROOT}/model_objects/dev'
SHOW_TRAINING = False # True lists runs still in training (their newest epoch checkpoint) next to the finished models
TRAINING_FRESH_SECONDS = 3 * 3600 # a dev checkpoint counts as a model in training while its newest epoch file is younger than this

def training_checkpoints(finished):
    '''{model name: (path of the newest epoch file, epoch number)} for runs in model_objects/dev that are still going: no file in production, no experiments row, a
    checkpoint written recently. Epoch files are written one per epoch as the run goes (train_model.py).'''
    out = {}
    now = time.time()
    for d in glob.glob(f'{DEV}/fnn_v*'):
        name = os.path.basename(d)
        files = [(int(m.group(1)), f) for f in glob.glob(f'{d}/finetuning_epoch_*.pth') if (m := re.search(r'finetuning_epoch_(\d+)\.pth$', f))]
        if name in finished or not files:
            continue
        epoch, path = max(files)
        if now - os.stat(path).st_mtime < TRAINING_FRESH_SECONDS:
            out[name] = (path, epoch)
    return out

class Engine:
    def __init__(self):
        self.lock = threading.Lock()
        self.nets = {}
        self.index = {}
        self.registry = {}
        self.cache_path = f'{HERE}/data/shapes_cache.json'
        self.refresh()

    def refresh(self):
        '''(Re)reads the model directory and the experiments log, so a model that finishes training, or a new epoch of one that is training, shows up without a restart.'''
        self.experiments = _experiments()
        # Reading a model's layer sizes means opening the file, so they are cached by file size and time (the cache is rebuilt for any file that changed)
        cache = json.load(open(self.cache_path)) if os.path.exists(self.cache_path) else {}
        fresh, registry = {}, {}
        files = {os.path.basename(p)[:-4]: (p, None) for p in sorted(glob.glob(f'{PROD}/*.pth'))}
        training = training_checkpoints(set(files) | set(self.experiments)) if SHOW_TRAINING else {}
        files.update({n: (p, e) for n, (p, e) in training.items()})
        for name, (path, epoch) in files.items():
            st = os.stat(path)
            key = f'{st.st_size}_{int(st.st_mtime)}'
            try:
                if name in cache and cache[name]['key'] == key:
                    shape = tuple(cache[name]['shape'])
                else:
                    sd = torch.jit.load(path, map_location = 'cpu').state_dict()
                    if 'linear_relu_stack.item.weight' in sd:
                        shape = (int(sd['input_scale'].shape[0]), int(sd['linear_relu_stack.linear.weight'].shape[0]))
                    elif 'linear_relu_stack.V' in sd:
                        shape = (int(sd['linear_relu_stack.V'].shape[0]), int(sd['linear_relu_stack.lam'].shape[0]))
                    else:
                        ws = [v.shape for k, v in sd.items() if v.ndim == 2 and k.startswith('linear_relu_stack')]
                        shape = (int(ws[0][1]), int(ws[-1][0]))
                fresh[name] = {'key': key, 'shape': list(shape)}
                registry[name] = {**describe(name, shape, self.experiments), 'path': path, 'stamp': key, 'training_epoch': epoch}
            except Exception as e:
                registry[name] = {'id': name, 'version': model_version(name), 'supported': False, 'reason': f'Could not read the file: {e}'.splitlines()[0][:120], 'heads': ['heart']}
        ens = self.ensemble_entry(registry)
        if ens:
            registry[ENSEMBLE_ID] = ens
        with self.lock:
            self.registry = registry
            for name in list(self.nets):
                if name not in registry or self.nets[name][0] != registry[name].get('stamp'):
                    del self.nets[name]
                    self.index.pop(name, None)
        if fresh != cache:
            json.dump(fresh, open(self.cache_path, 'w'))

    def ensemble_entry(self, registry):
        '''Registry entry for the averaging option, or None when a member is missing or cannot run.'''
        mem = [registry.get(m) for m in ENSEMBLE_MEMBERS]
        if not all(m and m.get('supported') and m.get('training_epoch') is None for m in mem):
            return None
        extras = [c for c in mem[0]['extras'] if any(c in m['extras'] for m in mem)] # read by at least one member (each member takes the columns it was trained on)
        extras += [c for m in mem for c in m['extras'] if c not in extras]
        heads = [h for h in HEADS if all(h in m['heads'] for m in mem)]
        return {**{k: v for k, v in mem[0].items() if k not in ('path', 'stamp', 'git_commit', 'stages', 'train_minutes')},
                'id': ENSEMBLE_ID, 'version': 26, 'heads': heads, 'extras': extras, 'ensemble': list(ENSEMBLE_MEMBERS), 'uses_hp': any(m['uses_hp'] for m in mem), 'uses_gold': any(m['uses_gold'] for m in mem), 'uses_boss': any(m['uses_boss'] for m in mem), 'uses_asc': any(m['uses_asc'] for m in mem), 'stages': None, 'train_minutes': None, 'git_commit': None,
                'path': None, 'stamp': '|'.join(m['stamp'] for m in mem), 'training_epoch': None, 'layout_note': None, 'upgrade_flip': None}

    def net(self, name):
        info = self.registry.get(name)
        if info is None or not info['supported']:
            raise ValueError(f'model {name} is not available')
        if name not in self.nets:
            if len(self.nets) >= 8: # keep a few loaded, they are 14 MB each (the averaging option reads six)
                self.nets.pop(next(iter(self.nets)))
            self.nets[name] = (info['stamp'], Net(info['path']))
        return self.nets[name][1]

    def predict(self, name, character, states, clamp = True):
        '''
        states: [{floor: int, cards: {column: count}, relics: [column]}]. Returns an array (len(states), n_heads) of probabilities, columns in HEADS order for 5 head models
        (a single Heart column for older ones). With clamp (default) each deck is scored with copies beyond the training data left out, see clamp_copies.
        '''
        if name == ENSEMBLE_ID:
            return self.predict_members(character, states, clamp).mean(axis = 0)
        if character not in CHARACTERS:
            raise ValueError(f'unknown character {character}')
        with self.lock:
            net = self.net(name)
            if name not in self.index:
                cols = layout_columns(name, net.n_in, self.registry[name].get('extras', ()))
                idx = {}
                for i, c in enumerate(cols):
                    if c is not None:
                        idx.setdefault(c, []).append(i)
                self.index[name] = (len(cols), idx)
            width, idx = self.index[name]
            uses_boss = 'boss_guardian' in idx
            rows, owner = [], []
            for r, s in enumerate(states):
                for b in (boss_variants(s) if uses_boss else [None]):
                    rows.append({**s, 'boss': b} if uses_boss else s)
                    owner.append(r)
            X = np.zeros((len(rows), width), dtype = np.float32)
            for i in idx[character]:
                X[:, i] = 1
            for r, s in enumerate(rows):
                for i in idx.get('floor', []):
                    X[r, i] = s['floor']
                if idx.keys() & set(NEUTRAL):
                    for col, v in run_state_values(s).items():
                        for i in idx.get(col, []):
                            X[r, i] = v
                for col, n in (clamp_copies(s['cards'])[0] if clamp else s['cards']).items():
                    if col not in COLS_929:
                        raise ValueError(f'unknown card column {col}')
                    for i in idx.get(col, []): # a column the model does not have (Searing Blow levels above +1 in v17-v19, cards the old lists lacked) is left out
                        X[r, i] += n
                for col in s['relics']:
                    if col not in COLS_929:
                        raise ValueError(f'unknown relic column {col}')
                    for i in idx.get(col, []):
                        X[r, i] += 1
            z = net.logits(X)
        p = 1 / (1 + np.exp(-z))
        if len(rows) == len(states):
            return p
        total, count = np.zeros((len(states), p.shape[1])), np.bincount(owner, minlength = len(states))
        np.add.at(total, owner, p)
        return total / count[:, None] # unknown bosses count equally

    def predict_members(self, character, states, clamp = True):
        '''Every member of the averaging option scored on the states: an array (members, states, heads).'''
        if ENSEMBLE_ID not in self.registry:
            raise ValueError(f'model {ENSEMBLE_ID} is not available')
        return np.stack([self.predict(m, character, states, clamp) for m in ENSEMBLE_MEMBERS])
