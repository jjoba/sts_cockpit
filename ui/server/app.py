'''
STS Cockpit UI server. Serves the web app in ui/web and a small JSON API on top of the real models. Run from the project root:

    python ui/server/app.py            (then open http://127.0.0.1:8765)
    python ui/server/app.py port=9000

Only the standard library plus the packages the cockpit already needs.

    GET  /api/models    the model registry again (re-reads the model directory: finished models, new epochs of one in training)
    GET  /api/catalog   cards, relics, starting states and the model registry (with held-out metrics and the default model)
    POST /api/predict   {model, character, clampCopies (default true: copies beyond the training data count for nothing), states: [{floor, cards: {column: count}, relics: [column], hp, max_hp, gold, boss: {act1, act2, act3}}]} -> {heads, probs: [[...]]}
                        (boss is optional and only read by models with the boss input group: boss names as the game logs them, a missing one is unknown)
                        hp, max_hp and gold are used by the models that take run state (v24 and later), the others ignore them
'''

import json
import mimetypes
import os
import re
import sys
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
WEB = os.path.join(os.path.dirname(HERE), 'web')
sys.path.insert(0, HERE)
import engine

def load(name):
    path = f'{HERE}/data/{name}.json'
    if not os.path.exists(path):
        raise SystemExit(f'{path} is missing. Run `python ui/server/build_catalog.py` (and build_metrics.py) from the project root first.')
    return json.load(open(path))

CARDS, RELICS = load('cards'), load('relics')
METRICS_FILE = json.load(open(f'{HERE}/data/metrics.json')) if os.path.exists(f'{HERE}/data/metrics.json') else {'test_set': None, 'models': {}}
METRICS = METRICS_FILE.get('models', METRICS_FILE if 'test_set' not in METRICS_FILE else {}) # an older metrics.json is a plain {model: metrics}
EVENTS = json.load(open(f'{HERE}/data/events.json')) if os.path.exists(f'{HERE}/data/events.json') else []
RELIC_TIERS = json.load(open(f'{HERE}/data/relic_tiers.json')) if os.path.exists(f'{HERE}/data/relic_tiers.json') else {}
NEOW = json.load(open(f'{HERE}/data/neow.json')) if os.path.exists(f'{HERE}/data/neow.json') else None
LAMENT = json.load(open(f'{HERE}/data/lament.json')) if os.path.exists(f'{HERE}/data/lament.json') else None
START_RUN = json.load(open(f'{HERE}/data/start_run_state.json')) if os.path.exists(f'{HERE}/data/start_run_state.json') else {}

# Saved run states, one JSON file each, so a run can be picked up again later (gitignored)
SAVES = f'{HERE}/data/saves'
SAVE_ID = re.compile(r'^[a-z0-9_-]{1,64}$')

def saves_list():
    out = []
    if os.path.isdir(SAVES):
        for f in os.listdir(SAVES):
            if f.endswith('.json'):
                try:
                    out.append(json.load(open(f'{SAVES}/{f}')))
                except (OSError, ValueError):
                    pass
    return sorted(out, key=lambda x: x.get('saved_at', 0), reverse=True)

def save_write(req):
    name, state = req.get('name'), req.get('state')
    if not isinstance(name, str) or not name.strip() or len(name) > 80 or not isinstance(state, dict):
        raise ValueError('A save needs a name (up to 80 characters) and a state')
    sid = req.get('id') or str(int(time.time() * 1000))
    if not SAVE_ID.match(sid):
        raise ValueError('Bad save id')
    os.makedirs(SAVES, exist_ok=True)
    rec = {'id': sid, 'name': name.strip(), 'saved_at': time.time(), 'meta': req.get('meta') or {}, 'state': state}
    tmp = f'{SAVES}/{sid}.json.tmp'
    json.dump(rec, open(tmp, 'w'))
    os.replace(tmp, f'{SAVES}/{sid}.json')
    return rec

def save_delete(sid):
    if not isinstance(sid, str) or not SAVE_ID.match(sid):
        raise ValueError('Bad save id')
    path = f'{SAVES}/{sid}.json'
    if os.path.exists(path):
        os.remove(path)

# The recipes that are results in their own right (the tables in outstanding_experiments.md). Every other model is an experiment variant (batch size, learning rate, flip
# sampling, ...) and the model directory hides those until asked.
FEATURED = {
    engine.ENSEMBLE_ID,
    'fnn_v26_final_pre2', 'fnn_v26_final_pre4', 'fnn_v26_final', 'fnn_v26_hardcap6_w15', 'fnn_v26_hardcap6', 'fnn_v26_ft_mt_hp_gold_boss_fixrecipe_every4_b256_ep40',
    'fnn_v25_alpha_beta_mt_hp_gold_flip_synthetic', 'fnn_v25_ft_mt_hp_gold_flip_synthetic', 'fnn_v25_ft_mt_flip_synthetic',
    'fnn_v24_alpha_beta_mt_hp_gold', 'fnn_v24_ft_mt_hp_gold', 'fnn_v24_ft_mt_hp', 'fnn_v24_ft_mt_gold', 'fnn_v24_ft_mt_hp_gold_noflip',
    'fnn_v22_alpha_beta_mt_cum', 'fnn_v22_beta_mt_cum', 'fnn_v22_beta_act3_mt_cum', 'fnn_v22_ft_mt_cum', 'fnn_v22_ft_st_cum', 'fnn_v22_ft_mt_cum_flip1',
    'fnn_v21_alpha_beta_mt', 'fnn_v21_beta_mt', 'fnn_v21_beta_act3_mt', 'fnn_v21_ft_mt', 'fnn_v21_ft_st',
}
ENGINE = engine.Engine()

def starting_states():
    '''Per character: the starting deck, relic and floor, straight from starting_decks.csv (the rows the models were built around).'''
    df = pd.read_csv(f'{engine.ROOT}/starting_decks.csv').fillna(0)
    relic_cols = {r['column'] for r in RELICS}
    out = {}
    for ch in engine.CHARACTERS:
        row = df[df[ch] == 1].iloc[0]
        cols = [c for c in df.columns if row[c] > 0 and c != 'floor' and c not in engine.CHARACTERS]
        out[ch] = {'cards': {c: int(row[c]) for c in cols if c not in relic_cols}, 'relics': [c for c in cols if c in relic_cols], 'floor': 1}
    return out

def default_model(models):
    '''Highest version number, then best AUC, among runnable models with held-out metrics (so v22 first, then its best variant).'''
    ok = [m for m in models if m['supported'] and m.get('metrics') and m.get('training_epoch') is None and not m.get('ensemble')] # a model still training is not a default, and the averaging option is chosen on purpose
    return max(ok, key = lambda m: (m['version'], m['metrics']['auc']))['id'] if ok else None

def model_list():
    ENGINE.refresh() # picks up models that finished training and new epochs of one that is training
    models = []
    for name, info in sorted(ENGINE.registry.items(), key = lambda kv: (-kv[1]['version'], kv[0] != engine.ENSEMBLE_ID, kv[0])):
        models.append({**{k: v for k, v in info.items() if k not in ('path', 'stamp')}, 'metrics': METRICS.get(name), 'featured': name in FEATURED or info['version'] < 21})
    return models

def catalog():
    models = model_list()
    return {'cards': CARDS, 'relics': RELICS, 'start': starting_states(), 'characters': engine.CHARACTERS, 'models': models,
            'defaultModel': default_model(models), 'device': engine.DEVICE, 'heads': engine.HEADS, 'startRun': START_RUN, 'testSet': METRICS_FILE.get('test_set'), 'events': EVENTS, 'neow': NEOW, 'lament': LAMENT, 'relicTiers': RELIC_TIERS, 'copyCaps': engine.COPY_CAPS}

class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def send_json(self, obj, code = 200):
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        path = self.path.split('?')[0]
        if path == '/api/catalog':
            return self.send_json(catalog())
        if path == '/api/models':
            models = model_list()
            return self.send_json({'models': models, 'defaultModel': default_model(models)})
        if path == '/api/saves':
            return self.send_json({'saves': saves_list()})
        rel = 'index.html' if path in ('/', '') else path.lstrip('/')
        full = os.path.realpath(os.path.join(WEB, rel))
        if not full.startswith(os.path.realpath(WEB)) or not os.path.isfile(full):
            return self.send_json({'error': 'not found'}, 404)
        data = open(full, 'rb').read()
        self.send_response(200)
        self.send_header('Content-Type', mimetypes.guess_type(full)[0] or 'application/octet-stream')
        self.send_header('Content-Length', str(len(data)))
        self.send_header('Cache-Control', 'no-store')
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        if self.path in ('/api/saves', '/api/saves/delete'):
            try:
                req = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))))
                if self.path == '/api/saves':
                    return self.send_json(save_write(req))
                save_delete(req.get('id'))
                return self.send_json({'ok': True})
            except (ValueError, OSError) as e:
                return self.send_json({'error': str(e)}, 400)
        if self.path != '/api/predict':
            return self.send_json({'error': 'not found'}, 404)
        try:
            req = json.loads(self.rfile.read(int(self.headers.get('Content-Length', 0))))
            if req['model'] == engine.ENSEMBLE_ID: # the average, plus each member's own numbers (members x states x heads) so the page can flag a disagreement
                members = ENGINE.predict_members(req['character'], req['states'], req.get('clampCopies', True))
                probs = members.mean(axis = 0)
                extra = {'members': members.round(5).tolist()}
            else:
                probs, extra = ENGINE.predict(req['model'], req['character'], req['states'], req.get('clampCopies', True)), {}
            info = ENGINE.registry[req['model']]
            self.send_json({'heads': engine.HEADS if probs.shape[1] == 5 else ['heart'], 'probs': probs.round(6).tolist(), 'valid': info['heads'], **extra})
        except (ValueError, KeyError) as e:
            self.send_json({'error': str(e)}, 400)
        except Exception as e:
            traceback.print_exc()
            self.send_json({'error': f'{type(e).__name__}: {e}'}, 500)

def main():
    port = 8765
    for a in sys.argv[1:]:
        if a.startswith('port='):
            port = int(a[5:])
    try:
        server = ThreadingHTTPServer(('127.0.0.1', port), Handler)
    except OSError:
        raise SystemExit(f'Port {port} is already in use, most likely by another copy of this server: open http://127.0.0.1:{port} or stop it first. '
                         f'To run a second copy use: python ui/server/app.py port={port + 1}')
    print(f'STS Cockpit UI on http://127.0.0.1:{port}  (models run on {engine.DEVICE})')
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass

if __name__ == '__main__':
    main()
