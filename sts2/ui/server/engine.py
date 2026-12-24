"""Runs the production sts2 model (model_objects/production/current.pt) on run states.

A state is a dict: character ('IRONCLAD'..), floor, cards {id: copies}, ups {id: upgraded copies}, relics [ids as in the vocab, 'RELIC.X'], hp, max_hp, gold, ascension,
boss {'act1': 'CEREMONIAL_BEAST_BOSS', ...} (an act left out is averaged over its bosses with equal weight). The input vector is the one of scripts/compare_v1_v5.design() for V6:
character one-hot (5), floor / 50, ascension / 10, card counts, upgraded counts, relic counts, gold / 500, HP fraction, max HP / 100, boss one-hots (12). Hard caps on copies are
inside the network (Net.forward), as in training; `clamp_copies` additionally drops copies beyond what the training data covers (data/bench/copy_caps.json).
"""
import itertools, json, os, sys, threading
import numpy as np
import torch
from torch import nn

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROD = os.path.join(ROOT, "model_objects", "production")
CHARS = ["IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER"]
HEADS = ["beat_act1_boss", "beat_act2_boss", "win"]
BOSSES = [["CEREMONIAL_BEAST_BOSS", "LAGAVULIN_MATRIARCH_BOSS", "SOUL_FYSH_BOSS", "THE_KIN_BOSS", "VANTOM_BOSS", "WATERFALL_GIANT_BOSS"],
          ["KAISER_CRAB_BOSS", "KNOWLEDGE_DEMON_BOSS", "THE_INSATIABLE_BOSS"],
          ["AEONGLASS_BOSS", "QUEEN_BOSS", "TEST_SUBJECT_BOSS"]]
sys.path.insert(0, os.path.join(ROOT, "scripts"))   # set_net (the set transformer of train_set.py)
# enchantment kinds the V8 / V9 models have columns for (compare_v1_v5.ENCH_KINDS; any other kind counts toward the per-card column only) and the amount an enchantment usually has (the most common
# amount of that kind in data/snapshots/enchant2.csv.gz; GOOPY and MOMENTUM-like kinds vary). A state's `ench` is {card_id: [kind or [kind, amount], ...]}, one entry per enchanted copy.
ENCH_KINDS = ["NIMBLE", "CLONE", "GLAM", "SWIFT", "SHARP", "TEZCATARAS_EMBER", "ADROIT", "GOOPY", "SPIRAL", "INSTINCT", "PERFECT_FIT", "STEADY", "CORRUPTED", "SOWN", "SOULS_POWER", "IMBUED",
              "VIGOROUS", "SLITHER", "ROYALLY_APPROVED", "MOMENTUM"]
DEFAULT_AMT = {"NIMBLE": 2, "GLAM": 1, "TEZCATARAS_EMBER": 1, "SHARP": 2, "SWIFT": 2, "CLONE": 4, "GOOPY": 5, "SPIRAL": 1, "ADROIT": 3, "VIGOROUS": 8, "MOMENTUM": 5}
COMPASS = "RELIC.GOLDEN_COMPASS"   # taken at the act-2 Ancient: act 2 gets 18 map points instead of 16 (ends 35), later floors move by 2
ACT_END = (17, 33)   # default last floor of act 1 and act 2; the real lengths vary per run (act 1 has 16 or 17 map points, act 2 15 to 17), so a state may carry its own `ends`


def act_of(floor, ends=None):
    return 1 + sum(floor > e for e in (ends or ACT_END))


class Net(nn.Module):
    def __init__(self, n_in, width, depth, n_out, caps):
        super().__init__()
        layers, d = [], n_in
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.ReLU(), nn.Dropout(0.0)]
            d = width
        self.body, self.out = nn.Sequential(*layers), nn.Linear(d, n_out)
        self.caps = caps

    def forward(self, x):
        if self.caps is not None and not getattr(self, "uncapped", False):
            c0, u0, n, cc, cu = self.caps
            cards = torch.minimum(x[:, c0:c0 + n], cc)
            ups = torch.minimum(torch.minimum(x[:, u0:u0 + n], cu), cards)
            x = torch.cat([x[:, :c0], cards, ups, x[:, u0 + n:]], 1)
        return self.out(self.body(x))


class Engine:
    def __init__(self, path=None):
        self.lock = threading.Lock()
        ck = torch.load(path or os.path.join(PROD, "current.pt"), map_location="cpu", weights_only=False)
        self.cards, self.relics = ck["vocab"]["cards"], ck["vocab"]["relics"]
        self.ci, self.ri = {c: i for i, c in enumerate(self.cards)}, {r: i for i, r in enumerate(self.relics)}
        self.chars = [c.split('.')[-1] for c in ck.get('chars') or []] or CHARS   # V11 and later have FOOL as a sixth one-hot column
        self.nch = len(self.chars)
        n, self.c0 = len(self.cards), self.nch + 2
        cfg = ck["config"]
        caps = None
        if ck.get("caps") is not None:
            cc, cu, _ = ck["caps"]
            caps = (self.c0, self.c0 + n, n, torch.tensor(cc, dtype=torch.float32), torch.tensor(cu, dtype=torch.float32))
        if cfg.get("arch") == "set":   # set transformer: same input columns, caps are applied inside the network
            from set_net import SetNet
            self.net = SetNet(ck["n_in"], cfg["n_cards"], cfg["n_relics"], cfg["d"], cfg["layers"], cfg["heads"], cfg["dropout"], pool=cfg.get("pool", "mean"), n_out=cfg.get("n_out", 3), n_ench=cfg.get("n_ench", 0), n_ek=cfg.get("n_ek", 0))
            if ck.get("caps"):
                self.net.set_caps(*ck["caps"])
        else:
            self.net = Net(ck["n_in"], cfg["width"], cfg["depth"], len(ck["heads"]), caps)
        self.v7 = cfg.get("features", "V6") in ("V7", "V8", "V9")      # V7 = V6 + the second act-3 boss (3 one-hots after the 12 boss one-hots) + canonical floor
        self.surv = cfg.get("head") == "survival"      # 56 per-floor hazards, turned into the three milestone logits by set_net.milestone_logits
        self.cfg, self.val_log_loss = cfg, (float(ck["val_log_loss"]) if ck.get("val_log_loss") is not None else None)
        self.net.load_state_dict(ck["state"])
        self.net.eval()
        self.n_in = ck["n_in"]
        self.r0 = self.c0 + 2 * n
        self.g0 = self.r0 + len(self.relics)
        self.b0 = self.g0 + 3
        self.b3b = self.b0 + sum(map(len, BOSSES))
        self.n_ek = cfg.get("n_ek", 0)
        self.ench = (n + cfg.get("n_ench", 0) + 2 * cfg.get("n_ek", 0)) if cfg.get("features") in ("V8", "V9") else 0   # V8: enchanted copy counts per card + counts per enchantment kind, last columns; left at 0 (= no enchantments) until the UI has a picker
        assert self.b3b + (len(BOSSES[2]) if self.v7 else 0) + self.ench == self.n_in, (self.b0, self.n_in)
        self.e0, self.k0 = self.n_in - self.ench, self.n_in - 2 * self.n_ek   # V8: per-card enchanted copies at e0, per-kind counts after them; V9: per-card kind id and amount / 10 from k0
        cp = os.path.join(ROOT, "data", "bench", "copy_caps.json")
        self.copy_caps = json.load(open(cp)) if os.path.exists(cp) else {}
        self.info = json.load(open(os.path.join(PROD, "current.json")))
        cp_ = os.path.splitext(path or os.path.join(PROD, "current.pt"))[0] + ".calibration.json"   # Platt layer written by scripts/calibration.py next to a promoted model
        self.cal = json.load(open(cp_)) if os.path.exists(cp_) else None

    # ---- input vector
    def clamp_copies(self, cards, ups):
        cards, ups = dict(cards), dict(ups)
        for cid, (mt, mu) in self.copy_caps.items():
            t = cards.get(cid, 0)
            if not t:
                continue
            u = min(ups.get(cid, 0), t, mu)
            plain = t - u
            if u + plain > mt:
                plain = max(0, mt - u)
                u = min(u, mt)
            cards[cid], ups[cid] = plain + u, u
        return cards, ups

    def boss_variants(self, boss, floor, ends=None, asc=10):
        """boss combos to average over: acts up to the current one whose boss is unset are expanded to every boss of the act. V7 models also take the second act-3 boss (ascension 10 only, visible
        from act 3): unset, it is averaged over the two act-3 bosses that are not the first one (6 ordered pairs when the first is unset too). -> list of (bosses by act index, second boss or None)"""
        a = act_of(floor, ends)
        choices = []
        for k in range(a):
            b = (boss or {}).get(f"act{k + 1}")
            choices.append([b] if b in BOSSES[k] else BOSSES[k])
        out = []
        for c in itertools.product(*choices):
            d = dict(zip(range(a), c))
            if self.v7 and a >= 3 and asc >= 10:
                b2 = (boss or {}).get("act3b")
                for s in ([b2] if b2 in BOSSES[2] and b2 != d[2] else [x for x in BOSSES[2] if x != d[2]]):
                    out.append((d, s))
            else:
                out.append((d, None))
        return out

    def canon(self, s):
        """V7 input floor: with the Golden Compass act 2 is stretched back (18 + round((floor - 18) * 15 / 17)) and act 3 loses 2 floors (compare_v1_v5.canonical_floor)"""
        f = s["floor"]
        if self.v7 and COMPASS in s.get("relics", []):
            a = act_of(f, s.get("ends"))
            if a == 2:
                return 18 + int(np.rint((f - 18) * 15.0 / 17.0))
            if a >= 3:
                return f - 2
        return f

    def row(self, s, bosses, clamp):
        bosses, b2 = bosses
        x = np.zeros(self.n_in, np.float32)
        x[self.chars.index(s["character"])] = 1
        x[5], x[6] = min(max(self.canon(s), 1), 56) / 50.0, min(max(s.get("ascension", 10), 0), 10) / 10.0
        cards, ups = s.get("cards", {}), s.get("ups", {})
        if clamp:
            cards, ups = self.clamp_copies(cards, ups)
        n = len(self.cards)
        for cid, v in cards.items():
            if cid in self.ci:
                x[self.c0 + self.ci[cid]] = v
        for cid, v in ups.items():
            if cid in self.ci:
                x[self.c0 + n + self.ci[cid]] = v
        for r in s.get("relics", []):
            if r in self.ri:
                x[self.r0 + self.ri[r]] = 1
        mx = min(max(s.get("max_hp", 75), 1), 200)
        x[self.g0] = min(max(s.get("gold", 99), 0), 3000) / 500.0
        x[self.g0 + 1], x[self.g0 + 2] = min(max(s.get("hp", mx), 0) / mx, 1.0), mx / 100.0
        off = self.b0
        for k, names in enumerate(BOSSES):
            if k in bosses:
                x[off + names.index(bosses[k])] = 1
            off += len(names)
        if b2 is not None:
            x[self.b3b + BOSSES[2].index(b2)] = 1
        if self.ench and s.get("ench"):
            self.fill_ench(x, s["ench"], n)
        return x

    def fill_ench(self, x, ench, n):
        """V8 / V9 enchantment columns, as compare_v1_v5.ench_block (copies enchanted per card, enchanted cards per kind) and ench_block2 (V9: per card the kind id of its enchanted copies, the most
        frequent one, and its amount / 10, clipped to 1). Enchanted copies cannot exceed the copies held."""
        for cid, lst in ench.items():
            if cid not in self.ci or not lst:
                continue
            held = int(x[self.c0 + self.ci[cid]])
            lst = [(k, DEFAULT_AMT.get(k, 1)) if isinstance(k, str) else (k[0], k[1]) for k in lst][:held]
            if not lst:
                continue
            x[self.e0 + self.ci[cid]] = len(lst)
            cnt = {}
            for k, am in lst:
                if k in ENCH_KINDS:
                    x[self.e0 + n + ENCH_KINDS.index(k)] += 1
                kid = 1 + ENCH_KINDS.index(k) if k in ENCH_KINDS else 21
                c_ = cnt.setdefault(kid, [0, am]); c_[0] += 1
            if self.n_ek:
                kid = max(cnt, key=lambda q: cnt[q][0])
                x[self.k0 + self.ci[cid]] = float(kid)
                x[self.k0 + self.n_ek + self.ci[cid]] = min(cnt[kid][1] / 10.0, 1.0)

    def n_params(self):
        return sum(p.numel() for p in self.net.parameters())

    def predict(self, states, clamp=True, chunk=4096, calibrated=False):
        """-> list of [act 1 boss, act 2 boss, win] probabilities, one per state (bosses averaged). calibrated: apply the model's Platt layer (self.cal, scripts/calibration.py) to the averaged
        probabilities; a model without a calibration file returns them unchanged."""
        rows, owner = [], []
        for i, s in enumerate(states):
            for b in self.boss_variants(s.get("boss"), s["floor"], s.get("ends"), s.get("ascension", 10)):
                rows.append(self.row(s, b, clamp))
                owner.append(i)
        X = np.stack(rows)
        out = []
        with torch.no_grad(), self.lock:
            self.net.uncapped = not clamp   # clamp off: neither the server nor the network drops copies beyond the training data
            try:
                for j in range(0, len(X), chunk):
                    x = torch.from_numpy(X[j:j + chunk])
                    o = self.net(x)
                    if self.surv:
                        import set_net
                        o = set_net.milestone_logits(o, (x[:, self.nch] * 50.0).round(), asc=(x[:, self.nch + 1] * 10.0).round())
                    out.append(torch.sigmoid(o).numpy())
            finally:
                self.net.uncapped = False
        P = np.concatenate(out)
        owner = np.array(owner)
        P = np.stack([P[owner == i].mean(0) for i in range(len(states))])
        if calibrated and self.cal is not None:
            import calibration
            P = calibration.apply(P, self.cal)
        return P.tolist()


class EnsembleEngine:
    """The production ensemble (model_objects/production/ensemble.json): one Engine per member, predict() returns the mean of the members' probabilities per state (after each member's own boss
    averaging), then the ensemble's Platt layer when asked (ensemble.calibration.json, fitted on that mean). Everything the page reads from an Engine is here too."""
    def __init__(self, manifest=None):
        self.manifest = manifest or os.path.join(PROD, "ensemble.json")
        m = json.load(open(self.manifest))
        self.members = [Engine(os.path.join(os.path.dirname(self.manifest), p)) for p in m["members"]]
        self.meta = m
        first = self.members[0]
        self.cfg, self.surv, self.info, self.v7 = first.cfg, first.surv, first.info, first.v7
        self.cards, self.relics = first.cards, first.relics
        vl = [e.val_log_loss for e in self.members if e.val_log_loss is not None]
        self.val_log_loss = float(np.mean(vl)) if vl else None
        cp = os.path.splitext(self.manifest)[0] + ".calibration.json"
        self.cal = json.load(open(cp)) if os.path.exists(cp) else None
        self.pool = None

    def n_params(self):
        return sum(e.n_params() for e in self.members)

    def predict(self, states, clamp=True, chunk=4096, calibrated=False):
        from concurrent.futures import ThreadPoolExecutor
        if self.pool is None:
            self.pool = ThreadPoolExecutor(len(self.members))
        outs = list(self.pool.map(lambda e: np.array(e.predict(states, clamp, chunk, False)), self.members))
        P = np.mean(outs, 0)
        if calibrated and self.cal is not None:
            import calibration
            P = calibration.apply(P, self.cal)
        return P.tolist()


def list_models():
    """[{id, path, kind, ...}] the models the page can pick: the production ensemble (production/ensemble.json) and the previous ensemble kept for comparison (production/ensemble_v9.json, same manifest
    format, members in production/ensemble/). Single runs in model_objects/runs are no longer offered (2026-12-06); `list_all_runs` still lists them for the scripts."""
    out = []
    if os.path.exists(os.path.join(PROD, "ensemble.json")):
        out.append(dict(id="production", path=os.path.join(PROD, "ensemble.json"), kind="ensemble"))
        if os.path.exists(os.path.join(PROD, "ensemble_v11.json")):   # the ensemble V12 replaced (2026-12-08), kept for comparison
            out.append(dict(id="ensemble-v11", path=os.path.join(PROD, "ensemble_v11.json"), kind="ensemble"))
        if os.path.exists(os.path.join(PROD, "ensemble_v9.json")):
            out.append(dict(id="ensemble-v9", path=os.path.join(PROD, "ensemble_v9.json"), kind="ensemble"))
    else:
        out.append(dict(id="production", path=os.path.join(PROD, "current.pt"), kind="mlp"))
    return out


def list_all_runs():
    """every set transformer and MLP in model_objects/runs (set_*.pt, mlp_*.pt), newest first, for scripts that compare saved runs"""
    out = []
    runs = os.path.join(ROOT, "model_objects", "runs")
    for f in sorted(os.listdir(runs), key=lambda f: -os.path.getmtime(os.path.join(runs, f))) if os.path.isdir(runs) else []:
        if f.endswith(".pt") and f.startswith(("set_", "mlp_")):
            out.append(dict(id=f[:-3], path=os.path.join(runs, f), kind="set" if f.startswith("set_") else "mlp", mtime=os.path.getmtime(os.path.join(runs, f))))
    return out
