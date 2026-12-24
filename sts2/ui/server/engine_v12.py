"""V12 engine: runs the V12 members (model_objects/runs/set_V12_*.pt; manifest production/ensemble.json, engine "v12") on UI states.

Inputs are built by the TRAINING code, not re-implemented: every state becomes a one-row DataFrame in the snapshot layout and goes through compare_v1_v5.design(df, "V12", vocab, "ann"), so the
columns (V9 features, the V12 boss block with four act-3 bosses, enchantment blocks, then the build era + build one-hots) cannot drift from training.

State (as engine.py, plus):  build: 'v0.115.0' (a game build; default the newest known), ascension, dread (true = a Dread mode run: ascension 10 plus the Dread input of V13 models), boss {'act1','act2','act3','act3b'} (an act left out is averaged over its bosses, EXCEPT in a
masked cell, below), ench {card: [kind or [kind, amount], ...]}.
Boss mask (scripts/boss_mask.json, same table as training): for a build, ascension and act where the boss rebuild was not trusted, the model was trained with that act's boss all-zero ('unknown'),
so the engine feeds zeros there whatever the page sends, and reports it in `notes` ('not enough confidence at this build or ascension for boss-specific adjustments'). The second act-3 boss follows
the act-3 cell. Calibration (Platt) is applied only when the manifest's .calibration.json exists (production/ensemble.calibration.json)."""
import itertools, json, os, sys, threading
import numpy as np, pandas as pd, torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
PROD = os.path.join(ROOT, "model_objects", "production")
sys.path.insert(0, os.path.join(ROOT, "scripts"))
import compare_v1_v5 as c, boss_mask, build_eras, train_set as ts
from set_net import SetNet

NOTE_MASK = "Not enough confidence at this build or ascension for boss-specific adjustments."
DEFAULT_BUILD = "v0.115.0"
ENCH_AMT = {"NIMBLE": 2, "GLAM": 1, "TEZCATARAS_EMBER": 1, "SHARP": 2, "SWIFT": 2, "CLONE": 4, "GOOPY": 5, "SPIRAL": 1, "ADROIT": 3, "VIGOROUS": 8, "MOMENTUM": 5}
ACT_END = (17, 33, 48)


def act_of(floor, ends=None):
    """act of a floor from the run's own act ends (the state's `ends`: last floor of act 1 and act 2, as the page sends them; default 17 / 33). Training rows use each run's real act ends
    (make_snapshots.py), which decide the visible bosses and the Golden Compass floor correction, so the engine must too (2026-12-23: it used 17 / 33 whatever the page sent)."""
    e = list(ends or ACT_END[:2])[:2]
    return 1 + sum(floor > int(x) for x in e)


class Member:
    def __init__(self, path, dev):
        ck = torch.load(path, map_location="cpu", weights_only=False); cfg = ck["config"]
        self.vocab, self.cfg, self.dev = ck["vocab"], cfg, dev
        self.net = SetNet(ck["n_in"], len(self.vocab["cards"]), len(self.vocab["relics"]), cfg["d"], cfg["layers"], cfg["heads"], cfg["dropout"], pool=cfg["pool"], n_out=cfg["n_out"],
                          n_ench=len(c.ENCH_KINDS), n_ek=len(self.vocab["cards"]), n_era=cfg["n_era"], n_build=cfg["n_build"], ffn=cfg.get("ffn", "gelu"), read_ln=cfg.get("read_ln", False))
        self.net.load_state_dict(ck["state"])
        if ck.get("caps") is not None:
            self.net.set_caps(*ck["caps"])
        self.net.to(dev).eval()
        self.val_log_loss = float(ck["val_log_loss"]) if ck.get("val_log_loss") is not None else None
        self.features = cfg.get("features", "V12")   # V13 models also read the Dread flag


class EngineV12:
    def __init__(self, manifest=None):
        self.lock = threading.Lock()
        self.manifest = manifest or os.path.join(PROD, "ensemble.json")
        self.meta = json.load(open(self.manifest))
        dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
        self.members = [Member(os.path.join(os.path.dirname(self.manifest), p), dev) for p in self.meta["members"]]
        first = self.members[0]
        self.cfg, self.vocab, self.surv, self.dev = first.cfg, first.vocab, True, dev
        self.cards, self.relics, self.builds = self.vocab["cards"], self.vocab["relics"], self.vocab["builds"]
        vl = [m.val_log_loss for m in self.members if m.val_log_loss is not None]
        self.val_log_loss = float(np.mean(vl)) if vl else None
        cp = os.path.splitext(self.manifest)[0] + ".calibration.json"
        self.cal = json.load(open(cp)) if os.path.exists(cp) else None
        self.info = dict(candidate=self.meta.get("version", "12.0.0"))
        self.features = first.features; assert all(m.features == self.features for m in self.members)
        self.dread = self.features == "V13"   # the page may send dread: true; models before 13.0.0 have no such input and score the state as a standard run
        cp2 = os.path.join(ROOT, "data", "bench", "copy_caps.json")
        self.copy_caps = {}
        c.ench_table(); c.ench_table2()   # load the enchantment sidecars now, not on the first request

    def n_params(self):
        return sum(p.numel() for m in self.members for p in m.net.parameters())

    # ---- masks and boss variants
    def masks(self, s):
        """{act: True when that act's boss is masked (zero input) for the state's build and ascension}"""
        b, a = s.get("build") or DEFAULT_BUILD, int(s.get("ascension", 10))
        return {k: bool(boss_mask.masked(b, a, k)) for k in (1, 2, 3)}

    def boss_variants(self, s):
        """list of dicts {boss1, boss2, boss3, boss3b} to average over: acts up to the state's act, boss left unset and the cell not masked -> every boss of the act; masked -> '' (zero input)"""
        a, m, boss, asc = act_of(s["floor"], s.get("ends")), self.masks(s), s.get("boss") or {}, int(s.get("ascension", 10))
        bosses = c.BOSSES12
        choices = []
        for k in range(1, a + 1):
            if m[k]:
                choices.append([""])
            else:
                b = boss.get(f"act{k}")
                choices.append([b] if b in bosses[k - 1] else bosses[k - 1])
        out = []
        for combo in itertools.product(*choices):
            d = {f"boss{k + 1}": combo[k] for k in range(a)}
            d.update({f"boss{k}": "" for k in range(a + 1, 4)})
            if a >= 3 and asc >= 10:
                if m[3]:
                    out.append({**d, "boss3b": ""})
                else:
                    b2 = boss.get("act3b")
                    for x in ([b2] if b2 in bosses[2] and b2 != d["boss3"] else [y for y in bosses[2] if y != d["boss3"]]):
                        out.append({**d, "boss3b": x})
            else:
                out.append({**d, "boss3b": ""})
        return out

    def notes(self, s):
        m = self.masks(s); a = act_of(s["floor"], s.get("ends"))
        return [NOTE_MASK] if any(m[k] for k in range(1, a + 1)) else []

    # ---- rows
    def frame(self, states):
        """one-row-per-boss-variant DataFrame in the snapshot layout. The enchantments go through the training sidecar tables (compare_v1_v5._ENCH / _ENCH2) under the keys ui:<i>, so frame and
        design must run under self.lock (predict does): two requests at once overwrote each other's entries (2026-12-23). The keys are removed again after design."""
        rows, owner = [], []
        c.ench_table(); c.ench_table2()
        for i, s in enumerate(states):
            cards = [cid for cid, n in (s.get("cards") or {}).items() for _ in range(int(n))]
            ups = [cid for cid, n in (s.get("ups") or {}).items() for _ in range(int(n))]
            mx = min(max(s.get("max_hp", 75), 1), 200)
            tag = f"ui:{i}"
            ench = s.get("ench") or {}
            if ench:
                c._ENCH[tag], c._ENCH2[tag] = [], []
                for cid, lst in ench.items():
                    held = int((s.get("cards") or {}).get(cid, 0))
                    for k in lst[:held]:
                        kind, am = (k, ENCH_AMT.get(k, 1)) if isinstance(k, str) else (k[0], k[1])
                        c._ENCH[tag].append((cid, kind, 0)); c._ENCH2[tag].append((cid, kind, 0, float(am)))
            dread = int(bool(s.get("dread")))   # Dread mode (V13 input): every ascension modifier is on, so the run is ascension 10 whatever the page sends
            for v in self.boss_variants(dict(s, ascension=10) if dread else s):
                rows.append(dict(run_hash=tag if ench else "", character="CHARACTER." + s["character"], ascension=10 if dread else int(s.get("ascension", 10)), dread=dread, floor=int(s["floor"]), act=act_of(s["floor"], s.get("ends")),
                                 hp=min(max(s.get("hp", mx), 0), mx), max_hp=mx, gold=s.get("gold", 99), relics=tuple(s.get("relics", [])), cards=tuple(cards), ups=tuple(ups),
                                 build_id=s.get("build") or DEFAULT_BUILD, **v))
                owner.append(i)
        return pd.DataFrame(rows), np.array(owner)

    def predict(self, states, clamp=True, chunk=4096, calibrated=False):
        """-> list of [act 1 boss, act 2 boss, win] probabilities per state (bosses averaged, then members averaged, then the Platt layer when asked and available)"""
        with self.lock:
            try:
                df, owner = self.frame(states)
                X = c.design(df, self.features, self.vocab, "ann")
            finally:
                for i in range(len(states)):
                    c._ENCH.pop(f"ui:{i}", None); c._ENCH2.pop(f"ui:{i}", None)
            P = np.mean([ts.predict(m.net, self.dev, X, surv=True) for m in self.members], axis=0)
        P = np.stack([P[owner == i].mean(0) for i in range(len(states))])
        if calibrated and self.cal is not None:
            import calibration
            P = calibration.apply(P, self.cal)
        return P.tolist()
