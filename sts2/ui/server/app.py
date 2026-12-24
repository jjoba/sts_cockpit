"""STS2 Cockpit UI server (standard library HTTP + torch for the model).

  ../sts_cockpit_venv/bin/python -I ui/server/app.py [port]        then open http://127.0.0.1:8766

GET  /api/catalog          cards, relics, characters, events, bosses, model metrics (ui/server/data/catalog.json)
GET  /api/models           production MLP + every set transformer in model_objects/runs (set_*.pt), with validation log loss
POST /api/predict          {states: [...], clamp: true, calibrated: false, model: id (default production)}  ->  {probs: [[act1 boss, act2 boss, win], ...]}   (see engine.py for a state)
GET  /api/saves, POST /api/saves {name, data}, POST /api/saves/delete {name}     (ui/server/data/saves/, one JSON each)
"""
import json, os, re, sys, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import threading
from engine import Engine, EnsembleEngine, list_models

WEB, DATA, SAVES = os.path.join(os.path.dirname(HERE), "web"), os.path.join(HERE, "data"), os.path.join(HERE, "data", "saves")
ENGINES, ELOCK = {}, threading.Lock()
REC = os.path.join(os.path.dirname(os.path.dirname(HERE)), "model_objects", "production", "recommended.json")


def recommended():
    """id of the recommended default model (model_objects/production/recommended.json), or production when the file or model is missing"""
    try:
        mid = json.load(open(REC))["id"]
        return mid if any(m["id"] == mid for m in list_models()) else "production"
    except Exception:
        return "production"   # model id -> Engine, loaded on first use (a model that is still being written fails to load and is retried next time)


def engine_for(mid):
    mid = mid or recommended()
    with ELOCK:
        known = {m["id"]: m for m in list_models()}
        if mid not in known:
            raise ValueError(f"unknown model {mid}")
        cf = os.path.splitext(known[mid]["path"])[0] + ".calibration.json"
        stamp = (max(os.path.getmtime(known[mid]["path"]), os.path.getmtime(os.path.join(os.path.dirname(known[mid]["path"]), "ensemble")) if known[mid]["kind"] == "ensemble" else 0), os.path.getmtime(cf) if os.path.exists(cf) else 0)   # a new calibration file reloads the engine too
        if mid not in ENGINES or ENGINES[mid][0] != stamp:   # reloads when the file was replaced
            if known[mid]["kind"] == "ensemble" and json.load(open(known[mid]["path"])).get("engine") == "v12":   # V12 manifests (build input, boss mask) run on engine_v12.py
                from engine_v12 import EngineV12
                ENGINES[mid] = (stamp, EngineV12(known[mid]["path"]))
            else:
                ENGINES[mid] = (stamp, EnsembleEngine(known[mid]["path"]) if known[mid]["kind"] == "ensemble" else Engine(known[mid]["path"]))
        return ENGINES[mid][1]


def cal_summary(e):
    """what the page shows about the Platt layer of a model: availability and the expected gain on the test runs (scripts/calibration.py)"""
    if getattr(e, "cal", None) is None:
        return dict(available=False)
    return dict(available=True, created=e.cal.get("created"), fit_on=e.cal.get("fit_on"), heads={h: dict(a=e.cal["heads"][h]["a"], b=e.cal["heads"][h]["b"], **{k: v for k, v in e.cal["expected_gain_on_test"][h].items()}) for h in e.cal["heads"]})


def model_list():
    out = []
    for m in list_models():
        try:
            e = engine_for(m["id"])
        except Exception as ex:
            continue   # unreadable (still being saved)
        cfg = e.cfg if hasattr(e, "cfg") else {}
        feat = cfg.get("features", "V6")
        rec = m["id"] == recommended()
        tag = f" · {feat}" + (", survival head" if e.surv else "")
        if m["kind"] == "set":
            label = f"Set transformer d{cfg.get('d')} x {cfg.get('layers')} layers" + (f", {cfg['pool']} pool" if cfg.get("pool", "mean") != "mean" else "") + tag
            out.append(dict(id=m["id"], kind="set", label=label, val=e.val_log_loss, saved=m.get("mtime"), params=e.n_params(), features=feat, recommended=rec))
        elif m["kind"] == "ensemble" and hasattr(e, "builds"):   # V12: version from the registry-style label in the manifest
            out.append(dict(id=m["id"], kind="ensemble", label=f"{'Production' if m['id'] == 'production' else 'Candidate'} ensemble {e.meta.get('version', '12.0.0')}, {len(e.members)} x set transformer d{cfg.get('d')} x {cfg.get('layers')}, build input", val=e.val_log_loss, params=e.n_params(), features=getattr(e, "features", "V12"), recommended=rec,
                            members=[os.path.basename(p) for p in e.meta["members"]], version=e.meta.get("version"), builds=True, promoted_at=e.meta.get("promoted_at"), reason=e.meta.get("reason"), metrics=e.meta.get("metrics"), bench=e.meta.get("bench")))
        elif m["kind"] == "ensemble":
            n = len(e.members)
            import re
            ver = (re.search(r"_(V\d+c?)_", os.path.basename(e.manifest and json.load(open(e.manifest))["members"][0])) or [None, feat])[1]   # data/version label from the member file name (the feature set stays "V9")
            out.append(dict(id=m["id"], kind="ensemble", label=f"{'Production' if m['id'] == 'production' else 'Previous'} ensemble ({ver}), {n} x set transformer d{cfg.get('d')} x {cfg.get('layers')}, {n}x compute", val=e.val_log_loss, params=e.n_params(), features=feat, recommended=rec, members=[os.path.basename(p) for p in e.meta["members"]], promoted_at=e.meta.get("promoted_at"), reason=e.meta.get("reason"), metrics=e.meta.get("metrics"), bench=e.meta.get("bench")))
        elif m["id"] == "production-single":
            out.append(dict(id=m["id"], kind="set", label=f"Production single model, set transformer d{cfg.get('d')} x {cfg.get('layers')} ({feat})", val=e.val_log_loss, params=e.n_params(), features=feat, recommended=rec))
        elif m["id"] == "production":
            kind = "set" if cfg.get("arch") == "set" else "mlp"
            what = f"set transformer d{cfg.get('d')} x {cfg.get('layers')}, {cfg.get('pool', 'mean')} pool" if kind == "set" else "MLP"
            out.append(dict(id="production", kind=kind, label=f"Production {what} ({e.info['candidate'].split('_')[0]}{', survival head' if e.surv else ''})", val=e.val_log_loss, params=e.n_params(), features=feat, recommended=rec))
        else:
            out.append(dict(id=m["id"], kind="mlp", label=f"MLP width {cfg.get('width')} x {cfg.get('depth')} layers" + tag, val=e.val_log_loss, saved=m.get("mtime"), params=e.n_params(), features=feat, recommended=rec))
    for o in out:
        o["calibration"] = cal_summary(engine_for(o["id"]))
    return out


ENGINE = engine_for("production")
CATALOG = open(os.path.join(DATA, "catalog.json"), "rb").read()
TYPES = {".html": "text/html; charset=utf-8", ".js": "text/javascript", ".css": "text/css", ".png": "image/png", ".svg": "image/svg+xml"}
safe = lambda n: re.sub(r"[^A-Za-z0-9 _.-]", "_", n)[:80]


class H(BaseHTTPRequestHandler):
    def send(self, code, body, ctype="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        p = self.path.split("?")[0]
        if p == "/api/models":
            return self.send(200, {"models": model_list(), "recommended": recommended()})
        if p == "/api/builds":   # V12: the game builds the model knows, and per build the first ascension with a trusted boss in each act (scripts/boss_mask.py); the page shows the note when the chosen ascension is below it
            import boss_mask
            from engine_v12 import DEFAULT_BUILD
            e = engine_for("production")
            known = getattr(e, "builds", [])
            allb = sorted(set(known) | {DEFAULT_BUILD}, key=lambda b: [int(x) for x in b[1:].split(".")])
            return self.send(200, {"builds": allb, "default": DEFAULT_BUILD, "min_ascension": {b: [boss_mask.min_ascension(b, k) for k in (1, 2, 3)] for b in allb},
                                   "note": "Not enough confidence at this build or ascension for boss-specific adjustments."})
        if p == "/api/catalog":
            return self.send(200, CATALOG)
        if p == "/api/saves":
            os.makedirs(SAVES, exist_ok=True)
            out = []
            for f in sorted(os.listdir(SAVES)):
                if f.endswith(".json"):
                    out.append(dict(name=f[:-5], data=json.load(open(os.path.join(SAVES, f))), saved=os.path.getmtime(os.path.join(SAVES, f))))
            return self.send(200, {"saves": out})
        f = os.path.normpath(os.path.join(WEB, "index.html" if p == "/" else p.lstrip("/")))
        if os.path.commonpath([f, WEB]) != WEB or not os.path.isfile(f):   # inside ui/web only (a prefix check also let ui/web<anything>/ through)
            return self.send(404, {"error": "not found"})
        self.send(200, open(f, "rb").read(), TYPES.get(os.path.splitext(f)[1], "application/octet-stream"))

    def do_POST(self):
        try:
            body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
            if self.path == "/api/predict":
                t = time.time()
                probs = engine_for(body.get("model")).predict(body["states"], clamp=body.get("clamp", True), calibrated=bool(body.get("calibrated", False)))
                return self.send(200, {"probs": probs, "ms": round((time.time() - t) * 1000)})
            if self.path == "/api/saves":
                os.makedirs(SAVES, exist_ok=True)
                json.dump(body["data"], open(os.path.join(SAVES, safe(body["name"]) + ".json"), "w"))
                return self.send(200, {"ok": True})
            if self.path == "/api/saves/delete":
                f = os.path.join(SAVES, safe(body["name"]) + ".json")
                if os.path.exists(f):
                    os.remove(f)
                return self.send(200, {"ok": True})
            self.send(404, {"error": "not found"})
        except Exception as e:  # report to the page instead of dropping the connection
            self.send(400, {"error": f"{type(e).__name__}: {e}"})

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8766
    print(f"STS2 Cockpit on http://127.0.0.1:{port}")
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
