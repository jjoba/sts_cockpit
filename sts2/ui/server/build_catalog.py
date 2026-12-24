"""Writes ui/server/data/catalog.json for the sts2 UI from data/defs/entities_eng, the model vocabulary and the production model's metrics.

  ../sts_cockpit_venv/bin/python -I ui/server/build_catalog.py

Cards / relics not in the model vocabulary are listed with in_model false (the model ignores them, the UI says so). Rebuild after a new model or a game patch (data/defs).
"""
import json, os, re, sys
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import event_fx

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
D = os.path.join(ROOT, "data", "defs", "entities_eng")
nk = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
load = lambda n: json.load(open(os.path.join(D, n)))


def clean(s):
    s = re.sub(r"\[star:(\d+)\]", lambda m: "★" * int(m.group(1)), s or "")
    s = re.sub(r"\[energy:(\d+)\]", lambda m: "⚡" * int(m.group(1)), s)
    return re.sub(r"\[/?[a-z_=0-9 ]+\]", "", s).replace("\n", " ").strip()


_ep = os.path.join(ROOT, "model_objects", "production", "ensemble.json")   # the vocabulary is the promoted ensemble's (its members share one), else the single model's
_vp = os.path.join(os.path.dirname(_ep), json.load(open(_ep))["members"][0]) if os.path.exists(_ep) else os.path.join(ROOT, "model_objects", "production", "current.pt")
ck = torch.load(_vp, map_location="cpu", weights_only=False)
vc, vr = set(ck["vocab"]["cards"]), set(ck["vocab"]["relics"])
cards, relics, chars, events = load("cards.json"), load("relics.json"), load("characters.json"), load("events.json")
cat = {"cards": [], "relics": [], "chars": {}, "events": [], "bosses": {}, "heads": ck["heads"]}
# Fresnel Lens ("whenever you add a card that gains Block to your Deck, Enchant it with Nimble 2"): which cards it hits. The defs `block` field (set when the card itself gains Block when played) matches the
# raw runs for 654 of 660 cards seen added after the lens (2026-12-20, every source): powers that give Block on a trigger never get Nimble (Shroud, Pillar of Creation have a block field), Fisticuffs and
# Entrench always do (no block field), Expect a Fight does since v0.111, Mad Science depends on the Tinker Time choice (38%) and is left out.
LENS_YES, LENS_NO = {"FISTICUFFS", "ENTRENCH"}, {"MAD_SCIENCE"}
lens = lambda c: c["id"] in LENS_YES or (c["id"] not in LENS_NO and c["type"] != "Power" and c.get("block") is not None)
for c in cards:
    if c["type"] in ("Quest",):
        continue
    cat["cards"].append(dict(id=c["id"], n=c["name"], type=c["type"], rar=c["rarity"], own=c["color"], cost=("X" if c["is_x_cost"] else c["cost"]), star=c["star_cost"],
                             desc=clean(c["description"]), up=bool(c.get("upgrade")), updesc=clean(c.get("upgrade_description") or ""), inm=c["id"] in vc, eternal="Eternal" in (c.get("keywords") or []), lens=lens(c)))
for r in relics:
    cat["relics"].append(dict(id="RELIC." + r["id"], n=r["name"], rar=r["rarity"].replace(" Relic", ""), own=r["pool"], desc=clean(r["description"]), inm=("RELIC." + r["id"]) in vr))
cid = {nk(c["id"]): c["id"] for c in cards}
rid = {nk(r["id"]): "RELIC." + r["id"] for r in relics}
rname = {r["id"]: r["name"] for r in relics}
for ch in chars:
    deck = {}
    for i in ch["starting_deck"]:
        deck[cid[nk(i)]] = deck.get(cid[nk(i)], 0) + 1
    cat["chars"][ch["id"]] = dict(name=ch["name"], blurb=ch["description"].replace("\n", " "), hp=ch["starting_hp"], gold=ch["starting_gold"], energy=ch["max_energy"], color=ch["id"].lower(),
                                  deck=deck, relics=[rid[nk(i)] for i in ch["starting_relics"]])
names = {"costs": {c["id"] for c in cards if c["type"] in ("Curse", "Status")}, "cards": {nk(c["name"]): c["id"] for c in cards}, "relics": {nk(r["name"]): "RELIC." + r["id"] for r in relics}}
names["enchants"] = {nk(e["name"]): e["id"] for e in load("enchantments.json")}   # enchantment names as the event texts write them
for e in events:
    opts = []
    for o in e.get("options") or []:
        fx = event_fx.parse(o["description"], names, e["id"], o["id"])   # what the page can simulate for this option, or why not (event_fx.py)
        if not fx.get("skip"):                                            # locked variants ("Requires 50 Gold") are not options you can pick
            opts.append(dict(t=o["title"], d=clean(o["description"]), fx=fx))
    if opts:
        cat["events"].append(dict(id=e["id"], n=e["name"], act=str(e["act"] or "any"), opts=opts))
cat["bosses"] = {"act1": [["Overgrowth", ["CEREMONIAL_BEAST_BOSS", "VANTOM_BOSS", "THE_KIN_BOSS"]], ["Underdocks", ["LAGAVULIN_MATRIARCH_BOSS", "SOUL_FYSH_BOSS", "WATERFALL_GIANT_BOSS"]]],
                 "act2": [["Hive", ["KAISER_CRAB_BOSS", "KNOWLEDGE_DEMON_BOSS", "THE_INSATIABLE_BOSS"]]], "act3": [["Glory", ["AEONGLASS_BOSS", "QUEEN_BOSS", "TEST_SUBJECT_BOSS"]], ["Glory, builds before v0.105.0", ["DOORMAKER_BOSS"]]]}
cat["bossNames"] = {m["id"] + "_BOSS": m["name"] for m in load("monsters.json") if m.get("type") == "Boss"}
cat["bossNames"]["THE_KIN_BOSS"] = "The Kin"
cat["bossNames"]["KAISER_CRAB_BOSS"] = "Kaiser Crab"
cat["bossNames"]["DOORMAKER_BOSS"] = "Doormaker"
cur = json.load(open(os.path.join(ROOT, "model_objects", "production", "current.json")))
HEADKEYS = ("rows", "mean_y", "mean_p", "log_loss", "auc", "ece", "brier", "precision", "recall", "f1")
heads_of = lambda ms, base={}: {m["head"]: {k: m.get(k, base.get(m["head"], {}).get(k)) for k in HEADKEYS} for m in ms if m["weighting"] == "every_state"}   # the ensemble bench has no base rate: same test rows, so take the single model's
cat["model"] = dict(name=cur["candidate"], reason=cur["reason"], data=cur["data"]["runs"], builds=len(cur["data"]["builds"]), finetune_from=cur["data"]["finetune_from"], heads=heads_of(cur["metrics"]))
ens_p = os.path.join(ROOT, "model_objects", "production", "ensemble.json")
if os.path.exists(ens_p):   # the promoted ensemble is the production model; the single-model slot (current.json) is what it is compared with
    ens = json.load(open(ens_p))
    ver = "V13" if "V13" in ens["members"][0] else "V12" if "V12" in ens["members"][0] else "V11" if "V11" in ens["members"][0] else "V9"
    base = cat["model"]["heads"]
    if "single_model_metrics" not in ens:   # a newer ensemble was scored on a newer test set than the single-model slot: no like-for-like comparison, and the base rate comes from the test file
        import pandas as pd
        t = pd.read_csv(os.path.join(ROOT, "data", "snapshots", "test_all.csv.gz"), usecols=["beat_act1_boss", "beat_act2_boss", "win"], keep_default_na=False)
        base = {h: {"mean_y": float(pd.to_numeric(t[h], errors="coerce").where(lambda v: v >= 0).mean())} for h in ("beat_act1_boss", "beat_act2_boss", "win")}
    cat["model"].update(name=ver + " ensemble, " + str(len(ens["members"])) + " seeds (mean of the members' probabilities)", reason=ens["reason"],
                        heads=heads_of(ens["metrics"], base), members=[os.path.basename(m)[:-3] for m in ens["members"]], promoted_at=ens.get("promoted_at"))
    if "single_model_metrics" in ens:
        cat["model"]["single"] = dict(name=cur["candidate"], heads=heads_of(cur["metrics"]))
# the enchantment kinds the V8 / V9 models have inputs for (compare_v1_v5.ENCH_KINDS), with what each does and which cards take it
KINDS = ["NIMBLE", "CLONE", "GLAM", "SWIFT", "SHARP", "TEZCATARAS_EMBER", "ADROIT", "GOOPY", "SPIRAL", "INSTINCT", "PERFECT_FIT", "STEADY", "CORRUPTED", "SOWN", "SOULS_POWER", "IMBUED", "VIGOROUS", "SLITHER",
         "ROYALLY_APPROVED", "MOMENTUM"]
en = {e["id"]: e for e in load("enchantments.json")}
cat["enchants"] = [dict(id=k, n=en[k]["name"], d=clean(en[k].get("description")), type=en[k].get("card_type") or "any") for k in KINDS if k in en]
cap = os.path.join(ROOT, "data", "bench", "copy_caps.json")
cat["copyCaps"] = json.load(open(cap)) if os.path.exists(cap) else {}
json.dump(cat, open(os.path.join(ROOT, "ui", "server", "data", "catalog.json"), "w"), ensure_ascii=False)
print(len(cat["cards"]), "cards", sum(c["inm"] for c in cat["cards"]), "in model;", len(cat["relics"]), "relics", sum(r["inm"] for r in cat["relics"]), "in model;", len(cat["events"]), "events")
