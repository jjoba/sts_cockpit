"""Turns the text of an event option (data/defs/entities_eng/events.json) into the effect the cockpit can simulate.

parse(desc, names) -> dict with, when the option can be simulated ("sim": true):
  hp (signed), healPct, healFull, mhp (signed), gold (signed number, or "goldRange": [lo, hi] with "gold" = the sign), goldAll
  add: [[card id, copies]], addRelics: [relic id], loseRelics: [relic id], rm (cards you choose to remove), rmNamed: {"STRIKE": 2}, rmRandom
  up (cards you choose to upgrade), upRandom, downRandom, transform (cards you choose, random result), transformTo: card id (a starter you choose becomes this card)
  dup (duplicate the deck), pick: {take, of, rarity, pool} (choose `take` of `of` random cards), randCard: {type, cost, rarity, upgraded}, randRelic: {n, rarity}
  notes: things the text says that the model has no input for (potions, enchantments, fights ...), shown as "scored without ..."
and otherwise {"sim": false, "reason": "..."}.
Everything here is read from the game's own text; the numbers are the game's (a range stays a range, the page lets you type the real value).
"""
import re

nk = lambda s: re.sub(r"[^a-z0-9]", "", s.lower())
NUM = {"a": 1, "an": 1, "one": 1, "1": 1, "2": 2, "3": 3, "4": 4, "5": 5, "6": 6, "7": 7, "8": 8}
num = lambda s: NUM.get(s.lower()) if s.lower() in NUM else int(s)


def clean(s):
    return re.sub(r"\[/?[a-z_=0-9 ]+\]", "", s or "").replace("\n", " ").strip()


def rng(m, g1=1, g2=2):
    lo = int(m.group(g1))
    hi = int(m.group(g2)) if m.group(g2) else None
    return lo, hi


OTHER_CHAR = {"sim": False, "reason": "You obtain cards of another character; the model was trained on each character's own cards, so it cannot score them."}
OVERRIDE = {("COLORFUL_PHILOSOPHERS", k): {"sim": True, "randOther": {"own": k.lower(), "n": 3}, "notes": ["which three cards (an average over random cards of that class; the model saw few off-class cards, so read it with care)"]} for k in ("DEFECT", "FOOL", "IRONCLAD", "NECROBINDER", "REGENT", "SILENT")}
OVERRIDE.update({
    ("SLIPPERY_BRIDGE", "HOLD_ON_0"): {"sim": False, "reason": "It only re-rolls which card the other option removes; there is no result of its own to score."},
    ("RANWID_THE_ELDER", "GOLD"): {"sim": True, "gold": -100, "randRelic": {"n": 1, "rarity": None}, "notes": ["the amount of gold (100 is the option's title)"]},
    ("RANWID_THE_ELDER", "RELIC"): {"sim": True, "giveRelic": True, "randRelic": {"n": 2, "rarity": None}},
    ("RANWID_THE_ELDER", "POTION"): {"sim": True, "randRelic": {"n": 1, "rarity": None}, "notes": ["the potion you give"]},
    # the three doll relics are in the model's vocabulary: you get one at random, or the best of 2 / 3 offered by the model's own score
    ("DOLL_ROOM", "RANDOM"): {"sim": True, "relicPick": {"of": 1, "pool": ["RELIC.BING_BONG", "RELIC.DAUGHTER_OF_THE_WIND", "RELIC.MR_STRUGGLES"]}},
    ("DOLL_ROOM", "TAKE_SOME_TIME"): {"sim": True, "hp": -5, "relicPick": {"of": 2, "pool": ["RELIC.BING_BONG", "RELIC.DAUGHTER_OF_THE_WIND", "RELIC.MR_STRUGGLES"]}},
    ("DOLL_ROOM", "EXAMINE"): {"sim": True, "hp": -15, "relicPick": {"of": 3, "pool": ["RELIC.BING_BONG", "RELIC.DAUGHTER_OF_THE_WIND", "RELIC.MR_STRUGGLES"]}},
    ("TRIAL", "REJECT"): {"sim": False, "reason": "The game does not let you reject."},
    ("TEA_MASTER", "TEA_OF_DISCOURTESY"): {"sim": False, "reason": "It only adds Dazed to your next combat, which the model has no input for."},
    ("CRYSTAL_SPHERE", "UNCOVER_FUTURE"): {"sim": False, "reason": "Divining (a mini game that reveals upcoming rewards) is not an input of the model."},
    ("CRYSTAL_SPHERE", "PAYMENT_PLAN"): {"sim": False, "reason": "Divining and the Debt are not inputs of the model."},
    ("WAR_HISTORIAN_REPY", "UNLOCK_CAGE"): {"sim": True, "addRelics": ["RELIC.HISTORY_COURSE"], "notes": ["losing the Lantern Key"]},
})


def parse(desc, names, ev_id="", opt_id=""):
    """names = {"cards": {nk(name): id}, "relics": {nk(name): id}}"""
    if (ev_id, opt_id) in OVERRIDE:
        return OVERRIDE[(ev_id, opt_id)]
    d = clean(desc)
    if re.fullmatch(r"Trade one of your Relics for a random Relic\.?", d):
        return {"sim": True, "trade": True}   # the game shows which relic goes and which comes; the UI asks for both
    if opt_id.endswith("_LOCKED") or opt_id in ("NO_OPTIONS", "LOCKED") or d.startswith(("Requires", "You don't have", "You have no", "None of your", "Not enough")):
        return {"skip": True}
    fx, notes = {}, []
    low = d.lower()

    fought = bool(re.search(r"\bfight\b", low))   # a fight's damage and own rewards cannot be predicted; the sure part of the option (a heal, an upgrade, a relic) is still scored, saying so
    if fought:
        notes.append("the fight itself (damage taken, its other rewards)")

    # --- HP, max HP, gold
    for m in re.finditer(r"Gain (\d+) Max HP", d):
        fx["mhp"] = fx.get("mhp", 0) + int(m.group(1))
    for m in re.finditer(r"raise your Max HP by (\d+)", d, re.I):
        fx["mhp"] = fx.get("mhp", 0) + int(m.group(1))
    for m in re.finditer(r"Lose (\d+) Max HP", d):
        fx["mhp"] = fx.get("mhp", 0) - int(m.group(1))
    for m in re.finditer(r"(?:take|lose) (\d+) (?:damage|HP)\b", d, re.I):
        fx["hp"] = fx.get("hp", 0) - int(m.group(1))
    for m in re.finditer(r"Heal (\d+) HP", d):
        fx["hp"] = fx.get("hp", 0) + int(m.group(1))
    m = re.search(r"Heal (\d+)% Max HP", d)
    if m:
        fx["healPct"] = int(m.group(1))
    if re.search(r"Heal to full HP", d):
        fx["healFull"] = True
    m = re.search(r"Gain (\d+)(?:-(\d+))? Gold", d)
    if m:
        lo, hi = rng(m)
        fx["gold"] = lo
        if hi:
            fx["goldRange"] = [lo, hi]
    m = re.search(r"(?:Pay|Lose) (\d+)(?:-(\d+))? Gold", d)
    if m:
        lo, hi = rng(m)
        fx["gold"] = -lo
        if hi:
            fx["goldRange"] = [-hi, -lo]
    if re.search(r"Lose ALL of your Gold", d):
        fx["goldAll"] = True

    # --- cards in and out
    def resolve(name):
        k = nk(name.strip().rstrip("."))
        if k not in names["relics"] and k not in names["cards"] and "the" + k in names["relics"]:
            k = "the" + k   # the text says "the Chosen Cheese", the relic is named "The Chosen Cheese"
        if k in names["relics"]:
            return "relic", names["relics"][k]
        if k in names["cards"]:
            return "card", names["cards"][k]
        return None, None

    unresolved = []
    for m in re.finditer(r"Add (?:(\d+) |an? )?(.+?) to your Deck", d):
        n = int(m.group(1)) if m.group(1) else 1
        kind, cid = resolve(m.group(2))
        if kind == "card":
            fx.setdefault("add", []).append([cid, n])
        else:
            unresolved.append(m.group(2))
    for m in re.finditer(r"(?:Receive|Gain a) ([A-Z][A-Za-z' ]+?)(?:\.|$)", d):
        kind, cid = resolve(m.group(1))
        if kind == "card":
            fx.setdefault("add", []).append([cid, 1])
        elif m.group(1) not in ("Max", "Gold") and not re.match(r"(Colorless|Max|Gold)", m.group(1)) and kind is None and not re.search(r"Spoils Map", m.group(1)):
            unresolved.append(m.group(1))
    for m in re.finditer(r"Obtain (?!a random|an? upgraded|\d|1 random|the \d)(?:the )?([A-Z][A-Za-z' ]+?)(?:\.|$)", d):
        kind, cid = resolve(m.group(1))
        if kind == "relic":
            fx.setdefault("addRelics", []).append(cid)
        elif kind == "card":
            fx.setdefault("add", []).append([cid, 1])
        else:
            unresolved.append(m.group(1))
    for m in re.finditer(r"Lose (?:the )?([A-Z][A-Za-z' ]+?)(?:\.|$)", d):
        kind, cid = resolve(m.group(1))
        if kind == "relic":
            fx.setdefault("loseRelics", []).append(cid)

    m = re.search(r"Remove (\d+|a|1) cards? from your Deck", d, re.I)
    if m:
        fx["rm"] = num(m.group(1))
    m = re.search(r"Remove (\d+) (Strikes|Defends)", d)
    if m:
        fx["rmNamed"] = {m.group(2)[:-1].upper(): int(m.group(1))}
    if re.search(r"a random Card is removed", d):
        fx["rmRandom"] = 1
    m = re.search(r"Upgrade (\d+|a|1) random cards?", d, re.I)
    if m:
        fx["upRandom"] = num(m.group(1))
    else:
        m = re.search(r"Upgrade (\d+|a|1) cards?(?! random)", d, re.I)
        if m:
            fx["up"] = num(m.group(1))
    m = re.search(r"Downgrade (\d+|a|1) random cards?", d, re.I)
    if m:
        fx["downRandom"] = num(m.group(1))
    m = re.search(r"Choose 1 starter card to Transform into ([A-Z][A-Za-z' ]+?)\.", d)
    if m:
        kind, cid = resolve(m.group(1))
        if kind == "card":
            fx["transformTo"] = cid
    else:
        m = re.search(r"Transform (?:up to )?(\d+|a|1) cards?", d, re.I)
        if m:
            fx["transform"] = num(m.group(1))
        elif re.search(r"Choose a card to Transform", d):
            fx["transform"] = 1
    if re.search(r"Duplicate your Deck", d):
        fx["dup"] = True

    # --- random cards and relics
    m = re.search(r"Choose (\d+) of (\d+) random (Common )?cards to add to your Deck", d)
    if m:
        fx["pick"] = {"take": int(m.group(1)), "of": int(m.group(2)), "rarity": "Common" if m.group(3) else None, "pool": "character"}
    if re.search(r"Gain a Colorless card reward", d):
        fx["pick"] = {"take": 1, "of": 3, "rarity": None, "pool": "colorless"}
    m = re.search(r"Obtain a random (Power|0 cost card)", d)
    if m:
        fx["randCard"] = {"type": "Power"} if m.group(1) == "Power" else {"cost": 0}
    m = re.search(r"Obtain an Upgraded (Common|Uncommon|Rare) ([A-Za-z/]+)", d)
    if m:
        fx["randCard"] = {"rarity": m.group(1), "types": m.group(2).split("/"), "upgraded": True}
    m = re.search(r"Obtain (a|\d+|1) random (Common |Uncommon |Rare )?(?:forgotten )?Relics?", d, re.I)
    if m:
        fx["randRelic"] = {"n": num(m.group(1)), "rarity": (m.group(2) or "").strip() or None}
    m = re.search(r"Obtain (\d+) random Relics after 5 combats", d)
    if m:
        fx["randRelic"] = {"n": int(m.group(1)), "rarity": None}
        notes.append("the relics arrive after 5 combats")
    if re.search(r"forgotten (?:card|Relic) from the past", d):
        notes.append("the forgotten card" if "card" in d.split("forgotten")[1][:6] else "the 'forgotten' relic pool is treated as any relic")

    # --- things the model has no input for
    if re.search(r"Potions?\b", d):
        notes.append("potions")
    m = re.search(r"(?:Choose an? (Attack|Skill|Power) to )?Enchant\s+(?:(an?|\d+|up to \d+)\s+)?(Basic Strike or Defend|Attack|Skill|Power|card)?s?(\s+that Exhausts)?\s*with ([A-Z][A-Za-z' ]+?)(?: (\d+))?\.", d)
    if m and names.get("enchants", {}).get(nk(m.group(5))):
        ty, cnt, kind_t, exh, kname, amt = m.group(1), m.group(2) or "a", m.group(3), m.group(4), m.group(5), m.group(6)
        e = {"kind": names["enchants"][nk(kname)], "n": 1 if cnt in ("a", "an") else int(re.sub(r"\D", "", cnt))}
        if cnt.startswith("up to"):
            e["upTo"] = True
        t = ty or (kind_t if kind_t in ("Attack", "Skill", "Power") else None)
        if t:
            e["types"] = [t]
        if kind_t == "Basic Strike or Defend":
            e["basic"] = True
        if exh:
            e["exhaust"] = True
        if amt:
            e["amt"] = int(amt)
        fx["enchant"] = e
    elif re.search(r"Enchant", d):
        notes.append("enchantments")
    if re.search(r"Debt|Divine|Spoils Map|custom card|Doll Relics?|Trade one of your Relics|Serve as", d):
        notes.append(re.search(r"Debt|Divine|Spoils Map|custom card|Doll Relics?|Trade one of your Relics|Serve as", d).group(0).lower())
    if re.search(r"At the start of the next|next combat|each combat|draw 2 fewer", d, re.I):
        notes.append("its combat effects")
    if re.search(r"Choose (?:1 of \d|\d of \d) Doll", d):
        pass
    for u in unresolved:
        notes.append(f"{u} (not in the game data)")

    modelled = [k for k in fx if k not in ("goldRange",)]
    if not modelled:
        why = ", ".join(sorted(set(n for n in notes))) or "its effect"
        if fought:
            return {"sim": False, "reason": "It starts a fight: the damage you take and the rewards depend on the combat, which the model cannot predict."}
        return {"sim": False, "reason": f"The model has no input for {why}."}
    costs = names.get("costs", set())
    benefit = (fx.get("mhp", 0) > 0 or fx.get("hp", 0) > 0 or fx.get("healPct") or fx.get("healFull") or fx.get("gold", 0) > 0 or fx.get("addRelics") or fx.get("rm") or fx.get("rmNamed") or fx.get("up") or fx.get("upRandom")
               or fx.get("transform") or fx.get("enchant") or fx.get("transformTo") or fx.get("pick") or fx.get("randCard") or fx.get("randRelic") or fx.get("dup") or any(cid not in costs for cid, _ in fx.get("add", [])))
    unmodelled_benefit = [n for n in notes if n in ("enchantments", "its combat effects", "doll relics", "divine", "debt")]
    if unmodelled_benefit and not benefit:
        return {"sim": False, "reason": f"Only the cost is modelled; what you get ({', '.join(unmodelled_benefit)}) is not an input of the model, so a number would show only the downside."}
    out = {"sim": True, **fx}
    if notes:
        out["notes"] = sorted(set(notes))
    return out
