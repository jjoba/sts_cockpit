"""Which power cards cannot stack: the game's own StackType of each power (sts2.dll, read with il_dump.py), matched to the Power cards in the model vocabulary.

  /tmp/il/bin/python scripts/stack_check.py    # needs dnfile and dncil, see il_dump.py   ->  data/bench/power_stacking.json

PowerStackType is None = 0, Counter = 1 (a second application adds to the first), Single = 2 (a second application does nothing). A card maps to the power class named after it
(BARRICADE -> BarricadePower); cards that apply a shared stat power (Inflame -> Strength) are Counter. Single-stack cards whose play also does something else (Fan of Knives adds
Shivs, Seeking Edge forges) are listed but are not hard-capped: only their passive part is dead on a second copy. data/bench/hard_caps.json is made from the rest by hand.
"""
import contextlib, io, json, os, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import il_dump as il

names = [str(t.TypeName) for t in il.pe.net.mdtables.TypeDef.rows if str(t.TypeNamespace).endswith("Powers") and str(t.TypeName).endswith("Power")]
stack = {}
for n in names:
    b = io.StringIO()
    with contextlib.redirect_stdout(b):
        try:
            il.dump(n, "get_StackType")
        except Exception:
            pass
    m = re.search(r"ldc\.i4\.?(\w*)", b.getvalue())
    stack[n.lower()] = {"0": "None", "1": "Counter", "2": "Single"}.get(m.group(1), "unknown") if m else "unknown"
cards = json.load(open("data/defs/entities_eng/cards.json"))
voc = set(json.load(open("data/pretrain_vocab.json"))["cards"])
out = {}
for c in cards:
    if c["id"] in voc and c["type"] == "Power":
        v = stack.get(c["id"].replace("_", "").lower() + "power")
        if v is None:
            vs = {stack.get(p["power_key"].lower() + "power") for p in (c["powers_applied"] or [])}
            v = vs.pop() if len(vs) == 1 and None not in vs else "unmatched"
        out[c["id"]] = v
json.dump(out, open("data/bench/power_stacking.json", "w"), indent=1)
print({k: list(out.values()).count(k) for k in set(out.values())}, [k for k, v in out.items() if v == "Single"])
