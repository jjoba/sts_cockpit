/* STS2 Cockpit client. All numbers come from POST /api/predict (the production model); nothing here is faked. */
const $ = s => document.querySelector(s), $$ = s => [...document.querySelectorAll(s)];
function getSync(url) { const x = new XMLHttpRequest(); x.open("GET", url, false); x.send(); if (x.status != 200) throw new Error(url + " " + x.status); return JSON.parse(x.responseText) }
let CAT; try { CAT = getSync("/api/catalog") } catch (e) { document.body.innerHTML = '<p style="padding:24px;font:16px system-ui;color:#eee">Could not reach the STS2 Cockpit server. Start it with <code>../sts_cockpit_venv/bin/python -I ui/server/app.py</code> from the sts2 folder, then reload.</p>'; throw e }
const CARD = {}, RELIC = {}; CAT.cards.forEach(c => CARD[c.id] = c); CAT.relics.forEach(r => RELIC[r.id] = r);
// relic texts changed by a game patch newer than the card and relic data (data/defs is v0.111.0), fixed here from what the game shows. Distinguished Cape (seen in v0.115.0): no Max HP loss, 2 random Curses and 3 Apparitions
const nk = s => s.toLowerCase().replace(/[^a-z0-9]/g, "");
const BYNAME = {}, RBYNAME = {}; CAT.cards.forEach(c => BYNAME[nk(c.n)] = BYNAME[nk(c.n)] || c); const rkey = s => nk(s) + (/\?+\s*$/.test(s) ? "?" : ""); // "Venerable Tea Set???" (the fake event relic) is a different relic from "Venerable Tea Set"
CAT.relics.forEach(r => RBYNAME[rkey(r.n)] = r);
const ENCH = Object.fromEntries((CAT.enchants || []).map(e => [e.id, e])), EBYNAME = Object.fromEntries((CAT.enchants || []).map(e => [nk(e.n), e]));
const CHARS = ["IRONCLAD", "SILENT", "DEFECT", "REGENT", "NECROBINDER", "FOOL"], CHCOL = { IRONCLAD: "#d4604a", SILENT: "#5fb872", DEFECT: "#4f97dd", REGENT: "#e8933f", NECROBINDER: "#a97bd8", FOOL: "#e0c24a" };
const PAL = { ironclad: "#d4604a", silent: "#5fb872", defect: "#4f97dd", regent: "#e8933f", necrobinder: "#a97bd8", fool: "#e0c24a", colorless: "#b9b2a4", curse: "#8a7a8a", status: "#8a8a6a", event: "#d8b25a", token: "#b9b2a4" };
const BOSS_FLOORS = [17, 33, 48], MAXF = 53, THEMES = ["Overgrowth / Underdocks", "Hive", "Glory"];
const act = f => f <= S.ends[0] ? 1 : f <= S.ends[1] ? 2 : 3;   // act lengths vary per run (S.ends = last floor of act 1 and act 2); act 3 is taken as 15 floors
const COMPASS = "RELIC.GOLDEN_COMPASS";   // Golden Compass (act-2 Ancient): act 2 gets 18 map points instead of 16, so it ends on floor 35 and every later floor moves by 2
const syncCompass = () => {   // holding the compass moves the end of act 2 (33 <-> 35) unless the user typed another value
  const has = S.relics.includes(COMPASS);
  if (S.compassSeen !== undefined && has != S.compassSeen) { if (has && S.ends[1] == 33) S.ends[1] = 35; else if (!has && S.ends[1] == 35) S.ends[1] = 33 }
  S.compassSeen = has
};
const syncEnds = () => { syncCompass(); BOSS_FLOORS[0] = S.ends[0]; BOSS_FLOORS[1] = S.ends[1]; BOSS_FLOORS[2] = S.ends[1] + (S.asc >= 10 ? 16 : 15) };   // A10: two act-3 bosses back to back, one floor longer
const pct = x => (x * 100).toFixed(1) + "%", sgn = d => (d >= 0 ? "+" : "") + d.toFixed(1), cls = d => d >= 0 ? "up" : "dn";
const lg = p => Math.log(Math.max(p, 1e-9));
const RARC = { Basic: "basic", Common: "common", Uncommon: "uncommon", Rare: "rare", Ancient: "ancient", Curse: "curse", Event: "event", Status: "status" };
const TG = { Attack: "⚔", Skill: "◈", Power: "✦" };
const bname = id => CAT.bossNames[id] || id;
const colorOf = () => CAT.chars[S.ch].color;

/* ---- run state */
const S = { ch: "IRONCLAD", deck: [], relics: [], floor: 1, hp: 80, mhp: 80, gold: 99, asc: 10, dread: false, build: "", boss: { act1: "", act2: "", act3: "", act3b: "" }, tab: "Add card", pool: false, view: "cards",
  offers: { card: [], relic: [], ancient: [], shop: [] }, ev: 0, evfx: {}, ends: [17, 33], ench: {} };
let hist = [], gen = 0, inflight = 0;
const snap = () => JSON.stringify({ ch: S.ch, deck: S.deck, relics: S.relics, floor: S.floor, hp: S.hp, mhp: S.mhp, gold: S.gold, boss: S.boss, ends: S.ends, compassSeen: S.compassSeen, asc: S.asc, dread: !!S.dread, build: S.build, ench: S.ench });
function pushHist() { hist.push(snap()); if (hist.length > 100) hist.shift() }
const WEARY_ASC = 2;   // ascension 2, "Weary Traveler": Ancients only heal 80% of your missing HP. A run starts at 0 HP and Neow heals it, so from A2 you leave floor 1 at floor(80% of max HP) (64/80 Ironclad); the raw runs show it (98% of A2+ runs, against full HP at A0-A1)
const startHp = (mhp, asc = S.asc) => asc >= WEARY_ASC ? Math.floor(mhp * 0.8) : mhp;
const BANE_ASC = 5;   // ascension 5, "Ascender's Bane": every run starts Cursed with it (it is in the floor-1 deck of every training run from A5)
function resetRun(ch = S.ch) { S.ch = ch; const C = CAT.chars[ch]; S.deck = Object.entries(C.deck).map(([id, c]) => ({ id, c, u: 0 })); if (S.asc >= BANE_ASC) S.deck.push({ id: "ASCENDERS_BANE", c: 1, u: 0 }); S.relics = [...C.relics]; S.floor = 1; S.mhp = C.hp; S.hp = startHp(C.hp); S.gold = C.gold; S.boss = { act1: "", act2: "", act3: "", act3b: "" }; S.ends = [17, 33]; S.compassSeen = false; S.glamNext = false; S.ench = {}; S.offers = { card: [], relic: [], ancient: [], shop: [] }; hist = [] }
const startState = (ch = S.ch) => { const C = CAT.chars[ch]; return stateOf([...Object.entries(C.deck).map(([id, c]) => ({ id, c, u: 0 })), ...(S.asc >= BANE_ASC ? [{ id: "ASCENDERS_BANE", c: 1, u: 0 }] : [])], C.relics, { floor: 1, hp: startHp(C.hp), mhp: C.hp, gold: C.gold }, ch) };
function mutate(fn) { pushHist(); fn(); renderRun() }

/* ---- deck ops (pure) */
const cl = d => d.map(e => ({ ...e }));
/* Enchantments (V8 / V9 models). S.ench = {card id: [kind, ...]}, one entry per enchanted copy; a what-if adds `enx` (same shape). Entries beyond the copies a deck holds are dropped, so removing a card drops its
   enchantments. An enchantment kind applies to the card types in CAT.enchants. The model reads the kind counts and which kind sits on which card (V9); V6 / V7 models ignore them. */
const enchOk = (kind, cid) => { const e = ENCH[kind]; return !!e && CARD[cid].type != "Curse" && (e.type == "any" || e.type.split(/,\s*/).includes(CARD[cid].type)) };   // curses can never be enchanted, whatever the enchantment says
const en = x => typeof x == "string" ? { k: x, up: false } : Array.isArray(x) ? { k: x[0], a: x[1], up: false } : x;   // an enchantment entry: kind, amount (optional), whether it sits on an upgraded copy
const enOut = x => { x = en(x); return x.a ? [x.k, x.a] : x.k };
const enchEntries = id => (S.ench[id] || []).map(en);
const enchState = (deck, extra, base) => { const copies = {}, out = {}; deck.forEach(e => copies[e.id] = (copies[e.id] || 0) + e.c); for (const src of [base || S.ench, extra || {}]) for (const [id, ks] of Object.entries(src)) for (const k of ks) { if (!copies[id]) continue; const a = out[id] = out[id] || []; if (a.length < copies[id]) a.push(enOut(k)) } return Object.keys(out).length ? { ench: out } : {} };
const mergeEnch = ex => { for (const [id, ks] of Object.entries(ex || {})) S.ench[id] = enchEntries(id).concat(ks.map(x => ({ ...en(x), up: false }))) };
const enchName = k => { k = en(k); return ENCH[k.k]?.n || k.k };
const ENCH_CAVEAT = "What an enchantment adds in these scores is an association in past runs (it includes why players got it: events with a cost, Ancient options), not what it does in a fight.";
/* Eternal cards (Folly...) cannot be removed by any effect, and neither can a copy enchanted with Tezcatara's Ember, which gives the card Eternal. */
const eternalCopies = (id, up) => enchEntries(id).filter(x => x.k == "TEZCATARAS_EMBER" && !!x.up == !!up).length;
const rmTiles = d => tiles(d).filter(t => !CARD[t.id].eternal).map(t => ({ ...t, n: t.n - Math.min(t.n, eternalCopies(t.id, t.up)) })).filter(t => t.n > 0);
const addCard = (d, id, up = false) => { d = cl(d); const e = d.find(x => x.id == id); e ? (e.c++, e.u += up ? 1 : 0) : d.push({ id, c: 1, u: up ? 1 : 0 }); return d };
const removeOne = (d, id, up) => { d = cl(d); const e = d.find(x => x.id == id); if (!e) return d; e.c--; if (up) e.u--; return d.filter(x => x.c > 0) };
const downgradeOne = (d, id) => { d = cl(d); const e = d.find(x => x.id == id); if (e && e.u > 0) e.u--; return d };
const upgradeOne = (d, id) => { d = cl(d); d.find(x => x.id == id).u++; return d };
/* the deck as the page shows it: like upgrades, enchanted copies are cards of their own (id, up, ek = the enchantment kind). Enchantments sit on plain copies first, on upgraded ones when none is left. */
function deckTiles(d) {
  const out = [];
  for (const e of d) {
    let pl = e.c - e.u, upg = e.u; const g = new Map();
    for (const x of enchEntries(e.id).slice(0, e.c)) { let up = !!x.up; if (up && upg <= 0) up = false; if (!up && pl <= 0) up = true; if (up && upg <= 0) continue; if (up) upg--; else pl--; const key = (up ? 1 : 0) + "|" + x.k; g.set(key, (g.get(key) || 0) + 1) }
    if (pl > 0) out.push({ id: e.id, up: false, n: pl, ek: "" }); if (upg > 0) out.push({ id: e.id, up: true, n: upg, ek: "" });
    for (const [key, n] of g) { const [u, k] = key.split("|"); out.push({ id: e.id, up: u == "1", n, ek: k }) }
  }
  return out
}
const enchWithout = t => { const o = {}; for (const [id, l] of Object.entries(S.ench)) o[id] = l.map(en); const l = o[t.id] || [], i = l.findIndex(x => x.k == t.ek && !!x.up == t.up), j = i >= 0 ? i : l.findIndex(x => x.k == t.ek); if (j >= 0) l.splice(j, 1); return o };
const tiles = d => d.flatMap(e => [e.c - e.u > 0 ? { id: e.id, up: false, n: e.c - e.u } : null, e.u > 0 ? { id: e.id, up: true, n: e.u } : null].filter(Boolean));
/* Fresnel Lens: "whenever you add a card that gains Block to your Deck, Enchant it with Nimble 2". Every scored state holding the lens gives each copy added to your deck (any copy beyond your current deck: card
   rewards, shop, events, relic and simulated rewards) of a card flagged `lens` in the catalog (build_catalog.py, checked against the raw runs: 89 of 89 cards seen with Nimble after the lens) Nimble 2, unless that
   copy is already given another enchantment in the same option (a typed @enchantment, Silken Tress Glam). Apply does the same (lensApply). Cards you type into the deck yourself are left as you enter them. */
const LENS = "RELIC.FRESNEL_LENS";
const lensAdds = deck => { const now = {}; S.deck.forEach(e => now[e.id] = (now[e.id] || 0) + e.c); const add = {}; deck.forEach(e => { if (CARD[e.id] && CARD[e.id].lens) add[e.id] = (add[e.id] || 0) + e.c }); for (const id in add) { add[id] -= now[id] || 0; if (add[id] <= 0) delete add[id] } return add };
function lensEnx(deck, relics, enx) {
  if (!relics.includes(LENS) || deck === S.deck) return enx;
  const add = lensAdds(deck); if (!Object.keys(add).length) return enx;
  const out = { ...(enx || {}) }; for (const [id, n] of Object.entries(add)) { const k = n - Math.min(n, (enx && enx[id] || []).length); if (k > 0) out[id] = [...(out[id] || []), ...Array(k).fill(["NIMBLE", 2])] } return out
}
const lensApply = (deck0, ench0) => { if (!S.relics.includes(LENS)) return; const now = {}; deck0.forEach(e => now[e.id] = (now[e.id] || 0) + e.c); const ex = {};
  S.deck.forEach(e => { const c = CARD[e.id]; if (!c || !c.lens) return; const tot = S.deck.filter(x => x.id == e.id).reduce((a, x) => a + x.c, 0), n = tot - (now[e.id] || 0) - ((S.ench[e.id] || []).length - (ench0[e.id] || []).length); if (n > 0 && !ex[e.id]) ex[e.id] = Array(n).fill(["NIMBLE", 2]) });
  mergeEnch(ex) };
function stateOf(deck = S.deck, relics = S.relics, o = {}, ch = S.ch) {
  const cards = {}, ups = {}; [...deck].sort((a, b) => a.id < b.id ? -1 : 1).forEach(e => { cards[e.id] = (cards[e.id] || 0) + e.c; if (e.u) ups[e.id] = (ups[e.id] || 0) + e.u });
  const boss = {}; for (const k of ["act1", "act2", "act3", "act3b"]) if (S.boss[k]) boss[k] = S.boss[k];
  return { character: ch, floor: o.floor ?? S.floor, cards, ups, relics: [...relics].sort(), hp: o.hp ?? S.hp, max_hp: o.mhp ?? S.mhp, gold: o.gold ?? S.gold, ascension: S.dread ? 10 : S.asc, dread: S.dread || undefined, build: S.build || undefined, boss, ...enchState(deck, o.ench0 ? o.enx : lensEnx(deck, relics, o.enx), o.ench0), ends: [S.ends[0], S.ends[1] + (relics.includes(COMPASS) && !S.relics.includes(COMPASS) ? 2 : 0)] }
}
/* ---- scoring with a cache; unknown states are fetched in batches */
const cache = new Map();
let OPT = { traj: false, ...JSON.parse(localStorage.getItem("sts2opts") || "{}") };   // Options page: optional charts
/* BLEND = the weight on the nearest boss head when options are ranked (0 = the win head only, 1 = the nearest boss only). Default 0: on V12 the win head ranks options best (analyses/sts2_v12_head_blend.py). Options page. */
let BLEND = OPT.blend == null ? 0 : Math.max(0, Math.min(1, +OPT.blend));
let MODEL = localStorage.getItem("sts2model") || "", MODELS = [], EXTRAP = localStorage.getItem("sts2extrap") != "0", CAL = localStorage.getItem("sts2cal") != "0";   // CAL: apply the Platt layer of the model when it has one (default on)
   // extra copies beyond the training data: scored (extrapolated) or dropped
const modelLabel = m => `${m.recommended ? "★ recommended · " : ""}${m.label}${m.kind == "set" ? " · " + m.id.replace("set_V6_fliphard_", "").replace(/_s0_1126$/, "") : ""}${m.val ? " · val " + m.val.toFixed(4) : ""}`;
async function loadModels() {
  let rec = "production";
  try { const j = await (await fetch("/api/models")).json(); MODELS = j.models; rec = j.recommended || rec } catch (e) { return }
  if (!MODELS.some(m => m.id == MODEL)) MODEL = rec;   // no saved choice (or it vanished): the recommended model
  $("#modelSel").innerHTML = MODELS.map(m => `<option value="${m.id}" ${m.id == MODEL ? "selected" : ""}>${modelLabel(m)}</option>`).join("");
  renderCalNote();
  if ($("#p-models").classList.contains("on")) renderModels()
}
/* Options page: what the Platt layer of the selected model is expected to gain (scripts/calibration.py: fitted on validation runs, scored on the test runs) */
function renderCalNote() {
  const el = $("#calNote"); if (!el) return;
  const m = MODELS.find(x => x.id == MODEL), c = m && m.calibration;
  if (!c || !c.available) { el.textContent = "The selected model has no calibration file, so this option does nothing for it. Promoted models get one automatically (scripts/calibration.py)."; return }
  const n = { beat_act1_boss: "act 1 boss", beat_act2_boss: "act 2 boss", win: "win" }, f = v => v.toFixed(4), pc = v => (v * 100).toFixed(1);
  const g0 = c.heads.win.before.gap, why = g0 > 0.003
    ? "This model was trained with abandoned runs left out of the targets (counted as unknown), so its raw probabilities run high: they sit " + pc(g0) + " points above the rate of finished runs on the test runs. This layer (a slope and an offset on the log-odds of each probability, fitted on finished validation runs) moves them down to \"win if you play the run out\"."
    : g0 < -0.003 ? "This model was trained with abandoned runs counted as losses, so its raw probabilities mean \"win, abandoning included\" and sit " + pc(-g0) + " points below what finished runs achieve. This layer (a slope and an offset on the log-odds of each probability, fitted on finished validation runs) moves them up to \"win if you play the run out\"."
    : "This model's raw probabilities are already close to the finished-run rate; the layer (a slope and an offset on the log-odds, fitted on finished validation runs) only fine-tunes them.";
  el.innerHTML = why + " The test runs are finished runs only, and players who abandon a run probably leave ones that are going badly, so even the calibrated numbers lean optimistic for live play. Expected gain on held-out test runs (the newest 15%, finished runs only, not used for the fit), every state: " +
    Object.entries(c.heads).map(([k, h]) => `<br>${n[k]}: log loss ${f(h.before.log_loss)} → ${f(h.after.log_loss)} (${h.log_loss_gain >= 0 ? "−" : "+"}${f(Math.abs(h.log_loss_gain))} ± ${f(h.log_loss_gain_se)}), mean error ${h.before.gap >= 0 ? "+" : ""}${pc(h.before.gap)} → ${h.after.gap >= 0 ? "+" : ""}${pc(h.after.gap)} pts, ECE ${f(h.before.ece)} → ${f(h.after.ece)}`).join("") +
    `<br>It shifts every probability by a point or two and leaves the ranking of options almost unchanged, so What if differences move little. Fitted ${c.created}.`
}
/* floor 1 is scored in the form of the training rows (2026-12-19): a floor 1 row is the run before Neow, with NO relics (not even the starter relic) and full HP; relics and the post-Neow HP appear from
   floor 2. Sending the starter relic and 64/80 HP on floor 1 gave a state the model never saw (A10 Ironclad starter, 12.9.2: 16.4% win against 20.7% in the training form, observed 18.1%). Applied here, on the
   floor that is actually scored, so an offer taken on floor 1 (scored on floor 2, AHEAD) keeps its relics. */
const trainForm = s => s.floor <= 1 && s.hp > 0 ? { ...s, relics: [], hp: s.max_hp } : s;
async function scoreMany(states) {
  states = states.map(trainForm);
  const dead = [0, 0, 0];   // 0 HP is a dead run: the model never saw one (snapshots are taken on arriving at a floor), so it is scored 0 without asking it
  const keys = states.map(s => MODEL + "|" + EXTRAP + "|" + CAL + "|" + JSON.stringify(s)), seen = new Set(), miss = [];
  keys.forEach((k, i) => { if (states[i].hp <= 0) return; if (!cache.has(k) && !seen.has(k)) { seen.add(k); miss.push([k, states[i]]) } });
  if (miss.length) { inflight++; $("#thinking").style.display = ""; try { for (let i = 0; i < miss.length; i += 300) { const part = miss.slice(i, i + 300), r = await fetch("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ states: part.map(p => p[1]), clamp: !EXTRAP, calibrated: CAL, model: MODEL }) }), j = await r.json(); if (!r.ok) throw new Error(j.error || r.status); part.forEach((p, n) => cache.set(p[0], j.probs[n])) } $("#apiErr").style.display = "none" } catch (e) { const el = $("#apiErr"); el.textContent = "Scoring failed: " + e.message; el.style.display = ""; throw e } finally { if (!--inflight) $("#thinking").style.display = "none" } }
  return keys.map((k, i) => states[i].hp <= 0 ? dead : cache.get(k))
}
const nearAt = f => f <= S.ends[0] ? 0 : f <= S.ends[1] ? 1 : null, near = () => nearAt(S.floor), FLAG = 0.005;
/* The model is trained on the state ON ARRIVING at a floor (make_snapshots.py): a card, relic, upgrade or purchase gained on floor N is held from floor N + 1, and HP and gold are the end-of-floor values. So every What if
   option, and the baseline it is compared with, is scored as the state you carry into the NEXT floor (AHEAD = 1), against the boss that comes next from there. Scoring it at floor N with the item already held is a state no
   training row has. The hero number and the deck badges stay the arrival state at the floor you are on. See scripts/floor_offset_check.py. */
/* The Ancient at the start of acts 2 and 3 (the floor after each act boss) heals you: to full HP at A0-A1, 80% of missing HP (rounded down) from A2. Raw runs (12-11 to 12-18 pull): A0-1 96% end that floor at
   full HP, A2+ 90-97% heal exactly floor(0.8 x missing). The training row of the next floor carries the healed HP, so the Ancient tab scores its offers and No change at it. null: not an Ancient floor, or nothing to heal. */
const ancientHeal = () => { if ((S.floor != S.ends[0] + 1 && S.floor != S.ends[1] + 1) || S.hp <= 0 || S.hp >= S.mhp) return null; const miss = S.mhp - S.hp; return S.hp + (S.asc >= WEARY_ASC ? Math.floor(miss * 0.8) : miss) };
let HEADV = [0, 0, 0];   // the headline numbers (act 1 boss, act 2 boss, win) as shown; set by renderRun
const AHEAD = 1, nearO = () => nearAt(S.floor + AHEAD), bossFloors = () => [S.ends[0], S.ends[1], S.ends[1] + (S.asc >= 10 ? 16 : 15)],
  /* Pantograph (heal 25 HP at the start of each boss fight) is NOT added to the HP (removed 2026-12-21). The training rows hold the arrival HP with the Pantograph token, so the model already counts the heal:
     12.9.3, Ironclad floor 17, act 1 boss: 36 HP with Pantograph 73.7% against 61 HP without 70.7%. Adding 25 counted it twice and pushed Rest into the flat top of the HP curve (Rest at 36/84 before the act 1
     boss: +5 pts with the extra heal, +14 without it, below Smith: Bludgeon +8 instead of above). */
  scoreOffers = states => scoreMany(states.map(x => ({ ...x, floor: x.floor + AHEAD })));
function dlt(a, b) { const d = a[2] - b[2], k = nearO(); if (k == null) return { d, bl: d, rk: lg(a[2]) - lg(b[2]) }; const db = a[k] - b[k]; return { d, db, bl: BLEND * db + (1 - BLEND) * d, rk: BLEND * (lg(a[k]) - lg(b[k])) + (1 - BLEND) * (lg(a[2]) - lg(b[2])), fl: db * d < 0 && Math.abs(db) >= FLAG && Math.abs(d) >= FLAG ? `${sgn(db * 100)} pts ${["act 1", "act 2"][k]} boss, ${sgn(d * 100)} pts win` : "" } }

/* ---- card and relic art (procedural, original) */
const rnd = id => { let s = 1; for (const c of id) s = (s * 31 + c.charCodeAt(0)) >>> 0; return () => ((s = (s * 1664525 + 1013904223) >>> 0) / 4294967296) };
function artSvg(c, W = 160, H = 90) {
  const r = rnd(c.id), col = PAL[c.col] || "#b9b2a4", g = "g" + c.id.replace(/\W/g, "");
  let s = `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="xMidYMid slice"><defs><linearGradient id="${g}s" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#0d0a12"/><stop offset=".55" stop-color="${col}" stop-opacity=".55"/><stop offset="1" stop-color="#1b0f0a"/></linearGradient><radialGradient id="${g}r"><stop offset="0" stop-color="#fff" stop-opacity=".95"/><stop offset=".35" stop-color="${col}" stop-opacity=".75"/><stop offset="1" stop-color="${col}" stop-opacity="0"/></radialGradient></defs><rect width="${W}" height="${H}" fill="url(#${g}s)"/>`;
  for (let i = 0; i < 14; i++) s += `<circle cx="${r() * W}" cy="${r() * H * .55}" r="${.4 + r() * .9}" fill="#fff" opacity="${.25 + r() * .5}"/>`;
  const cx = 30 + r() * (W - 60), cy = 22 + r() * 18; s += `<circle cx="${cx}" cy="${cy}" r="${24 + r() * 10}" fill="url(#${g}r)"/>`;
  for (let L = 0; L < 2; L++) { let p = `0,${H}`, y = H * (.62 + L * .14); for (let x = 0; x <= W; x += 16) { y += (r() - .5) * 16; y = Math.max(H * .5, Math.min(H * .9, y)); p += ` ${x},${y.toFixed(1)}` } s += `<polygon points="${p} ${W},${H}" fill="${L ? "#120a08" : "#2a1710"}" opacity="${L ? 1 : .8}"/>` }
  const mx = W / 2 + (r() - .5) * 30, my = H * .48;
  if (c.type == "Attack") { for (let i = 0; i < 3; i++) { const a = -.6 - i * .22 + (r() - .5) * .1, len = 62 - i * 8, x1 = mx - Math.cos(a) * len / 2, y1 = my + Math.sin(a) * len / 2, x2 = mx + Math.cos(a) * len / 2, y2 = my - Math.sin(a) * len / 2; s += `<path d="M${x1},${y1} Q${(x1 + x2) / 2 + 4},${(y1 + y2) / 2 - 6} ${x2},${y2} Q${(x1 + x2) / 2},${(y1 + y2) / 2 + 3} ${x1},${y1}Z" fill="#fff" opacity="${.92 - i * .2}"/>` } for (let i = 0; i < 8; i++) s += `<circle cx="${mx + (r() - .5) * 60}" cy="${my + (r() - .5) * 34}" r="${.8 + r() * 1.4}" fill="#ffe9b0"/>` }
  else if (c.type == "Skill") { const R = 26; let p = ""; for (let i = 0; i < 6; i++) { const a = Math.PI / 3 * i - Math.PI / 2; p += `${(mx + Math.cos(a) * R).toFixed(1)},${(my + Math.sin(a) * R).toFixed(1)} ` } s += `<polygon points="${p}" fill="#0b0810" opacity=".55" stroke="#fff" stroke-width="2" stroke-opacity=".85"/><polygon points="${p}" fill="none" stroke="${col}" stroke-width="5" opacity=".45" transform="translate(${mx} ${my}) scale(.72) translate(${-mx} ${-my})"/><circle cx="${mx}" cy="${my}" r="6" fill="#fff" opacity=".9"/>` }
  else if (c.type == "Power") { for (let i = 0; i < 14; i++) { const a = Math.PI * 2 / 14 * i + r() * .1; s += `<line x1="${mx}" y1="${my}" x2="${mx + Math.cos(a) * 60}" y2="${my + Math.sin(a) * 60}" stroke="#fff" stroke-width="${.6 + r() * 1.2}" opacity=".35"/>` } s += `<path d="M${mx},${my - 22} L${mx + 6},${my - 6} L${mx + 22},${my} L${mx + 6},${my + 6} L${mx},${my + 22} L${mx - 6},${my + 6} L${mx - 22},${my} L${mx - 6},${my - 6}Z" fill="#fff" opacity=".92"/>` }
  else s += `<circle cx="${mx}" cy="${my}" r="14" fill="none" stroke="#fff" stroke-width="2" opacity=".6" stroke-dasharray="3 3"/>`;
  return s + `<rect width="${W}" height="${H}" fill="none" stroke="#000" stroke-opacity=".5" stroke-width="3"/></svg>`
}
function emblemSvg(name, col, S = 120) {
  const r = rnd(name); let s = `<svg viewBox="0 0 120 120" style="width:${S}px;height:${S}px"><defs><radialGradient id="e${name}"><stop offset="0" stop-color="${col}" stop-opacity=".95"/><stop offset="1" stop-color="${col}" stop-opacity=".1"/></radialGradient></defs><circle cx="60" cy="60" r="56" fill="#150d08" stroke="${col}" stroke-width="2"/><circle cx="60" cy="60" r="50" fill="url(#e${name})" opacity=".55"/>`;
  const n = 5 + Math.floor(r() * 4); for (let i = 0; i < n; i++) { const a = Math.PI * 2 / n * i - Math.PI / 2; s += `<path d="M60,60 L${60 + Math.cos(a - .18) * 46},${60 + Math.sin(a - .18) * 46} L${60 + Math.cos(a) * 54},${60 + Math.sin(a) * 54} L${60 + Math.cos(a + .18) * 46},${60 + Math.sin(a + .18) * 46}Z" fill="#fff" opacity="${.55 + r() * .35}"/>` }
  return s + `<circle cx="60" cy="60" r="12" fill="#150d08" stroke="#fff" stroke-width="2"/></svg>`
}
const GEM = { Common: "#bdbdbd", Uncommon: "#5aaeea", Rare: "#f0c050", Basic: "#8a6a3a", Ancient: "#ff9a6a", Curse: "#8a7a8a" };
function cardHtml(id, o = {}) {
  const c = CARD[id], up = !!o.up, star = c.star ? `<i class="star" title="Star cost">★${c.star}</i>` : "", imp = o.imp != null ? `<b class="imp ${cls(o.imp)}">${sgn(o.imp)}</b>` : "", cnt = o.n > 1 ? `<b class="cnt">×${o.n}</b>` : "";
  const a = { id: c.id, col: c.own, type: c.type };
  return `<div class="card t-${c.type.toLowerCase()} col-${c.own} r-${RARC[c.rar] || "basic"} ${up ? "up" : ""} ${o.ek ? "ench" : ""} ${c.inm ? "" : "noinm"}" data-id="${c.id}" data-up="${up ? 1 : 0}" data-ek="${o.ek || ""}" tabindex="0" title="${c.inm ? "" : "Not in the model's vocabulary: scored as if absent"}">
   <span class="orb">${c.cost ?? ""}</span>${star}${cnt}${imp}<div class="banner"><span>${c.n}${up ? "+" : ""}${o.ek ? `<i class="enb" title="Enchanted with ${ENCH[o.ek]?.n || o.ek}">✦</i>` : ""}</span></div><div class="art">${artSvg(a)}<i class="gem" style="--g:${GEM[c.rar] || "#8a6a3a"}" title="${c.rar}"></i></div><div class="ribbon">${c.type}${o.ek ? ` · ✦ ${ENCH[o.ek]?.n || o.ek}` : ""}</div><div class="body">${up && c.updesc ? c.updesc : c.desc}</div>
   ${o.acts ? `<div class="acts"><button data-a="add">＋</button><button data-a="up" title="Upgrade one copy">⇧</button>${up ? '<button data-a="down" title="Downgrade one copy">⇩</button>' : ""}<button data-a="ench" title="Enchantments on this card">✦</button><button class="x" data-a="rm">✕</button></div>` : ""}</div>`
}

/* ---- what-if candidates. Each: {name, sub, st (state to score), apply(), grp, tag} */
const allowedCard = c => c.inm && c.type != "Status" && [colorOf(), "colorless", "curse", "event"].includes(c.own);
const poolCards = () => CAT.cards.filter(c => c.inm && [colorOf(), "colorless"].includes(c.own) && ["Common", "Uncommon", "Rare"].includes(c.rar));
const held = id => S.relics.includes(id);
const relicOk = r => r.inm && (r.own == "shared" || r.own == colorOf()) && !held(r.id);
const costTxt = c => `${c.cost ?? "—"}${c.star ? " + ★" + c.star : ""} energy`;
const cardCand = (id, up = false, o = {}) => { const c = CARD[id], lz = !o.ench && c.lens && held(LENS); return { ench: !!o.ench || lz, name: c.n + (up ? "+" : "") + (o.ench ? " ✦" + ENCH[o.ench].n : lz ? " ✦Nimble" : ""), sub: `${c.type} · ${c.rar} · ${costTxt(c)}${c.inm ? "" : " · not in model"}${o.ench ? " · enchanted with " + ENCH[o.ench].n + ". " + ENCH_CAVEAT : lz ? " · Nimble 2 from Fresnel Lens. " + ENCH_CAVEAT : ""}`, st: stateOf(addCard(S.deck, id, up), S.relics, { ...(o.st || {}), enx: o.ench ? { [id]: [o.ench] } : null }), apply: () => { S.deck = addCard(S.deck, id, up); if (o.ench) mergeEnch({ [id]: [o.ench] }); if (o.price) S.gold -= o.price }, price: o.price, id } };
const relicCand = (id, o = {}) => { const r = RELIC[id]; return { name: r.n, sub: `${r.rar} relic · ${r.desc}` + (id == COMPASS ? " Adds 2 floors to act 2 (an extra treasure room and rest site), so it is scored with act 2 ending 2 floors later; about 2% of training runs took it. The number is not the compass's value: it is taken instead of another Ancient relic, and the models over-predict beating the act 2 boss at floors 34 to 35 on compass runs by 6 to 8 points." : ""), st: stateOf(S.deck, [...S.relics, id], o.st || {}), apply: () => { if (o.heal != null) S.hp = o.heal; S.relics.push(id); if (o.price) S.gold -= o.price }, price: o.price, id, plan: PICKUP[id] ? pickupPlan(id, o) : null } };
/* What a relic does to the run when you take it, for the effects that are certain (cards added, HP, gold) or that you choose (remove k cards, upgrade k cards). The offer is scored as ONE state with all of it applied, and Apply
   does exactly that. Choices are searched over every combination of cards (the model sees the whole deck, so the best 4 upgrades are not the 4 best single upgrades), see bestCombo. Effects that are random
   or need things the model has no input for (random relics, potions, enchantments, transforms) are not modelled: the sub line says "scored without ...". */
const PICKUP = {
  "RELIC.STORYBOOK": { add: ["BRIGHTEST_FLAME"] }, "RELIC.JEWELRY_BOX": { add: ["APOTHEOSIS"] }, "RELIC.BLOOD_SOAKED_ROSE": { add: ["ENTHRALLED"] }, "RELIC.NEOWS_TORMENT": { add: ["NEOWS_FURY"] },
  "RELIC.TANXS_WHISTLE": { add: ["WHISTLE"] }, "RELIC.PAELS_HORN": { add: ["RELAX", "RELAX"] }, "RELIC.PAELS_TOOTH": { up: 5, interim: 5 }, "RELIC.DISTINGUISHED_CAPE": { add: ["APPARITION", "APPARITION", "APPARITION"], rand: [["Curse", 2]] },
  "RELIC.WHISPERING_EARRING": { unmodelled: "the extra energy each turn and Vakuu playing your first turn (the model has no input for either)" }, "RELIC.CHOICES_PARADOX": { unmodelled: "the extra card chosen into your hand each combat" },
  "RELIC.CURSED_PEARL": { add: ["GREED"], gold: 333 }, "RELIC.GOLDEN_PEARL": { gold: 150 }, "RELIC.SIGNET_RING": { gold: 888 }, "RELIC.LOOMING_FRUIT": { mhp: 31 }, "RELIC.NUTRITIOUS_OYSTER": { mhp: 11 },
  "RELIC.EMPTY_CAGE": { rm: 2 }, "RELIC.PRECISE_SCISSORS": { rm: 1 }, "RELIC.PRECARIOUS_SHEARS": { rm: 2, hp: -16 }, "RELIC.PRESERVED_FOG": { rm: 3, add: ["FOLLY"] },
  "RELIC.YUMMY_COOKIE": { up: 4 }, "RELIC.POMANDER": { up: 1 },
  "RELIC.LARGE_CAPSULE": { addStarters: true, randRelic: { n: 2 } }, "RELIC.SMALL_CAPSULE": { randRelic: { n: 1 } }, "RELIC.CALLING_BELL": { add: ["CURSE_OF_THE_BELL"], randRelic: { n: 3 } },
  /* Relics whose value is in the cards they give. In the training rows those cards are always in the deck with the relic (Neow is picked on floor 1, the cards are held from floor 1, the relic from floor 2), so the
     relic alone is a state the data never contains. packs / pick / keep: type the cards (box under the offer): packs = choose one pack (n boxes, scored as the whole pack), pick = choose one of the typed cards,
     keep = all typed cards are added. rand: random cards, averaged over EV_DRAWS seeded draws, [rarity, count] (Apply does not add them, enter what you got). dup: the best card to copy. */
  "RELIC.SCROLL_BOXES": { packs: { n: 2, label: "Pack" } }, "RELIC.HEFTY_TABLET": { add: ["INJURY"], pick: { label: "The 3 Rare cards offered" } }, "RELIC.LEAD_PAPERWEIGHT": { pick: { label: "The 2 Colorless cards offered" } },
  "RELIC.SEA_GLASS": { keep: { label: "Cards you took (any number, any character)", anyChar: true } }, "RELIC.KALEIDOSCOPE": { keep: { label: "Cards you took from the 2 rewards (other characters)", anyChar: true } },
  "RELIC.LOST_COFFER": { keep: { label: "Card you took from the reward (blank: none)" }, unmodelled: "the potion" }, "RELIC.DUSTY_TOME": { keep: { label: "The Ancient card it gave you (blank: average of your class's Ancient cards)", avg: "Ancient", anyChar: true } }, "RELIC.ORRERY": { keep: { label: "Cards you took from the 5 rewards (blank: simulated)", sim: { rewards: 5, offer: 3 } } },
  "RELIC.ARCANE_SCROLL": { rand: [["Rare", 1]] }, "RELIC.GLASS_EYE": { rand: [["Common", 2], ["Uncommon", 2], ["Rare", 1]] }, "RELIC.NEOWS_BONES": { rand: [["Curse", 1]], unmodelled: "the 2 random Neow relics" },
  "RELIC.NEOWS_SACRIFICE": { add: ["GUILTY"], unmodelled: "the Ambergris potion" }, "RELIC.SERE_TALON": { add: ["WISH", "WISH", "WISH"], mhp: -9 }, "RELIC.BYRDPIP": { add: ["BYRD_SWOOP"] }, "RELIC.DOLLYS_MIRROR": { dup: 1 },
  "RELIC.DOWSING_ROD": { unmodelled: "the Dowsing quest card (the model has no quest cards)" },
  /* enchanting relics (V8 and later models read enchantments): the cards to enchant are searched over every combination */
  "RELIC.ROYAL_STAMP": { ench: { kind: "ROYALLY_APPROVED", n: 1, types: ["Attack", "Skill"] } }, "RELIC.TRI_BOOMERANG": { ench: { kind: "INSTINCT", n: 3, types: ["Attack"] } }, "RELIC.BEAUTIFUL_BRACELET": { ench: { kind: "SWIFT", n: 4, amt: 2, random: true } },
  "RELIC.ELECTRIC_SHRYMP": { ench: { kind: "IMBUED", n: 1, types: ["Skill"] } }, "RELIC.GNARLED_HAMMER": { ench: { kind: "SHARP", n: 3, upTo: true, types: ["Attack"], amt: 3 } }, "RELIC.KIFUDA": { ench: { kind: "ADROIT", n: 3, upTo: true } },
  "RELIC.NUTRITIOUS_SOUP": { ench: { kind: "TEZCATARAS_EMBER", all: "STRIKE" } }, "RELIC.PAELS_CLAW": { ench: { kind: "GOOPY", all: "DEFEND" } }, "RELIC.PAELS_GROWTH": { ench: { kind: "CLONE", n: 1 } },
  "RELIC.PUNCH_DAGGER": { ench: { kind: "MOMENTUM", n: 1, types: ["Attack"], amt: 5 } }, "RELIC.GLITTER": { unmodelled: "the enchantments of future card rewards" }, "RELIC.WING_CHARM": { unmodelled: "the enchantments of future card rewards" },
  "RELIC.SILKEN_TRESS": { goldAll: true, glamReward: { offer: 3 } }
};
const MAXCOMBOS = 1500;
/* Which cards to enchant: spec = {kind, n, upTo, types, basic, exhaust, all (a card id prefix, every copy), amt}. mk(extra) -> the state with those enchantments added; base = the probabilities without them. Every
   combination of cards is scored (bestCombo); "up to n" tries 1..n and also none. Returns {extra: {card id: [entries]}, label} or null when no card qualifies. */
async function enchPlan(deck, spec, mk, base) {
  const free = e => e.c - (S.ench[e.id] || []).length, ent = () => spec.amt ? [spec.kind, spec.amt] : spec.kind;
  const ok = e => { const c = CARD[e.id]; return free(e) > 0 && enchOk(spec.kind, e.id) && (!spec.types || spec.types.includes(c.type)) && (!spec.basic || (c.rar == "Basic" && /^(STRIKE|DEFEND)_/.test(e.id))) && (!spec.exhaust || /Exhaust/.test(c.desc)) };
  const name = (pool, cnt) => pool.map((it, i) => cnt[i] ? CARD[it.e.id].n + (cnt[i] > 1 ? " ×" + cnt[i] : "") : null).filter(Boolean).join(", ");
  if (spec.all) {
    const re = new RegExp("^" + spec.all + "_"), es = deck.filter(e => re.test(e.id) && free(e) > 0); if (!es.length) return null;
    return { extra: Object.fromEntries(es.map(e => [e.id, Array(free(e)).fill(ent())])), label: es.map(e => CARD[e.id].n + " ×" + free(e)).join(", ") + " with " + ENCH[spec.kind].n }
  }
  const items = deck.filter(ok).map(e => ({ e, max: free(e), single: mk({ [e.id]: [ent()] }) })); if (!items.length) return null;
  const extraOf = (pool, cnt) => Object.fromEntries(pool.map((it, i) => [it.e.id, Array(cnt[i]).fill(ent())]).filter(([, a]) => a.length));
  let best = null, tried = 0;
  for (const k of spec.upTo ? Array.from({ length: spec.n }, (_, i) => i + 1) : [spec.n]) {
    const r = await bestCombo(items, k, (pool, cnt) => mk(extraOf(pool, cnt)), base, false); if (!r || !r.counts) continue; tried += r.tried;
    const extra = extraOf(r.pool, r.counts), rk = dlt((await scoreOffers([mk(extra)]))[0], base).rk; if (!best || rk > best.rk) best = { extra, rk, label: name(r.pool, r.counts) }
  }
  if (!best || (spec.upTo && best.rk < 0)) return spec.upTo ? { extra: {}, label: "none (no enchantment helps)" } : null;
  return { extra: best.extra, label: best.label + " with " + ENCH[spec.kind].n + ` (best of ${tried.toLocaleString()} combinations)` }
}
/* every way to pick exactly k units from items [{key, max}] (an item can be picked up to max times): arrays of counts */
function multisets(maxes, k) { const out = [], cur = Array(maxes.length).fill(0); (function go(i, left) { if (!left) { out.push(cur.slice()); return } if (i == maxes.length) return; for (let n = Math.min(maxes[i], left); n >= 0; n--) { cur[i] = n; go(i + 1, left - n) } cur[i] = 0 })(0, k); return out }
/* Scores every combination of k choices (a deck after each combination, from make(counts)) and returns the best one by the blend used everywhere (dlt). items = [{max, single: state}] sorted so the pool can be cut to the
   best singles when there would be more than MAXCOMBOS combinations. withNone: also allow doing nothing (an upgrade cannot hurt a card, so a combination the model scores below no upgrade is model noise). */
async function bestCombo(items, k, make, base, withNone) {
  k = Math.min(k, items.reduce((a, i) => a + i.max, 0)); if (!k) return null;
  const P1 = await scoreOffers(items.map(i => i.single)); const order = items.map((it, i) => ({ it, r: dlt(P1[i], base).rk })).sort((x, y) => y.r - x.r).map(x => x.it);
  let pool = order; while (pool.length > k && multisets(pool.map(i => i.max), k).length > MAXCOMBOS) pool = pool.slice(0, -1);
  const combos = multisets(pool.map(i => i.max), k), states = combos.map(c => make(pool, c)), P = await scoreOffers(states);
  let bi = -1, br = withNone ? 0 : -Infinity; combos.forEach((c, i) => { const r = dlt(P[i], base).rk; if (r > br) { br = r; bi = i } });
  return bi < 0 ? { pool, counts: null, tried: combos.length } : { pool, counts: combos[bi], tried: combos.length, truncated: pool.length < items.length }
}
/* one card reward: `offer` different random cards of your class, rarity odds RW (approximate) */
const REWARD_RW = [["Common", .6], ["Uncommon", .37], ["Rare", .03]];
function rewardDrawer(rnd, offer) {
  const byRar = Object.fromEntries(REWARD_RW.map(([r]) => [r, CAT.cards.filter(x => x.inm && x.own == colorOf() && x.rar == r)]));
  return () => { const seen = new Set(), out = []; while (out.length < offer) { let u = rnd(), r = REWARD_RW[REWARD_RW.length - 1][0]; for (const [rr, w] of REWARD_RW) { if (u < w) { r = rr; break } u -= w } const pl = byRar[r], x = pl[Math.floor(rnd() * pl.length)]; if (x && !seen.has(x.id)) { seen.add(x.id); out.push(x.id) } } return out }
}
const pickupPlan = (id, o) => async c => {
  const fx = PICKUP[id], rel = [...S.relics, id], v0 = o.st || {}, notes = [];
  let deck = cl(S.deck), dHp = fx.hp || 0, dMhp = fx.mhp || 0, dGold = fx.goldAll ? -(v0.gold ?? S.gold) : (fx.gold || 0);
  const adds = []; // cards the relic gives come in AFTER the cards you remove or upgrade, which are chosen from your current deck
  for (const cid of fx.add || []) { if (!CARD[cid]) continue; adds.push(cid); if (!CARD[cid].inm) notes.push(CARD[cid].n + " is not in the model") }
  if (fx.addStarters) for (const cid of Object.keys(CAT.chars[S.ch].deck).filter(k => /^(STRIKE|DEFEND)_/.test(k))) adds.push(cid);
  const withAdds = d => adds.reduce((x, a) => addCard(x, a.id || a, !!a.up), d);
  const vit = d => { const mhp = Math.max(1, (v0.mhp ?? S.mhp) + dMhp), hp = (v0.hp ?? S.hp) <= 0 ? 0 : Math.min(mhp, Math.max(1, (v0.hp ?? S.hp) + dHp + (dMhp > 0 ? dMhp : 0))); return { ...v0, hp, mhp, gold: (v0.gold ?? S.gold) + dGold } };
  let enX = null;   // enchantments the relic gives (chosen below), part of every state scored after that
  const st = (d, vv = vit()) => stateOf(withAdds(d), rel, { ...vv, enx: enX }), basePr = (await scoreOffers([st(deck)]))[0]; let chosen = "";
  let pickedIds = []; const deck0 = cl(deck);
  if (fx.rm || fx.up) {
    const tl = rmTiles(deck), ups = deck.filter(e => e.c - e.u > 0 && CARD[e.id].up);
    const items = fx.rm ? tl.map(t => ({ t, max: t.n, single: st(removeOne(deck, t.id, t.up)) })) : ups.map(e => ({ e, max: e.c - e.u, single: st(upgradeOne(deck, e.id)) }));
    const apply = (pool, counts) => { let d = deck; pool.forEach((it, i) => { for (let n = 0; n < counts[i]; n++) d = fx.rm ? removeOne(d, it.t.id, it.t.up) : upgradeOne(d, it.e.id) }); return d };
    const best = await bestCombo(items, fx.rm || fx.up, (pool, counts) => st(apply(pool, counts)), basePr, !!fx.up);
    if (best && best.counts) { pickedIds = best.pool.flatMap((it, i) => Array(best.counts[i]).fill((it.t || it.e).id)); deck = apply(best.pool, best.counts); chosen = best.pool.map((it, i) => best.counts[i] ? (CARD[(it.t || it.e).id].n + ((it.t ? it.t.up : false) ? "+" : "") + (best.counts[i] > 1 ? " ×" + best.counts[i] : "")) : null).filter(Boolean).join(", ") + ` (best of ${best.tried.toLocaleString()} combinations${best.truncated ? ", from the best single choices" : ""})` }
    else chosen = fx.up ? "none (no upgrade helps)" : ""
  }
  if (fx.interim && pickedIds.length) {   // Pael's Tooth: the cards are taken out now and come back upgraded, one per combat. The score above is the deck once they are all back; this is the stage in between
    const rmDeck = pickedIds.reduce((d, cid) => removeOne(d, cid, false), deck0), P1 = (await scoreOffers([st(rmDeck)]))[0];
    notes.push(`scored as the deck once all ${fx.interim} cards are back upgraded (one returns after each combat, at random). Right after pickup, with ${pickedIds.length} cards missing, the deck scores ${sgn(dlt(P1, HEADV).d * 100)} pts on win from the headline`)
  }
  if (fx.ench && fx.ench.random) {   // "Enchant N random cards": EV_DRAWS seeded draws of N copies in the deck that can take it, scored as the average
    const rnd = seeded("EN|" + id + "|" + S.floor + "|" + S.deck.length), ent = fx.ench.amt ? [fx.ench.kind, fx.ench.amt] : fx.ench.kind, copies = deck.flatMap(e => enchOk(fx.ench.kind, e.id) ? Array(Math.max(0, e.c - (S.ench[e.id] || []).length)).fill(e.id) : []);
    if (copies.length) {
      const states = []; for (let r = 0; r < EV_DRAWS; r++) { const ex = {}; shuffled(copies, rnd).slice(0, fx.ench.n).forEach(i => (ex[i] = ex[i] || []).push(ent)); states.push(stateOf(withAdds(deck), rel, { ...vit(), enx: ex })) }
      c.ens = states; c.ench = true; notes.push(`${fx.ench.n} random cards enchanted: average of ${EV_DRAWS} random draws`, ENCH_CAVEAT)
    } else notes.push("no card in your deck can take the enchantment")
  } else if (fx.ench) {
    const r = await enchPlan(deck, fx.ench, ex => stateOf(withAdds(deck), rel, { ...vit(), enx: ex }), basePr);
    if (r) { enX = r.extra; c.ench = !!Object.keys(r.extra).length; chosen = (chosen ? chosen + "; " : "") + r.label; notes.push(ENCH_CAVEAT) } else notes.push("no card in your deck can take the enchantment")
  }
  // cards typed in (packs, picks, kept cards), a card to copy, random cards
  const key = "RP|" + id, ov = S.evfx[key] || {}, boxes = [], bestOf = async (opts, b) => { const P = await scoreOffers(opts.map(o => o.st)); opts.forEach((o, n) => { o.pr = P[n]; o.d = dlt(P[n], b) }); return opts.reduce((m, o) => !m || o.d.rk > m.d.rk ? o : m, null) };
  const parse = (txt, anyChar) => { const out = [], bad = []; for (const nm of String(txt || "").split(/[,;\n]/).map(x => x.trim()).filter(Boolean)) { const up = /\+$/.test(nm), cd = BYNAME[nk(nm.replace(/\+$/, ""))]; if (!cd) bad.push(`"${nm}" is not a known card`); else if (!cd.inm) bad.push(`${cd.n} is not in the model`); else if (!anyChar && !allowedCard(cd)) bad.push(`${cd.n} belongs to another character`); else out.push({ id: cd.id, up: up && cd.up }) } return { out, bad } };
  const names = cs => cs.map(x => CARD[x.id].n + (x.up ? "+" : "")).join(", "), withCards = cs => st2(cs), st2 = cs => stateOf(cs.reduce((x, a) => addCard(x, a.id, a.up), withAdds(deck)), rel, vit());
  if (fx.packs) {
    const opts = [];
    for (let k = 0; k < fx.packs.n; k++) { boxes.push({ k: "p" + k, label: `${fx.packs.label} ${k + 1}: its cards, comma separated`, val: ov["p" + k] || "" }); const { out, bad } = parse(ov["p" + k]); if (bad.length) notes.push(`pack ${k + 1}: ${bad.join("; ")}`); else if (out.length) opts.push({ n: `Pack ${k + 1}`, cards: out, st: st2(out) }) }
    if (opts.length) { const best = await bestOf(opts, basePr); chosen = opts.map(o => `${o.n} (${names(o.cards)}) ${sgn((o.d.d - 0) * 100)} pts`).join(" · ") + (opts.length > 1 ? `, taking ${best.n}` : "") + " (each: change from adding the cards to the relic alone)"; adds.push(...best.cards) }
    else notes.push("scored without the pack cards: type the cards of each pack below")
  }
  if (fx.pick) {
    boxes.push({ k: "pick", label: fx.pick.label + ", comma separated", val: ov.pick || "" }); const { out, bad } = parse(ov.pick);
    if (bad.length) notes.push(bad.join("; ")); else if (out.length) { const opts = out.map(x => ({ n: names([x]), cards: [x], st: st2([x]) })), best = await bestOf(opts, basePr); chosen = opts.map(o => `${o.n} ${sgn(o.d.d * 100)} pts`).join(" · ") + (opts.length > 1 ? `, taking ${best.n}` : "") + " (each: change from adding the card to the relic alone)"; adds.push(...best.cards) }
    else notes.push("scored without the card you pick: type the cards offered below")
  }
  if (fx.keep) {
    boxes.push({ k: "keep", label: fx.keep.label + ", comma separated", val: ov.keep || "" }); const { out, bad } = parse(ov.keep, fx.keep.anyChar);
    if (bad.length) notes.push(bad.join("; ")); else if (out.length) { adds.push(...out); chosen = names(out) }
    else if (fx.keep.avg) {   // nothing typed: the relic gives one random card of this rarity from your class, scored as the average over all of them
      const pl = CAT.cards.filter(x => x.inm && x.own == colorOf() && x.rar == fx.keep.avg);
      if (pl.length) { c.ens = pl.map(x => stateOf(addCard(withAdds(deck), x.id, false), rel, { ...vit(), enx: enX })); notes.push(`simulated: average over the ${pl.length} ${fx.keep.avg} cards of your class (${pl.map(x => x.n).join(", ")}); type the one you were given to score it exactly. Apply does not add it`) }
      else notes.push("scored without the card: type the one you were given below")
    }
    else if (fx.keep.sim) {   // nothing typed: simulate the card rewards. Each reward offers `offer` random cards of your class (rarity odds RW, approximate); the model takes the best one if it beats skipping it, reward after reward, over EV_DRAWS seeded draws
      const draw = rewardDrawer(seeded(key + "|" + S.floor + "|" + S.deck.length), fx.keep.sim.offer);
      let hands = Array.from({ length: EV_DRAWS }, () => []); const took = {};
      for (let k = 0; k < fx.keep.sim.rewards; k++) {
        const offers = hands.map(() => draw()), sts = [], idx = [];
        hands.forEach((h, i) => { const cur = h.reduce((x, a) => addCard(x, a, false), withAdds(deck)); idx.push(sts.length); sts.push(stateOf(cur, rel, vit())); offers[i].forEach(id => sts.push(stateOf(addCard(cur, id, false), rel, vit()))) });
        const P = await scoreOffers(sts);
        hands = hands.map((h, i) => { let best = null, br = 0; offers[i].forEach((id, j) => { const r = dlt(P[idx[i] + 1 + j], P[idx[i]]).rk; if (r > br) { br = r; best = id } }); if (best) took[best] = (took[best] || 0) + 1; return best ? [...h, best] : h })
      }
      c.ens = hands.map(h => stateOf(h.reduce((x, a) => addCard(x, a, false), withAdds(deck)), rel, { ...vit(), enx: enX }));
      const top = Object.entries(took).sort((a, b) => b[1] - a[1]).slice(0, 6).map(([id, n]) => `${CARD[id].n} ${Math.round(n / hands.length * 100) / 100}/draw`).join(", ");
      notes.push(`simulated: ${fx.keep.sim.rewards} rewards of ${fx.keep.sim.offer} random ${S.ch[0] + S.ch.slice(1).toLowerCase()} cards (approx. 60% common, 37% uncommon, 3% rare), the model takes the best card when it beats skipping, averaged over ${EV_DRAWS} draws. Most often taken: ${top || "none"}. Apply does not add them, type the ones you took`)
    }
    else notes.push("scored without the cards: type the ones you took below")
  }
  if (fx.dup) {
    const opts = tiles(deck).map(t => ({ n: CARD[t.id].n + (t.up ? "+" : ""), cards: [{ id: t.id, up: t.up }], st: st2([{ id: t.id, up: t.up }]) })), best = opts.length ? await bestOf(opts, basePr) : null;
    if (best) { adds.push(...best.cards); chosen = `copy ${best.n}` }
  }
  if (fx.glamReward) {
    /* Silken Tress: every card in your FIRST card reward gets Glam. You get that reward with or without the relic, so both sides take it: per reward (typed, or EV_DRAWS simulated rewards of 3 random cards
       of your class), the best of skipping / taking a card WITH Glam holding the relic (gold lost), against the best of skipping / taking one of the same cards WITHOUT the relic. Both are states the training
       runs have (Glam on a floor 2 card is almost always Silken Tress: 87k of the 113k runs with a Glam card got it on floor 2), unlike the relic with the same card un-enchanted, which the data hardly has (the
       first try scored that and gave Glam -2 pts). The row is then No change + (Tress side - other side); c.lift carries the gap from the relic's own state to drawOffers. Apply sets S.glamNext, so the Add
       card tab enchants the next reward with Glam. */
    boxes.push({ k: "reward", label: "The cards in your first card reward, comma separated (blank: simulated)", val: ov.reward || "" }); const { out, bad } = parse(ov.reward);
    if (bad.length) notes.push(bad.join("; "));
    const draw = rewardDrawer(seeded(key + "|GLAM|" + S.floor + "|" + S.deck.length), fx.glamReward.offer), typed = !bad.length && out.length;
    const rewards = typed ? [out] : Array.from({ length: EV_DRAWS }, () => draw().map(cid => ({ id: cid, up: false })));
    const gl = x => ({ ...(enX || {}), [x.id]: [...((enX || {})[x.id] || []), "GLAM"] }), sts = [stateOf(S.deck, S.relics, v0), st(deck)], took = {};
    rewards.forEach(rw => rw.forEach(x => sts.push(stateOf(addCard(S.deck, x.id, x.up), S.relics, v0), stateOf(addCard(withAdds(deck), x.id, x.up), rel, { ...vit(), enx: enchOk("GLAM", x.id) ? gl(x) : enX }))));
    const P = await scoreOffers(sts), Pn = P[0], Pt = P[1], lift = [0, 0, 0]; let j = 2, skips = 0;
    for (const rw of rewards) {
      let bn = Pn, bt = Pt, bId = null;
      for (const x of rw) { const pn = P[j++], pt = P[j++]; if (dlt(pn, Pn).rk > dlt(bn, Pn).rk) bn = pn; if (dlt(pt, Pt).rk > dlt(bt, Pt).rk) { bt = pt; bId = x.id } }
      if (bId) took[bId] = (took[bId] || 0) + 1; else skips++;
      for (let h = 0; h < 3; h++) lift[h] += (bt[h] - bn[h]) / rewards.length
    }
    c.lift = lift.map((v, h) => v - (Pt[h] - Pn[h]));   // final row = Pt + c.lift = Pn + (Tress side - other side)
    const top = Object.entries(took).sort((a, b) => b[1] - a[1]).slice(0, 5).map(([cid, n]) => `${CARD[cid].n}${typed ? "" : " " + Math.round(n / rewards.length * 100) + "%"}`).join(", ");
    notes.push(`scored through the first card reward: with the relic and Glam against the same reward without the relic (${typed ? "the cards typed below" : `average of ${rewards.length} simulated rewards of ${fx.glamReward.offer} random cards, approx. 60% common, 37% uncommon, 3% rare; type the real ones below`}), the model taking the best card or skipping on each side. The relic alone, before the reward, is ${sgn(dlt(Pt, Pn).d * 100)} pts. With Glam the model takes: ${top || "nothing"}${skips && !typed ? `, skips ${Math.round(skips / rewards.length * 100)}%` : typed && skips ? " (it skips)" : ""}. ${ENCH_CAVEAT}`)
  }
  c.inputs = boxes.length ? { key, boxes } : null;
  if (fx.rand || fx.randRelic) {   // random cards and / or random relics: EV_DRAWS seeded draws, scored as the average
    const rnd = seeded(key + "|" + S.floor + "|" + S.deck.length), pools = (fx.rand || []).map(([rar, n]) => [rar == "Curse" ? CAT.cards.filter(x => x.inm && x.type == "Curse" && x.own == "curse") : poolCards().filter(x => x.own == colorOf() && x.rar == rar), n]);
    const relPool = fx.randRelic ? CAT.relics.filter(r => relicOk(r) && r.id != id && !rel.includes(r.id) && ["Common", "Uncommon", "Rare", "Shop"].includes(r.rar)) : [];
    const states = [];
    for (let r = 0; r < EV_DRAWS; r++) {
      const cs = pools.flatMap(([pl, n]) => shuffled(pl, rnd).slice(0, n).map(x => ({ id: x.id, up: false }))), rs = fx.randRelic ? shuffled(relPool, rnd).slice(0, fx.randRelic.n).map(x => x.id) : [];
      states.push(stateOf(cs.reduce((x, a) => addCard(x, a.id, a.up), withAdds(deck)), [...rel, ...rs], { ...vit(), enx: enX }))
    }
    c.ens = states; notes.push(`random ${[fx.rand ? "cards" : "", fx.randRelic ? "relics" : ""].filter(Boolean).join(" and ")}: average of ${EV_DRAWS} random draws${fx.randRelic ? " (relics from the common, uncommon, rare and shop pools you do not hold)" : ""}, Apply does not add them, enter the ones you got`)
  }
  if (fx.unmodelled) notes.push("scored without " + fx.unmodelled);
  c.st = st(deck);
  c.apply = () => { if (o.heal != null) S.hp = o.heal; S.deck = withAdds(deck); mergeEnch(enX); S.relics.push(id); S.mhp = Math.max(1, S.mhp + dMhp); S.hp = Math.min(S.mhp, Math.max(1, S.hp + dHp + (dMhp > 0 ? dMhp : 0))); S.gold += dGold; if (o.price) S.gold -= o.price; if (fx.glamReward) S.glamNext = true };
  c.sub = `${RELIC[id].rar} relic · ${RELIC[id].desc}` + (chosen ? ` Scored with ${fx.rm ? "removing" : fx.up ? "upgrading" : fx.ench ? "enchanting" : "cards"}: ${chosen}.` : "") + (notes.length ? ` (${notes.join("; ")})` : "")
};
/* Shop basket: the best set of things to buy together. Every affordable subset of the stock (cards, relics) with or without the card removal service (one of the best few cards to remove) is scored as ONE deck with the gold
   left after paying, so a card that only works with another purchase counts. Subsets are cut to the best single items when there would be more than BASKET_STATES states. Relic pickup effects (PICKUP) are not applied in baskets. */
const BASKET_STATES = 2000;
const basketPlan = (offers, g, rmPrice) => async c => {
  const rel0 = S.relics, deck0 = S.deck, rmOpts = rmTiles(deck0);
  const build = (idx, rmTile) => { let deck = deck0, rel = rel0, cost = 0; for (const i of idx) { const o = offers[i]; cost += o.price; if (o.kind == "relic") rel = [...rel, o.id]; else deck = addCard(deck, o.id, o.up) } if (rmTile) { deck = removeOne(deck, rmTile.id, rmTile.up); cost += rmPrice } return { deck, rel, cost, st: stateOf(deck, rel, { gold: g - cost }) } };
  const base = (await scoreOffers([stateOf()]))[0];
  const affordable = (order, withRm) => { const out = []; (function go(k, picked, cost) { if (k == order.length) { out.push(picked.slice()); return } go(k + 1, picked, cost); if (cost + offers[order[k]].price + (withRm ? rmPrice : 0) <= g) { picked.push(order[k]); go(k + 1, picked, cost + offers[order[k]].price); picked.pop() } })(0, [], 0); return out };
  let order = offers.map((_, i) => i).filter(i => offers[i].price <= g);
  const singles = await scoreOffers(order.map(i => build([i]).st)); const sr = new Map(order.map((i, n) => [i, dlt(singles[n], base).rk])); order.sort((a, b) => sr.get(b) - sr.get(a));
  let rmTop = [];
  if (rmPrice <= g && rmOpts.length) { const P = await scoreOffers(rmOpts.map(t => build([], t).st)); rmTop = rmOpts.map((t, n) => ({ t, r: dlt(P[n], base).rk })).sort((a, b) => b.r - a.r).slice(0, 4).map(x => x.t) }
  const nRm = () => 1 + (rmTop.length ? rmTop.length : 0);
  let cut = false; while (order.length > 1 && affordable(order, false).length * nRm() > BASKET_STATES) { order = order.slice(0, -1); cut = true }
  const combos = []; for (const idx of affordable(order, false)) { combos.push({ idx, rm: null }); if (rmPrice <= g && idx.reduce((a, i) => a + offers[i].price, 0) + rmPrice <= g) for (const t of rmTop) combos.push({ idx, rm: t }) }
  const built = combos.map(cb => build(cb.idx, cb.rm)), P = await scoreOffers(built.map(b => b.st));
  let bi = 0, br = 0; combos.forEach((cb, i) => { const r = dlt(P[i], base).rk; if (r > br) { br = r; bi = i } });
  const cb = combos[bi], b = build(cb.idx, cb.rm), names = [...cb.idx.map(i => offers[i].label + (offers[i].price != null ? ` (${offers[i].price}g)` : "")), ...(cb.rm ? [`remove ${CARD[cb.rm.id].n}${cb.rm.up ? "+" : ""} (${rmPrice}g)`] : [])];
  const pieces = cb.idx.length + (cb.rm ? 1 : 0);
  c.hide = pieces == 1; // a single purchase is already its own row
  c.name = pieces ? "Best basket" : "Best basket: buy nothing";
  c.st = b.st; c.price = b.cost;
  c.sub = pieces ? `${names.join(" + ")}. Total ${b.cost}g, ${g - b.cost}g left. Best of ${combos.length.toLocaleString()} baskets${cut ? " (from the best single items)" : ""}, scored as one deck.` : `No purchase scores above keeping your ${g}g, among ${combos.length.toLocaleString()} baskets.`;
  c.apply = () => { S.deck = b.deck; S.relics = [...b.rel]; S.gold -= b.cost }
};
const removeCands = (o = {}) => rmTiles(S.deck).map(t => { const c = CARD[t.id]; return { name: c.n + (t.up ? "+" : ""), sub: `${c.type} · ${c.rar}`, st: stateOf(removeOne(S.deck, t.id, t.up), S.relics, o.st || {}), apply: () => { S.deck = removeOne(S.deck, t.id, t.up); if (o.price) S.gold -= o.price } } });
const upgradeCands = () => S.deck.filter(e => e.c - e.u > 0 && CARD[e.id].up).map(e => { const c = CARD[e.id]; return { name: c.n, sub: c.updesc || c.desc, st: stateOf(upgradeOne(S.deck, e.id)), apply: () => { S.deck = upgradeOne(S.deck, e.id) } } });
/* Rest site. Relics that change what a campfire does are applied: Regal Pillow (+15 HP when you Rest), Eternal Feather (3 HP per 5 cards in the deck on entering, so every option gets it), Stone Humidifier (+5 max HP, and +5 HP,
   when you Rest), Miniature Tent (Rest and Smith in the same stop: the Smith options include the Rest), Dream Catcher (a card reward when you Rest: the model takes the best card or skips), Shovel (a Dig option: a random
   relic, averaged). Girya, Tiny Mailbox, Venerable Tea Set, Pumpkin Candle and Meat Cleaver change things the model has no input for and are listed as not modelled. Assumptions: the 30% heal is of max HP before Stone Humidifier,
   and Stone Humidifier raises current HP with max HP, as raising max HP does in the game. */
const restCands = () => {
  const has = r => S.relics.includes("RELIC." + r), n = S.deck.reduce((a, e) => a + e.c, 0);
  const feather = has("ETERNAL_FEATHER") ? 3 * Math.floor(n / 5) : 0, pillow = has("REGAL_PILLOW") ? 15 : 0, hum = has("STONE_HUMIDIFIER") ? 5 : 0, tent = has("MINIATURE_TENT"), dream = has("DREAM_CATCHER"), shovel = has("SHOVEL");
  const hpIn = Math.min(S.mhp, S.hp + feather);   // entering the campfire
  const mhpR = S.mhp + hum, hpR = Math.min(mhpR, S.hp + feather + Math.round(S.mhp * .3) + pillow + hum);   // after Rest
  const parts = [`30% of max HP`, pillow ? "Regal Pillow +15" : "", feather ? `Eternal Feather +${feather} (${n} cards)` : "", hum ? "Stone Humidifier +5 max HP" : ""].filter(Boolean);
  const gain = hpR - S.hp, nm = ["GIRYA", "TINY_MAILBOX", "VENERABLE_TEA_SET", "PUMPKIN_CANDLE", "MEAT_CLEAVER"].filter(has).map(r => RELIC["RELIC." + r].n);
  const unmod = nm.length ? ` Not modelled: ${nm.join(", ")}.` : "";
  const restSt = (deck = S.deck) => stateOf(deck, S.relics, { hp: hpR, mhp: mhpR });
  const rest = { name: "Rest", sub: `Heal ${gain} HP (${parts.join(", ")}) → ${hpR}/${mhpR}.${unmod}`, st: restSt(), apply: () => { S.mhp = mhpR; S.hp = hpR } };
  const reward = async (c, deck, vv, label) => {   // one card reward (3 cards by rarity odds) taken or skipped, averaged over EV_DRAWS draws
    const rnd = seeded("rest|" + label + "|" + S.floor + "|" + S.deck.length), byRar = Object.fromEntries(RARITY_ODDS.map(([r]) => [r, CAT.cards.filter(p => p.inm && p.own == colorOf() && p.rar == r)]));
    const offers = Array.from({ length: EV_DRAWS }, () => drawByRarity(byRar, 3, rnd)), sts = [stateOf(deck, S.relics, vv)];
    offers.forEach(o => o.forEach(p => sts.push(stateOf(addCard(deck, p.id), S.relics, vv)))); const P = await scoreOffers(sts); let k = 1; const out = [];
    offers.forEach(o => { let bi = -1, br = 0; o.forEach((p, j) => { const d = dlt(P[k + j], P[0]).rk; if (d > br) { br = d; bi = j } }); out.push(bi >= 0 ? stateOf(addCard(deck, o[bi].id), S.relics, vv) : sts[0]); k += o.length });
    c.ens = out
  };
  const out = [rest];
  if (dream) { const c = { name: "Rest + Dream Catcher card", sub: `Rest as above, then a card reward (3 cards, taken only if the model likes it), averaged over ${EV_DRAWS} draws. Apply does the heal, add the card yourself.`, st: restSt(), apply: () => { S.mhp = mhpR; S.hp = hpR } }; c.plan = async c => reward(c, S.deck, { hp: hpR, mhp: mhpR }, "dream"); out.push(c) }
  for (const e of S.deck.filter(e => e.c - e.u > 0 && CARD[e.id].up)) {
    const cd = CARD[e.id], ug = upgradeOne(S.deck, e.id), c0 = { sub: cd.updesc || cd.desc, grp: "smith" };
    out.push(tent ? { ...c0, name: "Rest + Smith: " + cd.n, st: stateOf(ug, S.relics, { hp: hpR, mhp: mhpR }), apply: () => { S.deck = upgradeOne(S.deck, e.id); S.mhp = mhpR; S.hp = hpR } }
                  : { ...c0, name: "Smith: " + cd.n, st: stateOf(ug, S.relics, { hp: hpIn }), apply: () => { S.deck = upgradeOne(S.deck, e.id); S.hp = hpIn } })
  }
  if (shovel) {
    const pool = CAT.relics.filter(r => relicOk(r) && !S.relics.includes(r.id) && ["Common", "Uncommon", "Rare", "Shop"].includes(r.rar)), vv = { hp: hpIn };
    const c = { name: "Dig (Shovel)", sub: `A random relic from the common, uncommon, rare and shop pools you do not hold, averaged over ${EV_DRAWS} draws. Apply does nothing, add the relic you got.`, st: stateOf(S.deck, S.relics, vv), apply: () => { S.hp = hpIn } };
    c.plan = async c => { const rnd = seeded("dig|" + S.floor + "|" + S.deck.length); c.ens = Array.from({ length: EV_DRAWS }, () => stateOf(S.deck, [...S.relics, shuffled(pool, rnd)[0].id], vv)) }; out.push(c)
  }
  if (feather && !tent) out.push({ name: "Leave (no option)", sub: `Eternal Feather still heals ${hpIn - S.hp} HP on entering.`, st: stateOf(S.deck, S.relics, { hp: hpIn }), apply: () => { S.hp = hpIn } });
  return out
};
const searchCard = txt => { const [t0, kt] = txt.trim().split("@"); txt = t0.trim(); const ek = kt ? EBYNAME[nk(kt)] : null; if (kt && !ek) return { err: `"${kt.trim()}" is not an enchantment the model knows` }; const up = /\+$/.test(txt), c = BYNAME[nk(txt.replace(/\+$/, ""))]; if (!c) return { err: `"${txt}" is not a known card` }; if (!allowedCard(c)) return { err: `${c.n} ${c.inm ? "belongs to another character" : "is not in the model"}` }; if (up && !c.up) return { err: `${c.n} cannot be upgraded` }; if (ek && !enchOk(ek.id, c.id)) return { err: `${ek.n} cannot go on ${c.n} (${c.type == "Curse" ? "curses cannot be enchanted" : ek.type + " cards only"})` }; return { id: c.id, up, ench: ek ? ek.id : null } };
const searchRelic = (txt, pool) => { const r = RBYNAME[rkey(txt.trim())]; if (!r) return { err: `"${txt}" is not a known relic` }; if (!r.inm) return { err: `${r.n} is not in the model` }; if (r.own != "shared" && r.own != colorOf()) return { err: `${r.n} belongs to another character` }; if (held(r.id)) return { err: `You already have ${r.n}` }; if (pool && r.rar != pool) return { err: `${r.n} is not an ${pool} relic` }; return { id: r.id } };

const TABS = ["Add card", "Remove", "Upgrade", "Copies", "Relic", "Shop", "Rest site", "Ancient", "Event"];
function entryBox(kind, placeholder, listId, price) {
  return `<div class="srch"><input id="oIn" list="${listId}" placeholder="${placeholder}">${price ? '<input id="oPrice" class="num" type="number" min="0" placeholder="price">' : ""}<button class="b" id="oAdd">Add</button></div><div class="err" id="oErr"></div><div class="ochips">${S.offers[kind].map((o, i) => `<span class="ochip">${o.label}${o.price != null ? " · " + o.price + "g" : ""}<b data-del="${kind}:${i}">✕</b></span>`).join("")}${S.offers[kind].length > 1 ? `<button class="b" data-clear="${kind}" style="padding:4px 10px">Clear all</button>` : ""}</div>`
}
function tabCands() {
  const t = S.tab, nm = c => c.n;
  if (t == "Add card") {
    /* Silken Tress (S.glamNext, set when you take it): every card in the first reward has Glam; taking one, or unticking the box, uses it up */
    const glam = S.glamNext && held("RELIC.SILKEN_TRESS"), gE = (id, e) => e || (glam && enchOk("GLAM", id) ? "GLAM" : null);
    const mk = cs => glam ? cs.map(c => { const a = c.apply; return { ...c, apply: () => { a(); S.glamNext = false } } }) : cs;
    return { box: `<div class="bar"><label class="lbl"><input type="checkbox" id="poolChk" ${S.pool ? "checked" : ""}> Rank the whole ${CAT.chars[S.ch].name} + colorless pool</label>${S.glamNext && held("RELIC.SILKEN_TRESS") ? `<label class="lbl"><input type="checkbox" id="glamChk" checked> First reward after Silken Tress: cards have Glam</label>` : ""}</div>` + (S.pool ? "" : entryBox("card", "Card on offer (+ upgraded, @Sharp enchanted)…", "cardList")), cands: mk(S.pool ? poolCards().map(c => cardCand(c.id, false, { ench: gE(c.id) })) : S.offers.card.map(o => cardCand(o.id, o.up, { ench: gE(o.id, o.ench) }))), empty: "Type the cards you are offered, or rank the whole pool." };
  }
  if (t == "Copies") return { box: "", cands: [], empty: "", copies: true };
  if (t == "Remove") return { box: "", cands: removeCands(), empty: "" };
  if (t == "Upgrade") return { box: "", cands: upgradeCands(), empty: "Nothing left to upgrade." };
  if (t == "Relic") return { box: `<div class="bar"><label class="lbl"><input type="checkbox" id="poolChk" ${S.pool ? "checked" : ""}> Rank every relic you could still get</label></div>` + (S.pool ? "" : entryBox("relic", "Relic on offer…", "relicList")), cands: S.pool ? CAT.relics.filter(r => relicOk(r) && ["Common", "Uncommon", "Rare", "Shop"].includes(r.rar)).map(r => relicCand(r.id)) : S.offers.relic.map(o => relicCand(o.id)), empty: "Type the relics you are offered." };
  if (t == "Ancient") { const h = ancientHeal(), hs = h == null ? {} : { st: { hp: h }, heal: h }; return { box: (h == null ? "" : `<p class="note">Act ${S.floor == S.ends[0] + 1 ? 2 : 3} Ancient: it heals you to ${h}/${S.mhp} (${S.asc >= WEARY_ASC ? "80% of missing HP, ascension 2+" : "full HP"}). Every offer and No change are scored at that HP, and Apply sets it.</p>`) + entryBox("ancient", "Ancient relic on offer…", "ancientList"), refSt: h == null ? null : stateOf(S.deck, S.relics, { hp: h }), refNote: h == null ? "" : ` (after the Ancient's heal, ${h} HP)`, cands: S.offers.ancient.map(o => relicCand(o.id, hs)), empty: "Enter the relics the Ancient offered. Relics that give cards are scored with their cards (type the cards in the box under the offer, or random ones are averaged); enchantments, potions and random relics are not modelled." } }
  if (t == "Shop") { const g = S.gold, cs = S.offers.shop.map(o => o.kind == "relic" ? relicCand(o.id, { price: o.price, st: { gold: g - o.price } }) : cardCand(o.id, o.up, { price: o.price, st: { gold: g - o.price }, ench: o.ench })); const price = +($("#rmPrice")?.value || 75); const rm = removeCands({ price, st: { gold: g - price } }).map(c => ({ ...c, grp: "rm", name: "Card removal: " + c.name })); return { box: entryBox("shop", "Card or relic in stock…", "shopList", true) + `<div class="srch"><span class="lbl" style="align-self:center">Removal service price</span><input id="rmPrice" class="num" type="number" min="0" value="${price}"></div>`, cands: [...(S.offers.shop.length + (rm.length ? 1 : 0) >= 2 && S.offers.shop.length ? [{ name: "Best basket", sub: "", grp: "basket", st: stateOf(), price: 0, plan: basketPlan(S.offers.shop, g, price) }] : []), ...cs, ...rm], empty: "Add the cards and relics in stock with their prices.", afford: true } }
  if (t == "Rest site") return { box: "", cands: restCands(), empty: "" };
  if (t == "Event") { const ev = CAT.events[S.ev], n = eventCands(ev).filter(c => !c.nosim).length, tot = eventCands(ev).length; return { box: `<div class="srch"><input id="evIn" list="eventList" placeholder="Event name… (now: ${ev.n})"><button class="b" id="evGo">Show</button></div><div class="err" id="evErr"></div><div class="note" style="margin:6px 0">${n} of ${tot} options can be simulated. Each number is the change in win probability against not taking it; ranges and random results are explained under each option.</div>`, cands: eventCands(ev), empty: "", evNote: true } }
  return { box: "", cands: [], empty: "" }
}
let curCands = [];
/* ---- Events. Every option whose text the model can see (event_fx.py parses the game text into effects) is applied to the deck, relics, HP, max HP and gold and scored as ONE state against not taking it:
   - sure effects (gold, HP, max HP, cards and relics added, removals of named cards) are applied as they are; a range ("Gain 45-75 Gold") starts at the middle and has a box for the amount the game really showed;
   - effects you choose (remove, upgrade, transform k cards, a starter into a fixed card) are searched over every combination of your cards (bestCombo), so the best set is scored, not a sum of single lifts;
   - effects that are random (random upgrades, random relics, random cards, "choose 1 of 5 random cards", transform results) are averaged over EV_DRAWS seeded random draws, the choices inside a draw (which card of the hand) made by the model;
   - what the model has no input for (potions, enchantments, fights, ...) is listed as "scored without ..."; an option with nothing the model can see says why it cannot be simulated. */
const parseCardList = (txt, anyChar) => { const out = [], bad = []; for (const nm of String(txt || "").split(/[,;\n]/).map(x => x.trim()).filter(Boolean)) { const up = /\+$/.test(nm), cd = BYNAME[nk(nm.replace(/\+$/, ""))]; if (!cd) bad.push(`"${nm}" is not a known card`); else if (!cd.inm) bad.push(`${cd.n} is not in the model`); else if (!anyChar && !allowedCard(cd)) bad.push(`${cd.n} belongs to another character`); else out.push({ id: cd.id, up: up && cd.up }) } return { out, bad } };   // "Card, Card+" typed by the user
const RARITY_ODDS = [["Common", .6], ["Uncommon", .37], ["Rare", .03]];   // approximate card-reward rarity odds
const drawByRarity = (byRar, n, rnd) => { const seen = new Set(), out = []; let guard = 0; while (out.length < n && guard++ < 200) { let u = rnd(), r = RARITY_ODDS[RARITY_ODDS.length - 1][0]; for (const [rr, w] of RARITY_ODDS) { if (u < w) { r = rr; break } u -= w } const pl = byRar[r] || []; const x = pl[Math.floor(rnd() * pl.length)]; if (x && !seen.has(x.id)) { seen.add(x.id); out.push(x) } } return out };
let EV_DRAWS = Math.max(1, Math.min(100000, Math.round(+OPT.draws) || 100));   // random draws per simulated option (Options page, default 100)
function seeded(seed) { let a = 7; for (const ch of String(seed)) a = (a * 31 + ch.charCodeAt(0)) >>> 0; return () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ t >>> 15, t | 1); t ^= t + Math.imul(t ^ t >>> 7, t | 61); return ((t ^ t >>> 14) >>> 0) / 4294967296 } }
const shuffled = (arr, rnd) => { const a = arr.slice(); for (let i = a.length - 1; i > 0; i--) { const j = Math.floor(rnd() * (i + 1)); [a[i], a[j]] = [a[j], a[i]] } return a };
const copiesOf = (deck, up) => deck.flatMap(e => Array(up == null ? e.c : up ? e.u : e.c - e.u).fill(e.id));
const evPlan = (ev, o, i) => async c => {
  const fx = o.fx, key = ev.id + i, rnd = seeded(key + "|" + S.floor + "|" + S.deck.length), ov = S.evfx[key] || {}, notes = [...(fx.notes || [])], parts = [];
  let deck = cl(S.deck), rel = [...S.relics], hp = S.hp, mhp = S.mhp, gold = S.gold, chosenTiles = [];
  const f1 = n => (n > 0 ? "+" : "−") + Math.abs(n);
  const vit = () => ({ hp: Math.max(1, Math.min(mhp, hp)), mhp, gold });
  const pend = [], withPend = d => { for (const [cid, n] of pend) for (let k = 0; k < n; k++) d = addCard(d, cid); return d }; // cards the option adds come in AFTER the removals and upgrades you choose, which are made from your current deck
  let enX = null;
  const st = (d, r = rel) => stateOf(withPend(d), r, { ...vit(), enx: enX });
  // a relic trade: the game shows both relics, the user types them in
  if (fx.trade) {
    c.trade = { key }; const g = ov.give ? RBYNAME[rkey(ov.give.trim())] : null, t = ov.get ? RBYNAME[rkey(ov.get.trim())] : null;
    if (!ov.give || !ov.get) { c.nosim = "Enter the relic the game asks you to trade away, and the relic it offers."; return }
    if (!g || !rel.includes(g.id)) { c.nosim = `"${ov.give}" is not one of your relics.`; return }
    if (!t) { c.nosim = `"${ov.get}" is not a known relic.`; return }
    rel = rel.filter(x => x != g.id); rel.push(t.id); parts.push(`${g.n} \u2192 ${t.n}`); if (!t.inm) notes.push(`${t.n} is not a relic the model knows (ignored)`)
  }
  // a relic you hand over (Ranwid): the game asks you to choose it, the UI asks you to type it
  if (fx.giveRelic) {
    c.trade = { key, giveOnly: true }; const g = ov.give ? RBYNAME[rkey(ov.give.trim())] : null;
    if (!ov.give) { c.nosim = "Enter the relic you hand over."; return }
    if (!g || !rel.includes(g.id)) { c.nosim = `"${ov.give}" is not one of your relics.`; return }
    rel = rel.filter(x => x != g.id); parts.push("give " + g.n)
  }
  // sure effects
  if (fx.dup) { deck = deck.map(e => ({ ...e, c: e.c * 2, u: e.u * 2 })); parts.push("deck duplicated"); if (EXTRAP) notes.push("copies beyond what the training data holds are extrapolated by the model"); else notes.push("copies beyond what the training data holds count for nothing, so what duplicating gives you is understated") }
  let amt = fx.gold || 0;
  if (fx.goldRange) { const lo = Math.abs(fx.goldRange[0]), hi = Math.abs(fx.goldRange[1]); amt = ov.gold != null && ov.gold !== "" ? Math.sign(fx.gold) * Math.abs(+ov.gold) : Math.sign(fx.gold) * Math.round((lo + hi) / 2); c.amt = { key, lo: Math.min(lo, hi), hi: Math.max(lo, hi), val: Math.abs(amt) } }
  if (fx.goldAll) { parts.push(`lose all ${gold} gold`); gold = 0 } else if (amt) { gold += amt; parts.push(`${f1(amt)} gold`) }
  if (gold < 0) { c.nosim = `It costs ${-amt} gold and you have ${S.gold}.`; return }
  if (fx.mhp) { mhp = Math.max(1, mhp + fx.mhp); if (fx.mhp > 0) hp += fx.mhp; parts.push(`${f1(fx.mhp)} max HP`) }
  if (fx.hp) { hp += fx.hp; parts.push(`${f1(fx.hp)} HP`) }
  if (fx.healPct) { const h = Math.round(mhp * fx.healPct / 100); hp += h; parts.push(`heal ${h} HP`) }
  if (fx.healFull) { hp = mhp; parts.push("heal to full") }
  hp = Math.min(hp, mhp); if (hp < 1) { hp = 1; notes.push("this would take you to 0 HP, scored at 1") }
  for (const [nm, n] of Object.entries(fx.rmNamed || {})) {
    const re = new RegExp("^" + nm + "_"); for (let k = 0; k < n; k++) { const e = deck.find(x => re.test(x.id) && x.c - x.u > 0) || deck.find(x => re.test(x.id)); if (!e) { c.nosim = `You need ${n} ${nm.toLowerCase()}s in your deck.`; return } deck = removeOne(deck, e.id, e.c - e.u <= 0) }
    parts.push(`remove ${n} ${nm.toLowerCase()}${n > 1 ? "s" : ""}`)
  }
  for (const [cid, n] of fx.add || []) { const cd = CARD[cid]; if (!cd) { notes.push(`${cid} is not in the card list`); continue } pend.push([cid, n]); parts.push(`+${n > 1 ? n + " " : ""}${cd.n}`); if (!cd.inm) notes.push(`${cd.n} is not a card the model knows (ignored)`) }
  for (const rid of fx.addRelics || []) { const r = RELIC[rid]; if (!r) { notes.push(`${rid.replace("RELIC.", "")} is not in the relic list`); continue } rel.push(rid); parts.push(`+${r.n}`); if (!r.inm) notes.push(`${r.n} is not a relic the model knows (ignored)`) }
  // effects you choose: every combination, scored as one deck
  const base = async () => (await scoreOffers([st(deck)]))[0], applyTiles = (d, pool, cnt, f) => { pool.forEach((it, j) => { for (let n = 0; n < cnt[j]; n++) d = f(d, it) }); return d };
  const label = (pool, cnt, g) => pool.map((it, j) => cnt[j] ? g(it) + (cnt[j] > 1 ? " ×" + cnt[j] : "") : null).filter(Boolean).join(", ");
  if (fx.rm) {
    const items = rmTiles(deck).map(t => ({ t, max: t.n, single: st(removeOne(deck, t.id, t.up)) })), f = (d, it) => removeOne(d, it.t.id, it.t.up);
    const best = await bestCombo(items, fx.rm, (pool, cnt) => st(applyTiles(deck, pool, cnt, f)), await base(), false);
    if (!best || !best.counts) { c.nosim = "You have no card to remove."; return }
    deck = applyTiles(deck, best.pool, best.counts, f); parts.push("remove " + label(best.pool, best.counts, it => CARD[it.t.id].n + (it.t.up ? "+" : "")) + ` (best of ${best.tried.toLocaleString()})`)
  }
  if (fx.up) {
    const items = deck.filter(e => e.c - e.u > 0 && CARD[e.id].up).map(e => ({ e, max: e.c - e.u, single: st(upgradeOne(deck, e.id)) })), f = (d, it) => upgradeOne(d, it.e.id);
    const best = items.length ? await bestCombo(items, fx.up, (pool, cnt) => st(applyTiles(deck, pool, cnt, f)), await base(), true) : null;
    if (best && best.counts) { deck = applyTiles(deck, best.pool, best.counts, f); parts.push("upgrade " + label(best.pool, best.counts, it => CARD[it.e.id].n) + ` (best of ${best.tried.toLocaleString()})`) } else parts.push("upgrade: no upgrade helps")
  }
  if (fx.enchant) {
    const spec = { kind: fx.enchant.kind, n: fx.enchant.n || 1, upTo: fx.enchant.upTo, types: fx.enchant.types, basic: fx.enchant.basic, exhaust: fx.enchant.exhaust, amt: fx.enchant.amt }, mkE = ex => { enX = ex; const q = st(deck); enX = null; return q };
    const r = ENCH[spec.kind] ? await enchPlan(deck, spec, mkE, await base()) : null;
    if (!r) { c.nosim = ENCH[spec.kind] ? "No card in your deck can take the enchantment." : "The model has no input for that enchantment."; return }
    enX = r.extra; c.ench = true; parts.push("enchant " + r.label); c.caveat = ENCH_CAVEAT
  }
  if (fx.transformTo) {
    const target = CARD[fx.transformTo]; if (!target) { c.nosim = "The card it turns into is not in the card list."; return }
    const opts = tiles(deck).filter(t => CARD[t.id].rar == "Basic"); if (!opts.length) { c.nosim = "You have no starter card to transform."; return }
    const b = await base(), P = await scoreOffers(opts.map(t => st(addCard(removeOne(deck, t.id, t.up), target.id)))); let bi = 0; opts.forEach((t, n) => { if (dlt(P[n], b).rk > dlt(P[bi], b).rk) bi = n });
    deck = addCard(removeOne(deck, opts[bi].id, opts[bi].up), target.id); parts.push(`${CARD[opts[bi].id].n} → ${target.n}`); if (!target.inm) notes.push(`${target.n} is not a card the model knows (ignored)`)
  }
  const pool = poolCards().filter(p => p.own == colorOf()), samp = shuffled(pool, rnd).slice(0, 24);
  const cursePool = CAT.cards.filter(p => p.inm && p.type == "Curse" && p.own == "curse" && !p.eternal), sampCurse = shuffled(cursePool, rnd).slice(0, 24);   // a Curse only transforms into another Curse
  const poolFor = t => CARD[t.id].type == "Curse" && cursePool.length ? cursePool : pool, sampFor = t => CARD[t.id].type == "Curse" && sampCurse.length ? sampCurse : samp;
  if (fx.transform) {
    const tl = rmTiles(deck), b = await base(), flat = [], idx = tl.map(t => sampFor(t).map(p => flat.push(st(addCard(removeOne(deck, t.id, t.up), p.id))) - 1)), P = await scoreOffers(flat);
    const rk = tl.map((t, n) => { const m = [0, 1, 2].map(h => idx[n].reduce((a, j) => a + P[j][h], 0) / sampFor(t).length); return dlt(m, b).rk }), order = tl.map((_, n) => n).sort((x, y) => rk[y] - rk[x]), left = tl.map(t => t.n);
    for (const n of order) { while (left[n] > 0 && chosenTiles.length < fx.transform) { chosenTiles.push(tl[n]); left[n]-- } }
    for (const t of chosenTiles) deck = removeOne(deck, t.id, t.up); parts.push("transform " + chosenTiles.map(t => CARD[t.id].n + (t.up ? "+" : "")).join(", ") + " (random result)")
  }
  // random effects: average over draws
  let typedOther = false;
  if (fx.randOther) { for (let k = notes.findIndex(n => /^which three cards/.test(n)); k >= 0; k = notes.findIndex(n => /^which three cards/.test(n))) notes.splice(k, 1); notes.push(`simulated: three ${fx.randOther.own[0].toUpperCase() + fx.randOther.own.slice(1)} card rewards (one common, one uncommon, one rare, each 3 cards to choose from or skip), the model takes the best card when it beats skipping, averaged over ${EV_DRAWS} draws. The model saw few off-class cards, so read it with care; type the cards you took to score them exactly`) }
  if (fx.randOther) {   // cards of another class: type the ones the event offered, or leave blank for the average over random cards of that class
    const { out, bad } = parseCardList(ov.cards, true); c.inputs = { key, boxes: [{ k: "cards", label: `The cards you took from the ${fx.randOther.n} rewards (blank: simulated)`, val: ov.cards || "" }] };
    if (bad.length) notes.push(bad.join("; "));
    else if (out.length) { typedOther = true; for (let k = notes.findIndex(n => /^simulated: \d+ random/.test(n)); k >= 0; k = notes.findIndex(n => /^simulated: \d+ random/.test(n))) notes.splice(k, 1); for (const x of out) deck = addCard(deck, x.id, x.up); parts.push("cards: " + out.map(x => CARD[x.id].n + (x.up ? "+" : "")).join(", ")); if (out.length > fx.randOther.n) notes.push(`you typed ${out.length} cards, the option gives ${fx.randOther.n} rewards`) }
  }
  const rr = (fx.randOther && !typedOther ? 1 : 0) || fx.upRandom || fx.downRandom || fx.rmRandom || fx.randRelic || fx.relicPick || fx.randCard || fx.pick || fx.transform;
  if (rr) {
    const b = await base(); let hand = null, poolRk = null;
    if (fx.pick) { const pp = poolCards().filter(p => fx.pick.pool == "colorless" ? p.own == "colorless" : p.own == colorOf()).filter(p => !fx.pick.rarity || p.rar == fx.pick.rarity), P = await scoreOffers(pp.map(p => st(addCard(deck, p.id)))); hand = pp; poolRk = new Map(pp.map((p, n) => [p.id, dlt(P[n], b).rk])) }
    const otherByRar = fx.randOther ? Object.fromEntries(RARITY_ODDS.map(([r]) => [r, CAT.cards.filter(p => p.inm && p.own == fx.randOther.own && p.rar == r)])) : {};
    const dolls = fx.relicPick ? fx.relicPick.pool.filter(x => RELIC[x] && !rel.includes(x)) : [], dollRk = new Map();
    if (dolls.length) { const P = await scoreOffers(dolls.map(x => st(deck, [...rel, x]))); dolls.forEach((x, n) => dollRk.set(x, dlt(P[n], b).rk)); notes.push(`${fx.relicPick.of == 1 ? "you get one of these at random, scored as the average" : "you are offered " + fx.relicPick.of + " of these and take the one the model likes best"} (${dolls.map(x => RELIC[x].n).join(", ")}); Apply does not add it, enter the one you got`) }
    const relPool = CAT.relics.filter(r => relicOk(r) && !rel.includes(r.id) && ["Common", "Uncommon", "Rare", "Shop"].includes(r.rar) && (!fx.randRelic || !fx.randRelic.rarity || r.rar == fx.randRelic.rarity));
    const states = []; let otherHands = null;
    if (fx.randOther && !typedOther) {   // three card rewards, one common, one uncommon and one rare, each offering 3 cards of that class to take one from or skip: the model takes the best card when it beats skipping, reward after reward
      const byRar = Object.fromEntries(RARITY_ODDS.map(([r]) => [r, CAT.cards.filter(p => p.inm && p.own == fx.randOther.own && p.rar == r)]));
      otherHands = Array.from({ length: EV_DRAWS }, () => []);
      for (const [r] of RARITY_ODDS) {
        const offers = otherHands.map(() => shuffled(byRar[r], rnd).slice(0, 3)), sts = [], idx = [];
        otherHands.forEach((h, n) => { const cur = h.reduce((x, a) => addCard(x, a), deck); idx.push(sts.length); sts.push(st(cur)); offers[n].forEach(p => sts.push(st(addCard(cur, p.id)))) });
        const P = await scoreOffers(sts);
        otherHands = otherHands.map((h, n) => { let best = null, br = 0; offers[n].forEach((p, j) => { const d = dlt(P[idx[n] + 1 + j], P[idx[n]]).rk; if (d > br) { br = d; best = p.id } }); return best ? [...h, best] : h })
      }
    }
    for (let r = 0; r < EV_DRAWS; r++) {
      let d = cl(deck), rl = [...rel];
      for (const t of chosenTiles) d = addCard(d, shuffled(poolFor(t), rnd)[0].id);
      if (fx.downRandom) for (const id of shuffled(copiesOf(d, true), rnd).slice(0, fx.downRandom)) d = downgradeOne(d, id);
      if (fx.upRandom) for (const id of shuffled(copiesOf(d, false).filter(id => CARD[id].up), rnd).slice(0, fx.upRandom)) d = upgradeOne(d, id);
      if (fx.rmRandom) { const all = shuffled(deck.filter(e => !CARD[e.id].eternal).flatMap(e => [...Array(Math.max(0, e.c - e.u - eternalCopies(e.id, false))).fill([e.id, false]), ...Array(Math.max(0, e.u - eternalCopies(e.id, true))).fill([e.id, true])]), rnd); if (all.length) d = removeOne(d, all[0][0], all[0][1]) }
      if (fx.randCard) { const q = fx.randCard, cand = pool.filter(p => (!q.type || p.type == q.type) && (q.cost == null || p.cost === q.cost) && (!q.rarity || p.rar == q.rarity) && (!q.types || q.types.includes(p.type))); if (cand.length) { const p = cand[Math.floor(rnd() * cand.length)]; d = addCard(d, p.id, !!(q.upgraded && p.up)) } }
      if (fx.pick) { const h = shuffled(hand, rnd).slice(0, fx.pick.of).sort((x, y) => poolRk.get(y.id) - poolRk.get(x.id)); for (const p of h.slice(0, fx.pick.take)) d = addCard(d, p.id) }
      if (otherHands) for (const id of otherHands[r]) d = addCard(d, id);
      if (dolls.length) rl.push(shuffled(dolls, rnd).slice(0, fx.relicPick.of).sort((x, y) => dollRk.get(y) - dollRk.get(x))[0]);
      if (fx.randRelic) for (const rr2 of shuffled(relPool, rnd).slice(0, fx.randRelic.n)) rl.push(rr2.id);
      states.push(st(d, rl))
    }
    c.ens = states; parts.push(`average of ${EV_DRAWS} random draws`)
  }
  c.st = st(deck); c.parts = parts; c.notes = notes;
  c.apply = () => {
    if (rr && !confirm(`${o.t} has random results (${parts.filter(p => /random|average/.test(p)).join("; ") || "random"}). Do it applies the sure effects (${parts.filter(p => !/average/.test(p)).join(", ") || "none"}); add the random result yourself afterwards (Add card, Relic or Upgrade tab). Continue?`)) return;
    S.deck = withPend(deck); mergeEnch(enX); S.relics = rel; S.hp = Math.max(1, Math.min(mhp, hp)); S.mhp = mhp; S.gold = gold
  }
};
const eventCands = ev => ev.opts.map((o, i) => [o, i]).filter(([o]) => !(o.fx.randOther && o.fx.randOther.own == colorOf())).map(([o, i]) => o.fx.sim ? { name: o.t, sub: o.d, st: stateOf(), plan: evPlan(ev, o, i), ev: true } : { name: o.t, sub: o.d, nosim: o.fx.reason, ev: true });
/* Copies tab: pick a card and see the model's win probability for 0 to 12 copies of it in the deck (everything else unchanged), one line with the copies plain and one with all of them upgraded. Scored as the offers are
   (arriving at the next floor, Pantograph and all). Copy counts above what the training data holds (CAT.copyCaps) are drawn dashed: the model extrapolates there. */
async function drawCopies(g) {
  const el = $("#offers"), COPY_MAX = 12;
  if (!S.copyCard || !CARD[S.copyCard]) { const held = [...S.deck].filter(e => !CARD[e.id].eternal && CARD[e.id].inm).sort((a, b) => b.c - a.c)[0]; S.copyCard = held ? held.id : null }
  const id = S.copyCard, box = `<div class="srch"><input id="cpIn" list="cardList" placeholder="Card… (now: ${id ? CARD[id].n : "none"})" value=""><button class="b" id="cpGo">Show</button></div><div class="err" id="cpErr"></div>`;
  const bind = () => { const go = () => { const r = searchCard($("#cpIn").value); if (r.err) { $("#cpErr").textContent = r.err; return } S.copyCard = r.id; renderRun() }; $("#cpGo").onclick = go; $("#cpIn").onkeydown = e => { if (e.key == "Enter") go() } };
  if (!id) { el.innerHTML = box + '<div class="note">Pick a card.</div>'; bind(); return }
  const c = CARD[id], without = S.deck.filter(e => e.id != id), held = S.deck.find(e => e.id == id) || { c: 0, u: 0 }, canUp = !!c.up, cap = CAT.copyCaps[id] || [COPY_MAX, COPY_MAX];
  const mk = (k, up) => stateOf(k ? [...without, { id, c: k, u: up ? k : 0 }] : without);
  const ks = Array.from({ length: COPY_MAX + 1 }, (_, k) => k);
  let P; try { P = await scoreOffers([...ks.map(k => mk(k, false)), ...(canUp ? ks.slice(1).map(k => mk(k, true)) : [])]) } catch (e) { return } if (g != gen) return;
  const plain = ks.map(k => P[k][2]), upg = canUp ? [plain[0], ...ks.slice(1).map(k => P[COPY_MAX + k][2])] : null;
  const all = [...plain, ...(upg || [])], lo = Math.max(0, Math.floor(Math.min(...all) * 20) / 20 - .02), hi = Math.min(1, Math.ceil(Math.max(...all) * 20) / 20 + .02);
  const W = 560, H = 230, L = 40, R = 12, T = 14, B = 30, X = k => L + k / COPY_MAX * (W - L - R), Y = v => T + (1 - (v - lo) / (hi - lo || 1)) * (H - T - B);
  const line = (vals, col, capK) => { let solid = "", dash = ""; vals.forEach((v, k) => { const pt = X(k).toFixed(1) + " " + Y(v).toFixed(1); if (k <= capK) solid += (solid ? "L" : "M") + pt; else { if (k == capK + 1) dash += "M" + X(k - 1).toFixed(1) + " " + Y(vals[k - 1]).toFixed(1); dash += "L" + pt } }); return `<path d="${solid}" fill="none" stroke="${col}" stroke-width="2.4"/>` + (dash ? `<path d="${dash}" fill="none" stroke="${col}" stroke-width="2.4" stroke-dasharray="5 4" opacity=".7"/>` : "") };
  const dots = (vals, col) => vals.map((v, k) => `<circle cx="${X(k).toFixed(1)}" cy="${Y(v).toFixed(1)}" r="3" fill="${col}"><title>${k} ${k == 1 ? "copy" : "copies"}: ${(v * 100).toFixed(1)}%</title></circle>`).join("");
  const grid = Array.from({ length: 5 }, (_, i) => lo + (hi - lo) * i / 4).map(v => `<line x1="${L}" x2="${W - R}" y1="${Y(v)}" y2="${Y(v)}" class="gl"/><text x="${L - 6}" y="${Y(v) + 4}" class="ax" text-anchor="end">${(v * 100).toFixed(0)}</text>`).join("");
  const xs = ks.map(k => `<text x="${X(k)}" y="${H - 10}" class="ax" text-anchor="middle">${k}</text>`).join("");
  const cur = held.c ? `<line x1="${X(Math.min(held.c, COPY_MAX))}" x2="${X(Math.min(held.c, COPY_MAX))}" y1="${T}" y2="${H - B}" class="cur"/>` : "";
  const PC = "#f0cd86", UC = "#8fd07a", best = (vals) => vals.indexOf(Math.max(...vals));
  const bp = best(plain), bu = upg ? best(upg) : null;
  const tbl = `<div class="tblwrap" style="margin-top:8px"><table><tr><th>Copies</th>${ks.map(k => `<th>${k}</th>`).join("")}</tr><tr><td>Plain</td>${plain.map((v, k) => `<td class="mono"${k == bp ? ' style="color:var(--good);font-weight:700"' : ""}>${(v * 100).toFixed(1)}</td>`).join("")}</tr>${upg ? `<tr><td>Upgraded</td>${upg.map((v, k) => `<td class="mono"${k == bu ? ' style="color:var(--good);font-weight:700"' : ""}>${(v * 100).toFixed(1)}</td>`).join("")}</tr>` : ""}</table></div>`;
  el.innerHTML = box + `<div class="note" style="margin:6px 0"><b>${c.n}</b>: win probability by number of copies in the deck, everything else as it is now. You hold ${held.c - held.u} plain${held.u ? " and " + held.u + " upgraded" : ""} (vertical line).${canUp ? "" : " This card cannot be upgraded."} Best: <b>${bp}</b> plain${upg ? `, <b>${bu}</b> upgraded` : ""}. Dashed: more copies than the training data holds (${cap[0]} plain total, ${cap[1]} upgraded), so the model is extrapolating.</div><svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto">${grid}${xs}${cur}${line(plain, PC, cap[0])}${dots(plain, PC)}${upg ? line(upg, UC, cap[1]) + dots(upg, UC) : ""}<text x="${L}" y="${T - 2}" class="ax" text-anchor="start" fill="${PC}">\u2014 plain</text>${upg ? `<text x="${L + 70}" y="${T - 2}" class="ax" text-anchor="start" fill="${UC}">\u2014 upgraded</text>` : ""}</svg>` + tbl;
  bind(); $("#cpIn").value = ""
}
async function drawOffers(g, base, T) {
  if (T.copies) return drawCopies(g);
  const el = $("#offers"); let cands = T.cands, probs, nochg;   // base = the headline (HEADV): every number shown is the change from it
  for (const c of cands) if (c.plan) { try { await c.plan(c) } catch (e) { return } if (g != gen) return }
  cands = cands.filter(c => !c.hide);
  const noSim = cands.filter(c => c.nosim); cands = cands.filter(c => !c.nosim);
  try { const flat = [], idx = cands.map(c => c.ens ? c.ens.map(x => flat.push(x) - 1) : [flat.push(c.st) - 1]), P = await scoreOffers([...flat, T.refSt || stateOf()]); probs = idx.map((ix, i) => [0, 1, 2].map(h => Math.min(1, Math.max(0, ix.reduce((a, j) => a + P[j][h], 0) / ix.length + (cands[i].lift ? cands[i].lift[h] : 0))))); nochg = P[flat.length] } catch (e) { return }
  if (g != gen) return;
  let rows = cands.map((c, i) => ({ c, ...dlt(probs[i], base) })).sort((a, b) => b.bl - a.bl);
  const ref = { c: { name: "No change", sub: `Your deck, relics, HP and gold as they are now${T.refNote || ""}, arriving at floor ${S.floor + AHEAD}: what the options are up against.`, ref: true }, ...dlt(nochg, base) };
  for (const grp of ["rm", "smith"]) { const first = rows.find(r => r.c.grp == grp); rows = rows.filter(r => r.c.grp != grp || r == first) }
  if (S.pool) rows = rows.slice(0, 15);
  curCands = rows.map(r => r.c);
  const refHtml = rows.length ? `<div class="res act" style="opacity:.75"><div><b>${ref.c.name}</b> <span class="tag">reference</span><div class="note">${ref.c.sub}</div></div><div class="mono delta ${cls(ref.bl)}">${sgn(ref.bl * 100)}<small> pts</small></div><span></span></div>` : "";
  const tip = r => r.fl ? ` <span class="tag trade" title="This card moves your nearest boss odds and your win odds in opposite directions (${r.fl}). ${BLEND == 0 ? "The list is sorted by the win change." : BLEND == 1 ? "The list is sorted by the boss change." : `The list is sorted by the blend, ${Math.round(BLEND * 100)}% nearest boss, ${Math.round((1 - BLEND) * 100)}% win.`}">trade-off</span>` : "";
  el.innerHTML = (T.box || "") + (rows.length ? rows.map((r, i) => `<div class="res act"><div><b>${r.c.name}</b>${i == 0 && rows.length > 1 && r.rk > ref.rk ? ' <span class="tag best">best</span>' : ""}${tip(r)}${r.c.ench && Math.abs(r.d) >= 0.05 ? ` <span class="tag trade" title="One enchantment moving the win chance by ${Math.abs(r.d * 100).toFixed(0)} points is not credible. It happens on thin early decks, where the models also disagree with each other about it. Treat the number as unreliable.">large swing</span>` : ""}<div class="note">${r.c.sub}</div>${r.c.ev ? evExtra(r.c) : ""}${r.c.inputs ? packBox(r.c.inputs) : ""}</div><div class="mono delta ${cls(r.bl)}">${sgn(r.bl * 100)}<small> pts</small>${r.db != null && BLEND > 0 && BLEND < 1 ? `<div class="note" style="font-size:11px;text-align:right" title="Score = ${Math.round(BLEND * 100)}% boss change + ${Math.round((1 - BLEND) * 100)}% win change. The list is sorted by this score.">${sgn(r.db * 100)} ${["act 1", "act 2"][nearO()]} boss · ${sgn(r.d * 100)} win</div>` : r.db != null && BLEND == 1 ? `<div class="note" style="font-size:11px;text-align:right">${["act 1", "act 2"][nearO()]} boss chance</div>` : ""}</div><button class="b" data-do="${i}" ${T.afford && r.c.price > S.gold ? "disabled title='Not enough gold'" : ""}>${S.tab == "Event" || r.c.price != null ? "Do it" : "Apply"}</button></div>`).join("") + refHtml : (noSim.length ? "" : `<div class="note">${T.empty}</div>`)) + noSim.map(c => `<div class="res nosim"><div><b>${c.name}</b> <span class="tag trade">cannot be simulated</span><div class="note">${c.sub}</div><div class="note" style="color:var(--brass2)">${c.nosim}</div>${c.trade ? tradeBox(c) : ""}</div></div>`).join("");
  bindOffers()
}
const packBox = p => `<div class="fx" data-ev="${p.key}">${p.boxes.map(b => `<label style="display:block;margin-top:4px">${b.label} <input style="width:100%" data-k="${b.k}" value="${String(b.val).replace(/"/g, "&quot;")}" list="cardList" placeholder="Card, Card, Card"></label>`).join("")}</div>`;
const tradeBox = c => { const ov = S.evfx[c.trade.key] || {}, q = v => String(v || "").replace(/"/g, "&quot;"), go = c.trade.giveOnly; return `<div class="fx" data-ev="${c.trade.key}"><label>${go ? "Hand over" : "Trade away"} <input list="relicList" data-k="give" value="${q(ov.give)}" placeholder="relic you give"></label>${go ? "" : ` <label>for <input list="relicList" data-k="get" value="${q(ov.get)}" placeholder="relic you get"></label>`}</div>` };
const evExtra = c => `${c.trade ? tradeBox(c) : ""}${c.caveat ? `<div class="note">${c.caveat}</div>` : ""}${c.parts && c.parts.length ? `<div class="note" style="color:var(--text)">Scored as: ${c.parts.join(" \u00b7 ")}</div>` : ""}${(c.notes || []).filter(n => /^simulated: /.test(n)).map(n => `<div class="note" style="color:var(--text)">${n.replace(/^simulated: /, "Simulated: ")}</div>`).join("")}${(c.notes || []).filter(n => !/^simulated: /.test(n)).length ? `<div class="note" style="color:var(--brass2)">Scored without: ${c.notes.filter(n => !/^simulated: /.test(n)).join("; ")}</div>` : ""}${c.amt ? `<div class="fx" data-ev="${c.amt.key}"><label>Amount the game showed <input class="num" type="number" data-k="gold" min="${c.amt.lo}" max="${c.amt.hi}" value="${c.amt.val}"> <span class="note">(${c.amt.lo}\u2013${c.amt.hi})</span></label></div>` : ""}`
function bindOffers() {
  const el = $("#offers"), rerender = () => renderRun();
  const pc = $("#poolChk"); if (pc) pc.onchange = () => { S.pool = pc.checked; rerender() }; const gc = $("#glamChk"); if (gc) gc.onchange = () => { S.glamNext = gc.checked; rerender() };
  const add = () => { const v = $("#oIn").value; if (!v.trim()) return; const k = S.tab == "Add card" ? "card" : S.tab == "Relic" ? "relic" : S.tab == "Ancient" ? "ancient" : "shop"; let o;
    if (k == "card") { o = searchCard(v); if (!o.err) o.label = CARD[o.id].n + (o.up ? "+" : "") + (o.ench ? " ✦" + ENCH[o.ench].n : "") }
    else if (k == "relic") { o = searchRelic(v); if (!o.err) o.label = RELIC[o.id].n }
    else if (k == "ancient") { o = searchRelic(v, "Ancient"); if (!o.err) o.label = RELIC[o.id].n }
    else { const c = searchCard(v), r = c.err ? searchRelic(v) : null; o = !c.err ? { ...c, kind: "card", label: CARD[c.id].n + (c.up ? "+" : "") } : !r.err ? { ...r, kind: "relic", label: RELIC[r.id].n } : { err: c.err.startsWith("\"") ? c.err.replace("card", "card or relic") : c.err }; o.price = +($("#oPrice").value || 0) }
    if (o.err) { $("#oErr").textContent = o.err; return } S.offers[k].push(o); rerender() };
  const ab = $("#oAdd"); if (ab) { ab.onclick = add; $("#oIn").onkeydown = e => { if (e.key == "Enter") add() } }
  $$("[data-clear]").forEach(b => b.onclick = () => { S.offers[b.dataset.clear] = []; rerender() });
  $$("[data-del]").forEach(b => b.onclick = () => { const [k, i] = b.dataset.del.split(":"); S.offers[k].splice(+i, 1); rerender() });
  $$("[data-do]").forEach(b => b.onclick = () => { const c = curCands[+b.dataset.do]; mutate(() => { const d0 = cl(S.deck), e0 = JSON.parse(JSON.stringify(S.ench)); c.apply(); lensApply(d0, e0) }) });
  const rp = $("#rmPrice"); if (rp) rp.onchange = rerender;
  const evGo = () => { const q = $("#evIn").value.trim().toLowerCase().replace(/[^a-z0-9]+/g, " ").trim(); if (!q) return; const nm = e => e.n.toLowerCase().replace(/[^a-z0-9]+/g, " ").trim(), full = e => nm(e) + " " + e.act.toLowerCase().replace(/[^a-z0-9]+/g, " ").trim();
    const hit = CAT.events.findIndex(e => nm(e) == q || full(e) == q); const part = hit >= 0 ? [hit] : CAT.events.map((e, i) => full(e).includes(q) ? i : -1).filter(i => i >= 0);
    if (part.length != 1) { $("#evErr").textContent = part.length ? `"${$("#evIn").value}" matches ${part.length} events, be more specific` : `"${$("#evIn").value}" is not a known event`; return } S.ev = part[0]; rerender() };
  if ($("#evGo")) { $("#evGo").onclick = evGo; $("#evIn").onkeydown = e => { if (e.key == "Enter") evGo() }; $("#evIn").onchange = evGo }
  $$(".fx input").forEach(i => i.onchange = () => { const id = i.closest(".fx").dataset.ev; (S.evfx[id] = S.evfx[id] || {})[i.dataset.k] = i.value; rerender() });
}

/* ---- main render */
function room(f) { const p = (f - 1) % 17 + 1; return p == 1 ? "✧" : p == 17 ? "♛" : f }
function renderStatic() {
  const C = CAT.chars[S.ch]; document.documentElement.style.setProperty("--cc", CHCOL[S.ch]);
  $("#chars").innerHTML = CHARS.map(c => `<button class="${c == S.ch ? "on" : ""}" data-c="${c}" style="--cc:${CHCOL[c]}"><i></i><span>${CAT.chars[c].name.replace("The ", "")}</span></button>`).join("");
  $("#chName").textContent = C.name; $("#blurb").textContent = C.blurb; if (S.floor > lastFloor()) S.floor = lastFloor(); $("#floor").max = lastFloor(); $("#floorLbl").textContent = S.floor; $("#floor").value = S.floor;
  $("#charInfo").innerHTML = `<div><b>${C.energy}</b><small>energy</small></div><div><b>${C.hp}</b><small>start HP</small></div><div><b>${C.gold}</b><small>start gold</small></div><div><b>${S.deck.reduce((s, e) => s + e.c, 0)}</b><small>cards</small></div>`;
  $("#statline").innerHTML = `<span class="hpbar" style="--p:${Math.min(100, S.hp / S.mhp * 100)}%"><i></i><b>♥ ${S.hp}/${S.mhp}</b></span><span class="gld"><i></i>${S.gold}</span><span class="ascp">${S.dread ? "Dread" : "A" + S.asc}</span>`;
  [["#hp", "hp"], ["#mhp", "mhp"], ["#gold", "gold"]].forEach(([s, k]) => { const e = $(s); if (document.activeElement !== e) e.value = S[k] }); $("#asc").value = S.asc; $("#asc").disabled = !!S.dread; $("#dread").checked = !!S.dread; if (BUILDS) $("#build").value = S.build;
  // route: the floor numbers of the current act (the real map is not known)
  syncEnds(); const a = act(S.floor), bd = [0, ...BOSS_FLOORS], base = bd[a - 1], len = bd[a] - base; $("#actNow").textContent = `Act ${a} · ${THEMES[a - 1]}`;
  $("#route").innerHTML = Array.from({ length: len }, (_, i) => { const f = base + i + 1, r = room(f); return `<button class="node ${f == base + len ? "n-boss" : ""} ${f < S.floor ? "past" : ""} ${f == S.floor ? "cur" : ""}" onclick="setFloor(${f})" title="Floor ${f}${r == "✧" ? " · Ancient" : r == "♛" ? " · Boss" : ""}"><span>${r}</span></button>` }).join("");
  $("#acts").innerHTML = [1, 2, 3].map(k => { const lo = bd[k - 1], hi = bd[k], p = Math.max(0, Math.min(1, (S.floor - lo) / (hi - lo))); return `<div class="actseg ${a == k ? "now" : ""} ${S.floor > hi ? "done" : ""}"><div class="af" style="width:${p * 100}%"></div><span>Act ${k}</span><b>♛ ${hi}</b></div>` }).join("");
  const nb = S.floor <= BOSS_FLOORS[0] ? [0, BOSS_FLOORS[0]] : S.floor <= BOSS_FLOORS[1] ? [1, BOSS_FLOORS[1]] : S.floor <= BOSS_FLOORS[2] ? [2, BOSS_FLOORS[2]] : null;
  $("#bossStatus").innerHTML = nb ? (S.floor == nb[1] ? `<b>Act ${nb[0] + 1} boss fight next</b> (floor ${nb[1]})` : `Heading to the act ${nb[0] + 1} boss (floor ${nb[1]})`) + (nb[0] ? ` · <span class="up">past the act ${nb[0]} boss</span>` : "") : "All three bosses are behind you; only the win head is left.";
  $("#floorNext").textContent = BOSS_FLOORS.includes(S.floor) ? `Beat the act ${act(S.floor)} boss ▶` : "Next floor ▶";
  const bossBox = (k, l, i, opts, note) => `<div class="bossact ${a == i + 1 ? "now" : ""}"><div class="lbl"><span>${l}</span><small>${S.boss[k] ? "set" : "unset · averaged"}</small></div>${opts.map(([th, bs]) => `<div class="theme"><small>${th}</small><div class="seg">${bs.map(b => `<button class="${S.boss[k] == b ? "on" : ""}" data-k="${k}" data-b="${b}">${bname(b)}</button>`).join("")}</div></div>`).join("")}${note || ""}</div>`;
  $("#buildBox").style.display = v12() ? "" : "none";
  $("#bosses").innerHTML = maskNote() + [["act1", "Act 1"], ["act2", "Act 2"], ["act3", "Act 3"]].map(([k, l], i) => bossBox(k, l, i, CAT.bosses[k])).join("") + (S.asc >= 10 ? bossBox("act3b", "Act 3 · second boss", 2, CAT.bosses.act3.map(([th, bs]) => [th, bs.filter(b => b != S.boss.act3)]), `<div class="note">At ascension 10 act 3 ends with two bosses back to back and you see both. V7 models take this one as an input (unset: averaged over the other two); V6 models and the production model ignore it.</div>`) : "");
  $("#bossNote").textContent = "A boss left unset is scored as the average of that act's bosses (equal weights). An act's boss only counts from the act's first floor (1, " + (S.ends[0] + 1) + ", " + (S.ends[1] + 1) + "), as in training. The game's acts vary in length: set the last floor of acts 1 and 2 below to match your run."; $("#end1").value = S.ends[0]; $("#end2").value = S.ends[1];
  $("#tabs").innerHTML = TABS.map(t => `<button class="${t == S.tab ? "on" : ""}">${t}</button>`).join("");
  const nh = nearO(), nf = S.floor + AHEAD; $("#offerNote").textContent = `Each number is the change from the headline, in points. Options are scored as you would arrive at floor ${nf}` + (nh == null || BLEND == 0 ? " (the win probability)." : BLEND == 1 ? `, by the chance of beating the act ${nh + 1} boss.` : `, against the act ${nh + 1} boss (${Math.round(BLEND * 100)}%) and the win (${Math.round((1 - BLEND) * 100)}%).`) + ` "No change" shows where you would be doing nothing.`;
  $("#relics").innerHTML = S.relics.map((id, i) => { const r = RELIC[id]; return `<div class="relic rl-${r.rar.toLowerCase()}" title="${r.desc.replace(/"/g, "'")}${r.inm ? "" : " (not in the model)"}"><i>${r.n[0]}</i><span>${r.n}</span><button data-rr="${i}" style="background:none;border:0;color:var(--mute);cursor:pointer">✕</button></div>` }).join("");
  const dl = (id, items) => $(id).innerHTML = items.map(n => `<option value="${n}">`).join("");
  dl("#cardList", CAT.cards.filter(allowedCard).flatMap(c => c.up ? [c.n, c.n + "+"] : [c.n])); dl("#relicList", CAT.relics.filter(relicOk).map(r => r.n)); dl("#eventList", CAT.events.map(e => `${e.n} (${e.act})`)); dl("#ancientList", CAT.relics.filter(r => relicOk(r) && r.rar == "Ancient").map(r => r.n)); dl("#shopList", [...CAT.cards.filter(allowedCard).map(c => c.n), ...CAT.relics.filter(relicOk).map(r => r.n)]);
}
function deckHtml(imps) {
  const order = { Attack: 0, Skill: 1, Power: 2, Curse: 3 }, xv = c => c.cost == "X" ? 9 : (c.cost ?? 9);
  const ts = deckTiles(S.deck).sort((a, b) => (order[CARD[a.id].type] ?? 4) - (order[CARD[b.id].type] ?? 4) || xv(CARD[a.id]) - xv(CARD[b.id]) || (CARD[a.id].n < CARD[b.id].n ? -1 : 1));
  $$("#deckN").forEach(e => e.textContent = S.deck.reduce((s, x) => s + x.c, 0)); $("#deck").className = "dm-" + S.view;
  const imp = t => imps ? imps.get(t.id + "|" + (t.up ? 1 : 0) + "|" + t.ek) : null;
  if (S.view == "list") $("#deck").innerHTML = ts.map(t => { const c = CARD[t.id], d = imp(t); return `<div class="lrow t-${c.type.toLowerCase()} r-${RARC[c.rar] || "basic"} ${t.up ? "up" : ""}" data-id="${t.id}" data-up="${t.up ? 1 : 0}"><span class="orb">${c.cost ?? ""}</span><span class="nm">${c.n}${t.up ? "+" : ""}${t.ek ? ` <i class="enb" title="Enchanted with ${ENCH[t.ek]?.n || t.ek}">✦ ${ENCH[t.ek]?.n || t.ek}</i>` : ""}${t.n > 1 ? ` <small>×${t.n}</small>` : ""}</span><span class="ty">${c.type}</span><span class="rr">${c.rar}</span><span class="ds">${t.up && c.updesc ? c.updesc : c.desc}</span><span class="mono ${d == null ? "" : cls(d)}">${d == null ? "…" : sgn(d)}</span></div>` }).join("");
  else $("#deck").innerHTML = ts.map(t => cardHtml(t.id, { up: t.up, n: t.n, imp: imp(t), acts: true, ek: t.ek })).join("");
  const over = [], caps = CAT.copyCaps; for (const e of S.deck) { const cp = caps[e.id]; if (cp && (e.c > cp[0] || e.u > cp[1])) over.push(`${CARD[e.id].n} ×${e.c}${e.u ? ` (${e.u} upgraded)` : ""}: the data covers ${cp[0]} copies, ${cp[1]} upgraded`) }
  const un = S.deck.filter(e => !CARD[e.id].inm).map(e => CARD[e.id].n), compassNote = S.relics.includes(COMPASS) ? "Golden Compass held: only about 2% of training runs took it and it shifts the floors, so scores for this state are less certain." : "";
  $("#deckNote").innerHTML = [over.length ? (EXTRAP ? "<b>Beyond the training data</b> (extra copies are extrapolated, less reliable): " : "<b>Beyond the training data</b> (extra copies count for nothing): ") + over.join("; ") : "", un.length ? "Not in the model, ignored: " + un.join(", ") : "", compassNote].filter(Boolean).join("<br>")
}
function headsHtml(p, bp) {
  const names = ["Act 1 boss", "Act 2 boss", "Win the run"], past = i => S.floor > BOSS_FLOORS[i], v = [past(0) ? 1 : p[0], past(1) ? 1 : Math.min(p[1], past(0) ? 1 : p[0]), 0]; v[2] = Math.min(p[2], v[1]);
  $("#heads").innerHTML = names.map((n, i) => { const done = i < 2 && past(i), nxt = !done && (i == 0 || past(i - 1)); return `<div class="hd ${done ? "done" : ""} ${nxt ? "next" : ""}"><div class="hl"><span>${n}</span><small>floor ${BOSS_FLOORS[i]}${done ? " · beaten" : nxt ? " · next" : ""}</small></div><div class="track"><div class="fill" style="width:${v[i] * 100}%"></div><div class="base" style="left:${bp[i] * 100}%" title="Starting deck: ${pct(bp[i])}"></div></div><div class="pv mono">${done ? "✓" : pct(v[i])}</div></div>` }).join("");
  $("#hero").textContent = pct(v[2]); const d = (v[2] - bp[2]) * 100; $("#heroD").textContent = sgn(d) + " pts vs. start of run"; $("#heroD").className = "delta " + cls(d)
  return v.slice()   // the headline: every option's change is measured from these numbers (HEADV)
}
async function renderRun() {
  const g = ++gen; renderStatic(); deckHtml(null);
  const base = stateOf(), ts = deckTiles(S.deck), tstates = ts.map(t => stateOf(removeOne(S.deck, t.id, t.up), S.relics, t.ek ? { ench0: enchWithout(t) } : {}));
  let probs; try { probs = await scoreMany([base, startState(), ...tstates]) } catch (e) { return }
  if (g != gen) return;
  HEADV = headsHtml(probs[0], probs[1]);
  const imps = new Map(); ts.forEach((t, i) => imps.set(t.id + "|" + (t.up ? 1 : 0) + "|" + t.ek, (probs[0][2] - probs[2 + i][2]) * 100)); deckHtml(imps);
  drawOffers(g, HEADV, tabCands()); if (OPT.traj) drawTraj(g)
}
async function drawTraj(g) {
  const N = lastFloor(), fl = Array.from({ length: N }, (_, i) => i + 1); let P; try { P = await scoreMany(fl.map(f => stateOf(S.deck, S.relics, { floor: f }))) } catch (e) { return } if (g != gen) return;
  P = P.map((p, i) => { const f = i + 1, a1 = f > BOSS_FLOORS[0] ? 1 : p[0], a2 = f > BOSS_FLOORS[1] ? 1 : Math.min(p[1], a1); return [p[0], Math.min(p[1], a1), Math.min(p[2], a2)] });   // same ordering as the bars: a later goal can't beat an earlier one
  const W = 640, H = 190, L = 34, R = 10, T = 12, B = 24, X = f => L + (f - 1) / (N - 1) * (W - L - R), Y = p => T + (1 - p) * (H - T - B), line = (i, a, b) => { let d = ""; for (let f = a; f <= b; f++) d += (d ? "L" : "M") + X(f).toFixed(1) + " " + Y(P[f - 1][i]).toFixed(1); return d };
  let s = ""; for (const p of [0, .25, .5, .75, 1]) s += `<line x1="${L}" x2="${W - R}" y1="${Y(p)}" y2="${Y(p)}" class="gl"/><text x="${L - 6}" y="${Y(p) + 4}" class="ax" text-anchor="end">${p * 100}</text>`;
  [[1, BOSS_FLOORS[0], "Act 1"], [BOSS_FLOORS[0] + 1, BOSS_FLOORS[1], "Act 2"], [BOSS_FLOORS[1] + 1, N, "Act 3"]].forEach(([a, b, n], i) => { s += `<text x="${(X(a) + X(b)) / 2}" y="${H - 6}" class="ax" text-anchor="middle">${n}</text>`; if (i) s += `<line x1="${X(a - .5)}" x2="${X(a - .5)}" y1="${T}" y2="${H - B}" class="sep"/>` });
  s += `<path d="${line(2, 1, N)}" class="l3"/><path d="${line(0, 1, BOSS_FLOORS[0])}" class="l1"/><path d="${line(1, 1, BOSS_FLOORS[1])}" class="l2"/><line x1="${X(S.floor)}" x2="${X(S.floor)}" y1="${T}" y2="${H - B}" class="cur"/><circle cx="${X(S.floor)}" cy="${Y(P[S.floor - 1][2])}" r="5" class="dot"/>`;
  $("#traj").innerHTML = `<svg viewBox="0 0 ${W} ${H}" style="width:100%;height:auto">${s}<rect x="${L}" y="0" width="${W - L - R}" height="${H}" fill="transparent" id="trajHit"/></svg>`;
  $("#trajHit").onclick = e => { const r = e.target.getBoundingClientRect(); setFloor(1 + Math.round((e.clientX - r.left) / r.width * (N - 1))) }
}
const lastFloor = () => Math.min(MAXF, bossFloors()[2]);   // the run ends with the act 3 boss (the second boss at ascension 10): 48, or 49 at A10 with the default act lengths
function setFloor(f) { f = Math.max(1, Math.min(lastFloor(), +f)); if (f == S.floor) return; mutate(() => { S.floor = f }) }
window.setFloor = setFloor;

/* ---- events */
document.addEventListener("click", e => {
  const c = e.target.closest("#chars button"); if (c) { if (c.dataset.c != S.ch && (hist.length == 0 || confirm(`Switch to ${CAT.chars[c.dataset.c].name}? This resets the current run.`))) { pushHist(); resetRun(c.dataset.c); renderRun() } return }
  const b = e.target.closest("#bosses button"); if (b) { mutate(() => { S.boss[b.dataset.k] = S.boss[b.dataset.k] == b.dataset.b ? "" : b.dataset.b; if (S.boss.act3b && S.boss.act3b == S.boss.act3) S.boss.act3b = "" }); return }
  const t = e.target.closest("#tabs button"); if (t) { S.tab = t.textContent; S.pool = false; renderRun(); return }
  const rr = e.target.closest("[data-rr]"); if (rr) { mutate(() => S.relics.splice(+rr.dataset.rr, 1)); return }
  const a = e.target.closest(".card .acts button"); if (a) { const card = a.closest(".card"), id = card.dataset.id, up = card.dataset.up == "1", ek = card.dataset.ek || ""; if (a.dataset.a == "ench") { openEnch(id, up, ek); return }
    const entry = () => { const l = enchEntries(id); S.ench[id] = l; const i = l.findIndex(x => x.k == ek && !!x.up == up); return l[i >= 0 ? i : l.findIndex(x => x.k == ek)] };
    mutate(() => { if (a.dataset.a == "add") S.deck = addCard(S.deck, id, up); else if (a.dataset.a == "down") { if (ek) { const x = entry(); if (x) x.up = false } S.deck = downgradeOne(S.deck, id) } else if (a.dataset.a == "rm") { if (ek) { const x = entry(), l = S.ench[id]; if (x) l.splice(l.indexOf(x), 1); if (!l.length) delete S.ench[id] } S.deck = removeOne(S.deck, id, up) } else if (CARD[id].up && !up) { if (ek) { const x = entry(); if (x) x.up = true } S.deck = upgradeOne(S.deck, id) } }); return }
  const v = e.target.closest("#viewToggle button"); if (v) { S.view = v.dataset.m; mkToggle(); deckHtml(null); renderRun() }
});
function mkToggle() { $("#viewToggle").innerHTML = [["cards", "Cards"], ["compact", "Compact"], ["list", "List"]].map(([k, l]) => `<button class="${S.view == k ? "on" : ""}" data-m="${k}">${l}</button>`).join("") }
$("#floor").oninput = e => setFloor(e.target.value); $("#floorNext").onclick = () => setFloor(S.floor + 1); $("#floorPrev").onclick = () => setFloor(S.floor - 1);
[["#hp", "hp"], ["#mhp", "mhp"], ["#gold", "gold"]].forEach(([s, k]) => $(s).onchange = e => mutate(() => { S[k] = Math.max(k == "mhp" ? 1 : 0, +e.target.value || 0); if (S.hp > S.mhp) S.hp = S.mhp }));
/* V12 (build input): the game build the run is on, and the note when the boss input is masked for this build and ascension (min_ascension per act from /api/builds, the table the model was trained with) */
let BUILDS = null;
const v12 = () => (MODELS.find(m => m.id == MODEL) || {}).builds === true;
const maskNote = () => { if (!BUILDS || !v12()) return ""; const mn = BUILDS.min_ascension[S.build || BUILDS.default] || [0, 0, 0], a = S.floor <= S.ends[0] ? 1 : S.floor <= S.ends[1] ? 2 : 3; return [0, 1, 2].slice(0, a).some(k => S.asc < mn[k]) ? `<div class="note">${BUILDS.note}</div>` : "" };
fetch("/api/builds").then(r => r.json()).then(j => { BUILDS = j; if (!S.build) S.build = j.default; $("#build").innerHTML = j.builds.map(b => `<option value="${b}">${b}</option>`).join(""); $("#build").value = S.build; $("#build").onchange = e => mutate(() => { S.build = e.target.value }); $("#buildBox").style.display = v12() ? "" : "none" }).catch(() => { });
$("#asc").innerHTML = Array.from({ length: 11 }, (_, i) => `<option value="${i}">Ascension ${i}</option>`).join(""); $("#asc").onchange = e => mutate(() => { const prev = S.asc; S.asc = +e.target.value; if (S.floor <= 1) { const i = S.deck.findIndex(x => x.id == "ASCENDERS_BANE"); if (S.asc >= BANE_ASC && i < 0) S.deck.push({ id: "ASCENDERS_BANE", c: 1, u: 0 }); else if (S.asc < BANE_ASC && i >= 0 && S.deck[i].c == 1) S.deck.splice(i, 1); if (S.hp == startHp(S.mhp, prev)) S.hp = startHp(S.mhp) } });   // on floor 1 the starting curse and the starting HP follow the ascension (HP only if you have not changed it)
$("#end1").onchange = () => mutate(() => { S.ends[0] = Math.max(10, Math.min(20, +$("#end1").value || 17)); if (S.ends[1] <= S.ends[0] + 10) S.ends[1] = S.ends[0] + 10 });
$("#end2").onchange = () => mutate(() => { S.ends[1] = Math.max(S.ends[0] + 10, Math.min(40, +$("#end2").value || 33)) });
$("#undo").onclick = () => { const h = hist.pop(); if (!h) return; Object.assign(S, { dread: false }, JSON.parse(h)); renderRun() };
// Dread mode (2026-12-23): its own flag, sent with every state; it implies ascension 10 (every ascension modifier is on), so turning it on sets A10 the way the ascension box does
$("#dread").onchange = e => { const on = e.target.checked; if (on && S.asc != 10) { $("#asc").value = 10; $("#asc").onchange({ target: $("#asc") }) } else pushHist(); S.dread = on; renderRun() };
$("#resetRun").onclick = () => { if (confirm("Back to floor 1 with the starting deck?")) { resetRun(); renderRun() } };
$("#relicAdd").onclick = () => { const r = searchRelic($("#relicIn").value); if (r.err) { $("#relicErr").textContent = r.err; return } $("#relicErr").textContent = ""; $("#relicIn").value = ""; mutate(() => S.relics.push(r.id)) };
$("#relicIn").onkeydown = e => { if (e.key == "Enter") $("#relicAdd").click() };
document.addEventListener("mouseover", e => { const r = e.target.closest(".lrow"), p = $("#pop"); if (!r) { p.style.display = "none"; return } p.innerHTML = cardHtml(r.dataset.id, { up: r.dataset.up == "1" }); p.style.display = "block"; const b = r.getBoundingClientRect(); p.style.top = Math.max(8, Math.min(innerHeight - 270, b.top - 120)) + "px"; p.style.left = Math.min(innerWidth - 200, b.left + b.width * .45) + "px" });
/* saves */
async function openSaves() {
  const box = $("#ovBox"), j = await (await fetch("/api/saves")).json();
  box.innerHTML = `<div class="ovh"><h2>Saves</h2><button class="b" onclick="closeOv()">✕ Close</button></div><div class="srch"><input id="saveName" placeholder="Name this run…"><button class="b pri" id="saveDo">Save current run</button></div>` + (j.saves.length ? j.saves.map(s => `<div class="savrow"><div class="nm"><b>${s.name}</b><div class="note">${CAT.chars[s.data.ch].name} · floor ${s.data.floor}${s.data.asc != null ? ` · A${s.data.asc}` : ""} · ${new Date(s.saved * 1000).toLocaleString()}</div></div><button class="b" data-load="${s.name}">Load</button><button class="b" data-over="${s.name}" title="Replace this save with the current run">Overwrite</button><button class="b" data-del2="${s.name}">Delete</button></div>`).join("") : '<p class="note">No saves yet.</p>');
  $("#ov").classList.add("on");
  $("#saveDo").onclick = async () => { const n = $("#saveName").value.trim(); if (!n) return; if (j.saves.some(x => x.name == n) && !confirm(`A save named "${n}" exists. Replace it?`)) return; put(n) };
  const put = async n => { await fetch("/api/saves", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name: n, data: JSON.parse(snap()) }) }); openSaves() };
  $$("[data-over]").forEach(b => b.onclick = () => { if (confirm(`Replace the save "${b.dataset.over}" with the current run?`)) put(b.dataset.over) });
  $$("[data-load]").forEach(b => b.onclick = () => { const s = j.saves.find(x => x.name == b.dataset.load); pushHist(); Object.assign(S, { dread: false }, s.data); closeOv(); renderRun() });
  $$("[data-del2]").forEach(b => b.onclick = async () => { await fetch("/api/saves/delete", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify({ name: b.dataset.del2 }) }); openSaves() })
}
function openEnch(id, up, ek) {
  const c = CARD[id], kinds = (CAT.enchants || []).filter(e => enchOk(e.id, id));
  $("#ovBox").innerHTML = `<div class="ovh"><h2>Enchant ${c.n}${up ? "+" : ""}</h2><button class="b" onclick="closeOv()">✕ Close</button></div>
   <p class="note">${ek ? `This copy has <b>${ENCH[ek]?.n || ek}</b>. Pick another to replace it, or remove it.` : "Pick the enchantment for one copy. It becomes a card of its own in the deck, like an upgrade."} ${ENCH_CAVEAT}</p>
   ${ek ? `<button class="b" data-enrm style="margin-bottom:8px">Remove ${ENCH[ek]?.n || ek}</button>` : ""}
   <div class="enpick">${kinds.map(e => `<button class="b ${e.id == ek ? "on" : ""}" data-enadd="${e.id}"><b>${e.n}</b><small>${e.d}</small></button>`).join("")}</div>`;
  const idx = l => { const i = l.findIndex(x => x.k == ek && !!x.up == up); return i >= 0 ? i : l.findIndex(x => x.k == ek) };
  $$("#ovBox [data-enadd]").forEach(b => b.onclick = () => { closeOv(); mutate(() => { const l = enchEntries(id), i = ek ? idx(l) : -1; if (i >= 0) l[i] = { ...l[i], k: b.dataset.enadd }; else l.push({ k: b.dataset.enadd, up }); S.ench[id] = l }) });
  const rm = $("#ovBox [data-enrm]"); if (rm) rm.onclick = () => { closeOv(); mutate(() => { const l = enchEntries(id); l.splice(idx(l), 1); if (l.length) S.ench[id] = l; else delete S.ench[id] }) };
  $("#ov").classList.add("on")
}
window.closeOv = () => $("#ov").classList.remove("on"); $("#ov").onclick = e => { if (e.target.id == "ov") closeOv() }; $("#saveBtn").onclick = openSaves;
/* pages */
function showPage(p) { $$(".page").forEach(e => e.classList.toggle("on", e.id == "p-" + p)); $$("nav button[data-p]").forEach(b => b.classList.toggle("on", b.dataset.p == p)); if (p == "setup") renderSetup(); if (p == "models") renderModels(); scrollTo(0, 0) }
$$("nav button[data-p]").forEach(b => b.onclick = () => showPage(b.dataset.p));
let setupCh = "IRONCLAD";
function renderSetup() {
  const C = CAT.chars[setupCh];
  $("#setupChars").innerHTML = CHARS.map(n => { const c = CAT.chars[n]; return `<button class="${n == setupCh ? "on" : ""}" data-c="${n}" style="--cc:${CHCOL[n]}">${emblemSvg(n, CHCOL[n], 84)}<b>${c.name.replace("The ", "")}</b><small>${c.hp} HP · ${c.energy} energy</small></button>` }).join("");
  $("#setupChars").onclick = e => { const b = e.target.closest("button"); if (b) { setupCh = b.dataset.c; document.documentElement.style.setProperty("--cc", CHCOL[setupCh]); renderSetup() } };
  const r = RELIC[C.relics[0]]; $("#setupInfo").innerHTML = `<h1><em>${C.name}</em></h1><p class="note">${C.blurb}</p><div class="chips"><span>${C.hp} max HP</span><span id="setupHp">${startHp(C.hp, +$("#setupAsc").value)} HP after Neow</span><span>${C.gold} gold</span><span>${C.energy} energy</span><span>Relic: <b>${r.n}</b></span></div><p class="note">${r.desc}</p>`;
  $("#setupDeck").innerHTML = Object.entries(C.deck).map(([id, n]) => cardHtml(id, { n })).join("")
}
$("#setupAsc").innerHTML = Array.from({ length: 11 }, (_, i) => `<option value="${i}" ${i == 10 ? "selected" : ""}>Ascension ${i}</option>`).join(""); $("#setupAsc").onchange = () => renderSetup();
$("#startRun").onclick = () => { S.dread = $("#setupDread").checked; S.asc = S.dread ? 10 : +$("#setupAsc").value; resetRun(setupCh); showPage("run"); renderRun() };
$("#setupDread").onchange = e => { $("#setupAsc").disabled = e.target.checked; if (e.target.checked) $("#setupAsc").value = 10; renderSetup() };
const f4 = x => x.toFixed(4);
function renderModels() {
  $("#dirTbl").innerHTML = `<tr><th></th><th>Model</th><th>Kind</th><th>Parameters</th><th>Validation log loss</th><th>Saved</th></tr>` + MODELS.map(x => `<tr class="${x.id == MODEL ? "on" : ""}"><td><button class="b" data-use="${x.id}">${x.id == MODEL ? "In use" : "Use"}</button></td><td><b>${x.label}</b><br><small class="mono">${x.id}</small></td><td>${x.kind == "set" ? "set transformer" : "MLP"}</td><td class="mono">${x.params.toLocaleString()}</td><td class="mono">${x.val ? x.val.toFixed(4) : "—"}</td><td class="mono">${x.saved ? new Date(x.saved * 1000).toLocaleString() : "production"}</td></tr>`).join("");
  $$("#dirTbl [data-use]").forEach(b => b.onclick = () => { $("#modelSel").value = b.dataset.use; $("#modelSel").onchange() });
  const m = CAT.model, names = { beat_act1_boss: "Act 1 boss", beat_act2_boss: "Act 2 boss", win: "Win the run" };
  $("#modelName").textContent = m.name; $("#modelWhy").textContent = m.reason;
  $("#modelTbl").innerHTML = `<tr><th>Head</th><th>Rows</th><th>Base rate</th><th>Log loss</th><th>AUC</th><th>ECE</th><th>Brier</th><th>Precision</th><th>Recall</th><th>F1</th></tr>` + Object.entries(m.heads).map(([k, h]) => `<tr><td><b>${names[k]}</b></td><td class="mono">${h.rows.toLocaleString()}</td><td class="mono">${pct(h.mean_y)}</td><td class="mono">${f4(h.log_loss)}</td><td class="mono"><div class="mbar"><i style="width:${(h.auc - .5) / .5 * 100}%"></i></div>${f4(h.auc)}</td><td class="mono">${f4(h.ece)}</td><td class="mono">${f4(h.brier)}</td><td class="mono">${f4(h.precision)}</td><td class="mono">${f4(h.recall)}</td><td class="mono">${f4(h.f1)}</td></tr>`).join("");
  const names2 = { beat_act1_boss: "Act 1 boss", beat_act2_boss: "Act 2 boss", win: "Win the run" };
  $("#modelCmp").innerHTML = m.single ? `<p class="note" style="margin-top:12px"><b>Members:</b> ${m.members.map(x => `<span class="mono">${x}</span>`).join(", ")}. The page shows the mean of the members' probabilities for every state (a steadier read than one seed: the seeds differ by a median 3.6 points on the win probability), then the Platt layer when it is on. It costs three forward passes per state (about 3x the compute) for about 0.001 to 0.002 log loss over a single model, and mostly takes seed wobble out of the options. The single model stays pickable as <span class="mono">production-single</span>.</p>
    <div class="tblwrap"><table><tr><th>Log loss, every state</th><th>Ensemble</th><th>Single model (${m.single.name})</th><th>Gain</th></tr>${Object.keys(names2).map(k => `<tr><td><b>${names2[k]}</b></td><td class="mono">${f4(m.heads[k].log_loss)}</td><td class="mono">${f4(m.single.heads[k].log_loss)}</td><td class="mono ${cls(m.single.heads[k].log_loss - m.heads[k].log_loss)}">${sgn((m.single.heads[k].log_loss - m.heads[k].log_loss) * 1000)}<small> e-3</small></td></tr>`).join("")}</table></div>` : "";
  $("#modelMeta").innerHTML = `<div><b>${m.data.pretrain.toLocaleString()}</b><small>pretrain runs</small></div><div><b>${m.data.finetune.toLocaleString()}</b><small>finetune runs (${m.finetune_from} on)</small></div><div><b>${m.data.test.toLocaleString()}</b><small>test runs</small></div><div><b>${m.builds}</b><small>game builds</small></div>`
}
if ($("#extrap")) { const applyOpts = () => { $("#trajPanel").style.display = OPT.traj ? "" : "none"; if (!OPT.traj) $("#traj").innerHTML = "" };
$("#optTraj").checked = OPT.traj; applyOpts();
$("#optDraws").value = EV_DRAWS; $("#optDraws").onchange = () => { EV_DRAWS = Math.max(1, Math.min(100000, Math.round(+$("#optDraws").value) || 100)); $("#optDraws").value = EV_DRAWS; OPT.draws = EV_DRAWS; localStorage.setItem("sts2opts", JSON.stringify(OPT)); cache.clear(); renderRun() };
{ const bl = () => { $("#optBlendV").textContent = Math.round(BLEND * 100) + "%" }; $("#optBlend").value = Math.round(BLEND * 100); bl();
  $("#optBlend").oninput = () => { BLEND = +$("#optBlend").value / 100; bl() };
  $("#optBlend").onchange = () => { BLEND = +$("#optBlend").value / 100; OPT.blend = BLEND; localStorage.setItem("sts2opts", JSON.stringify(OPT)); bl(); renderRun() } }
$("#optTraj").onchange = () => { OPT.traj = $("#optTraj").checked; localStorage.setItem("sts2opts", JSON.stringify(OPT)); applyOpts(); renderRun() };
$("#extrap").checked = EXTRAP; $("#extrap").onchange = () => { EXTRAP = $("#extrap").checked; localStorage.setItem("sts2extrap", EXTRAP ? "1" : "0"); cache.clear(); renderRun() } };
$("#calib").checked = CAL; $("#calib").onchange = () => { CAL = $("#calib").checked; localStorage.setItem("sts2cal", CAL ? "1" : "0"); cache.clear(); renderRun() };
$("#modelSel").onchange = () => { MODEL = $("#modelSel").value; localStorage.setItem("sts2model", MODEL); cache.clear(); renderCalNote(); renderRun(); if ($("#p-models").classList.contains("on")) renderModels() };
window.addEventListener("focus", loadModels);
mkToggle(); resetRun(); loadModels().then(renderRun);
