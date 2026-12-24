"""Profile a Spire Codex run export sample (JSONL). Usage: python -I scripts/profile_sample.py <file.jsonl>"""
import json, sys, collections

C = collections.Counter
rows = [json.loads(l) for l in open(sys.argv[1])]
n = len(rows)
print("runs", n)
print("build_id", C(r["build_id"] for r in rows).most_common(5))
print("game_mode", C(r["game_mode"] for r in rows))
print("platform", C(r["platform_type"] for r in rows))
print("schema_version", C(r["schema_version"] for r in rows))
print("players per run", C(len(r["players"]) for r in rows))
print("modifiers nonempty", sum(bool(r["modifiers"]) for r in rows))
print("win / abandoned", sum(r["win"] for r in rows), sum(r["was_abandoned"] for r in rows))
print("ascension", sorted(C(r["ascension"] for r in rows).items()))
solo = [r for r in rows if len(r["players"]) == 1]
print("solo", len(solo))
print("character (solo)", C(r["players"][0]["character"] for r in solo))
print("solo standard win rate (not abandoned)",
      sum(r["win"] for r in solo if not r["was_abandoned"]) / max(1, sum(not r["was_abandoned"] for r in solo)))
print("player_token present", sum(r["player_token"] is not None for r in rows))
print("player keys", sorted({k for r in rows for p in r["players"] for k in p}))
p = solo[0]["players"][0]
print("deck sample", p["deck"][:3])
print("relics sample", p.get("relics", [])[:3])
mp = solo[0]["map_point_history"]
print("acts in history", len(mp), "points per act", [len(a) for a in mp])
pt = mp[0][1]
print("point keys", sorted(pt))
print("player_stats keys", sorted({k for a in mp for q in a for s in q["player_stats"] for k in s}))
print("point types", C(q["map_point_type"] for r in solo for a in r["map_point_history"] for q in a).most_common())
