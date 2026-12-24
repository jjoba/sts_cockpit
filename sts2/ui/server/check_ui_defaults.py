"""Checks that the act lengths the UI hard-codes match the constants the survival models use (set_net.ACT_ENDS) and what scripts/check_build.py verifies against a game build.

  ../sts_cockpit_venv/bin/python -I ui/server/check_ui_defaults.py [--build]

The UI defaults: act 1 ends on floor 17 and act 2 on 33 (`ends: [17, 33]` in web/app.js and ACT_END in server/engine.py); act 3 ends 15 floors after act 2, 16 at ascension 10 and above (second act-3
boss); the Golden Compass moves the end of act 2 to 35. With --build it also runs check_build.py on the newest game build (exit code 1 if that fails). Run it when the data gets a new build."""
import os, re, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
sys.path.insert(0, HERE)
import set_net, engine

js = open(os.path.join(ROOT, "ui", "web", "app.js")).read()
checks = [
    ("engine.ACT_END == set_net.ACT_ENDS[:2]", tuple(engine.ACT_END) == tuple(set_net.ACT_ENDS[:2])),
    ("app.js default ends [17, 33]", "ends: [17, 33]" in js and "S.ends = [17, 33]" in js),
    ("app.js act 3 length 15 (16 at A10)", "S.ends[1] + (S.asc >= 10 ? 16 : 15)" in js and set_net.ACT_ENDS[2] - set_net.ACT_ENDS[1] == 15),
    ("app.js compass moves act 2 end 33 <-> 35", "S.ends[1] == 33) S.ends[1] = 35" in js and "S.ends[1] == 35) S.ends[1] = 33" in js),
]
bad = 0
for name, ok in checks:
    print(("PASS " if ok else "FAIL ") + name)
    bad += not ok
if "--build" in sys.argv:
    bad += subprocess.run([sys.executable, "-I", os.path.join(ROOT, "scripts", "check_build.py"), "--builds", "newest"]).returncode != 0
sys.exit(1 if bad else 0)
