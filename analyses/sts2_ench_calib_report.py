"""Per kind: observed vs predicted-with vs predicted-without (win head, points), run-clustered SE of observed - predicted. Basic-card subset too. usage: calib_report.py <csv.gz>"""
import sys, numpy as np, pandas as pd
d = pd.read_csv(sys.argv[1])


def wm(g, col):
    return (g[col] * g.wt).sum() / g.wt.sum()


def se(g, col):   # run-clustered SE of the weighted mean of col
    x = g.assign(v=g[col] * g.wt); r = x.groupby("run_hash").agg(s=("v", "sum"), w=("wt", "sum")); m = r.s.sum() / r.w.sum()
    return np.sqrt(((r.s - m * r.w) ** 2).sum()) / r.w.sum()


def line(name, g):
    g = g.assign(rw=g.yw - g.ww, ro=g.yw - g.ow)
    return dict(kind=name, runs=g.run_hash.nunique(), rows=len(g), obs=100 * wm(g, "yw"), with_=100 * wm(g, "ww"), without=100 * wm(g, "ow"),
                obs_minus_with=100 * wm(g, "rw"), se=100 * se(g, "rw"), obs_minus_without=100 * wm(g, "ro"))


out = [line(k, g) for k, g in d.groupby("kind")]
out += [line(k + " (basic)", g) for k, g in d[d.basic].groupby("kind") if g.run_hash.nunique() >= 100]
o = pd.DataFrame(out).set_index("kind"); o["effect"] = o.with_ - o.without
pd.set_option("display.width", 220)
print(o.round(2).sort_values("effect").to_string())
# act-1 boss head on act-1 states
a = d[d.act == 1]
t = a.groupby("kind").apply(lambda g: pd.Series(dict(runs=g.run_hash.nunique(), obs=100 * wm(g, "y1"), with_=100 * wm(g, "w1"), without=100 * wm(g, "o1"))))
print("\nact 1 boss head, act-1 states\n", t[t.runs >= 100].round(2).to_string())
