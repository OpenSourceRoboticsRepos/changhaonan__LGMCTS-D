"""Tables from the raw records: analyse.py OUT_DIR [H5_DIR]"""
import json
import os
import sys
from collections import Counter, defaultdict

import numpy as np
from own_check import all_ok, pattern_ok
from scipy.stats import binomtest
from shapely.geometry import Polygon

out = sys.argv[1]


def load(n):
    f = os.path.join(out, n)
    if not os.path.exists(f):
        return None
    with open(f) as h:
        return json.load(h)


def w(k, n):
    if n == 0:
        return "-"
    c = binomtest(int(k), int(n)).proportion_ci(method="wilson")
    return f"{k}/{n} {100 * k / n:.1f}% [{100 * c.low:.1f}-{100 * c.high:.1f}]"


def kinds(r):
    ks = [g["type"].split(":")[-1] for g in r.get("goals", [])]
    return "+".join(ks) or "none"


print("== ELGR-style scenes")
tab = {}
for s in ("A", "B"):
    for m in ("mcts", "gt"):
        d = load(f"{s}_{m}.json")
        if not d:
            continue
        R = d["scenes"]
        tab[s, m] = {r["scene"]: r for r in R}
        done = [r for r in R if r["stage"] == "done"]
        print(f"-- {s} {m}: SRp {w(sum(r.get('plan', False) for r in R), len(R))} | SRep {w(sum(r.get('plan', False) and r.get('exe', False) for r in R), len(R))}"
              f" | exe alone {w(sum(r.get('exe', False) for r in R), len(R))} | crashes {Counter(r['stage'] + ' ' + r.get('error', '')[:70] for r in R if r['stage'] != 'done')}")
        print("   actions mean", np.mean([len(r["actions"]) for r in done]), "iters median/max", np.median([r["iters"] for r in done]), max(r["iters"] for r in done),
              "at cap", sum(r["iters"] >= 10000 for r in done), "plan s median/max", np.median([r["plan_time"] for r in done]), max(r["plan_time"] for r in done),
              "authors' json", d["authors_result"])
        c = defaultdict(list)
        for r in R:
            c[kinds(r)].append(r.get("plan", False) and r.get("exe", False))
        print("   by pattern", {k: w(sum(v), len(v)) for k, v in c.items()})
        need = [len({i for g in r["goals"] for i in (g["obj_ids"] if "spatial" not in g["type"] or m == "gt" else g["obj_ids"][1:])}) for r in done]
        ex = [len(r["actions"]) - n for r, n in zip(done, need) if r["plan"]]
        print("   plans with extra (obstacle/repeated) moves", w(sum(e > 0 for e in ex), len(ex)), "mean extra", np.mean(ex))
        ag = Counter((bool(r["exe"]), all_ok(r["goals"], r["final"])) for r in done)
        shape = Counter((bool(r["exe"]), all_ok([g for g in r["goals"] if "spatial" not in g["type"]], r["final"])) for r in done)
        sp = [pattern_ok(g, r["final"]) for r in done for g in r["goals"] if "spatial" in g["type"]]
        print("   authors exe vs own test (authors, own):", dict(ag), "| shape goals only", dict(shape), "| spatial goals met (never tested by the authors)", w(sum(sp), len(sp)))
        print("   own SRep", w(sum(r["plan"] and all_ok(r["goals"], r["final"]) for r in done), len(R)))
        if m == "mcts":
            print("   START layout (random) passes authors' test", w(sum(r["init_check"] for r in R if "init_check" in r), len(R)),
                  "| own test", w(sum(all_ok(r["goals"], r["init"]) for r in R if "init" in r), len(R)))
            c = defaultdict(list)
            for r in R:
                if "init" in r:
                    c[kinds(r).split("+")[0]].append((r["init_check"], all_ok(r["goals"][:1], r["init"])))
            print("   start layout by shape (authors, own shape only)", {k: (w(sum(a for a, _ in v), len(v)), w(sum(b for _, b in v), len(v))) for k, v in c.items()})
        if s == "A":
            up = [any(r["final"][k][2] > r["init"][k][2] + 0.01 for k in r["final"]) for r in done]
            print("   scenes with an object resting >1 cm above its start height", w(sum(up), len(up)))
            mv = [np.hypot(*(np.array(r["final"][k][:2]) - r["init"][k][:2])) for r in done for k in r["final"] if int(k) not in {a["obj_id"] for a in r["actions"]}]
            print("   objects never picked but displaced >1 cm", w(sum(x > 0.01 for x in mv), len(mv)))
    g = tab.get((s, "gt"))
    if g and (s, "mcts") in tab:
        for lab, f in (("SRp", lambda r: bool(r.get("plan", False))), ("SRep", lambda r: bool(r.get("plan", False) and r.get("exe", False))),
                       ("own SRep", lambda r: bool(r.get("plan", False) and "final" in r and all_ok(r["goals"], r["final"])))):
            a = [(f(tab[s, "mcts"][k]), f(v)) for k, v in g.items()]
            b10, b01 = sum(x and not y for x, y in a), sum(y and not x for x, y in a)
            print(f"   paired {s} {lab}: LGMCTS {w(sum(x for x, _ in a), len(a))} PMCTS {w(sum(y for _, y in a), len(a))} only-LGMCTS {b10} only-PMCTS {b01}"
                  f" p={binomtest(b10, b10 + b01).pvalue if b10 + b01 else 1:.3g}")

print("== Table I")
paper = {"line": 95.99, "circle": 95.25, "tower": 100, "dinner": 100}
for q in ("line", "circle", "tower", "dinner"):
    R = load(f"sf_{q}.json")
    if not R:
        continue
    U = [r for r in R if "skip" not in r]
    ok = [bool(r.get("plan") and r.get("check", {}).get("ok")) for r in U]
    print(f"-- {q} paper {paper[q]}: {w(sum(ok), len(U))} skipped {len(R) - len(U)} plan failed {sum(r.get('plan') is False for r in U)}"
          f" errors {Counter(r['error'][:40] for r in U if 'error' in r and r.get('plan') is not False)} iters median {np.median([r['iters'] for r in U if 'iters' in r])}"
          f" plan s median {np.median([r['time'] for r in U if 'time' in r]):.1f}")
    print("   by number of goal objects", {n: w(sum(o for o, r in zip(ok, U) if r["n_goal"] == n), sum(r["n_goal"] == n for r in U)) for n in sorted({r["n_goal"] for r in U})},
          "goals empty", sum(not r.get("goals") for r in U))
    for key in ("init_check", "random_check", "dataset_goal_check"):
        V = [r[key] for r in U if key in r]
        print(f"   {key}: ok {w(sum(v['ok'] for v in V), len(V))} pattern {w(sum(v['pattern'] for v in V), len(V))} no collision {w(sum(v['nocol'] for v in V), len(V))}")
    ag, neg, tot, far, dis = Counter(), 0, 0, [], []
    for r, o in zip(U, ok):
        if "final" not in r or "hulls" not in r:
            continue
        res = []
        for sgn in (-1, 1):
            P = {}
            for i, h in r["hulls"].items():
                x = r["final"][i]
                t = sgn * x[5]
                rot = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
                P[i] = Polygon(np.array(h) @ rot.T + x[:2]).buffer(-0.005)
            tow = [set(map(str, g["obj_ids"])) for g in r["goals"] if g["type"] == "pattern:tower"]
            stack = set().union(*tow) if tow else set()
            ks = list(P)
            res.append(any(P[a].intersects(P[b]) for x, a in enumerate(ks) for b in ks[x + 1:] if not (a in stack and b in stack)))
        pat = all_ok(r["goals"], r["final"], flip_xy=False, rmax=1.0)
        ag[(o, bool(pat and not res[0]))] += 1
        ag["pattern_own"] += pat
        ag["collision_own"] += res[0]
        ag["collision_other_sign"] += res[1]
        xy = np.array([v[:2] for v in r["final"].values()])
        far.append(np.ptp(xy, axis=0).max())
    print("   (authors, own):", dict(ag), "| extent of the arrangement m: median", np.median(far), "max", max(far), "over 0.8 m:", w(sum(f > 0.8 for f in far), len(far)))

rep = load("repeat.json")
if rep:
    by = defaultdict(dict)
    for r in rep:
        if "run" in r:
            by[r["scene"]][r["run"]] = r

    def same(a, b):
        return json.dumps(a.get("actions")) == json.dumps(b.get("actions"))

    F = [v for v in by.values() if len(v) == 8]
    print("== Repeatability, scenes", len(F), "same seed twice identical", sum(same(v["s0"], v["s0again"]) for v in F),
          "| with the sampler generator reset", sum(same(v["s0fixA"], v["s0fixB"]) for v in F))
    print("   plan success per seed", {k: w(sum(v[k].get("plan", False) for v in F), len(F)) for k in ("s0", "s1", "s2", "s3", "s4")},
          "all five agree", sum(len({v[k].get("plan", False) for k in ("s0", "s1", "s2", "s3", "s4")}) == 1 for v in F),
          "actions spread", np.mean([np.ptp([len(v[k].get("actions", [])) for k in ("s0", "s1", "s2", "s3", "s4")]) for v in F]))
rel = load("scenes_R.json")
if rel:
    ok = [r for r in rel if "scene" in r]
    print("== Released generator:", len(ok), "episodes, seeds", [r["seed"] for r in ok], "different start layouts", len({json.dumps(r["start"]) for r in ok}))
for s in ("A", "B"):
    x = load(f"scenes_{s}.json")
    if x:
        ok = [r for r in x if "scene" in r]
        gp = [all_ok(r["goals"], {**r["start"], **r["goal_poses"]}) for r in ok]
        sg = [pattern_ok(g, r["goal_poses"]) for r in ok for g in r["goals"] if "spatial" in g["type"]]
        print(f"== Scenes {s}: {len(ok)} ok, {len(x) - len(ok)} failed {Counter(r['error'][:60] for r in x if 'error' in r)}; goal layout passes own test {w(sum(gp), len(gp))}, spatial only {w(sum(sg), len(sg))};"
              f" number of goals {Counter(len(r['goals']) for r in ok)}; objects {Counter(len(r['start']) for r in ok)}")
