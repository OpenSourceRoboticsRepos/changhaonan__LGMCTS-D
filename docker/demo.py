"""Demo: make a few scenes with the authors' generator, plan and execute them with LGMCTS, check the result.

Offline, headless, about one or two minutes on two cores. Goals come from the scene files (a perfect parser), not from GPT.
"""
import os
import sys
import tempfile

import matplotlib
import numpy as np

import replicate
from own_check import all_ok

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

N = int(os.environ.get("N_SCENES", "5"))
out = os.environ.get("OUT_DIR") or tempfile.mkdtemp()
data = os.path.join(tempfile.mkdtemp(), "scenes")
replicate.gen(data, N, "A")
recs = replicate.elgr(data, N, False, "raw_mask", os.path.join(out, "demo.json"))

fig, axes = plt.subplots(2, N, figsize=(3.2 * N, 4.6), squeeze=False)
print("\n[demo] scene goals                     plan  actions  planning steps  authors' test  own test")
good = 0
for i, r in enumerate(recs):
    goals = "+".join(g["type"].split(":")[-1] for g in r.get("goals", []))
    own = "final" in r and all_ok(r["goals"], r["final"])
    good += bool(r.get("plan") and r.get("exe"))
    print(f"[demo] {i:5d} {goals:25s} {str(r.get('plan')):5s} {len(r.get('actions', [])):7d} {r.get('iters', 0):15d}  {str(r.get('exe')):13s}  {own}")
    for row, key in enumerate(("init", "final")):
        ax = axes[row][i]
        members = set(r["goals"][0]["obj_ids"]) if r.get("goals") else set()
        for k, v in r.get(key, {}).items():
            ax.plot(v[1], v[0], "o", ms=9, color="#1f6fb4" if int(k) in members else "#b5b5b5")
            ax.annotate(k, (v[1], v[0]), fontsize=7, ha="center", va="center", color="white")
        ax.set_xlim(-0.45, 0.45)
        ax.set_ylim(0.75, 0.25)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=6)
        ax.set_title(("start: " if row == 0 else "result: ") + goals, fontsize=8)
fig.suptitle("LGMCTS on generated scenes (blue: objects of the shape goal)", fontsize=10)
fig.tight_layout()
fig.savefig(os.path.join(out, "demo.png"), dpi=110)
ok = good >= int(np.ceil(0.8 * N))
print(f"[demo] {good} of {N} scenes planned and executed; figure {os.path.join(out, 'demo.png')}")
print("[demo] RESULT:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
