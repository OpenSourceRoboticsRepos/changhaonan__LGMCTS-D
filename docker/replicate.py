"""Headless runner around the released LGMCTS functions (replication code, not from the authors).

  replicate.py gen    OUT N [A|B] [released]   make scenes with the authors' task functions
  replicate.py elgr   DATA N mcts|gt MASK OUT.json   authors' eval_offline, one record per scene
  replicate.py repeat DATA N OUT.json          repeatability of the planner
  replicate.py struct H5DIR PATTERN OUT.json   StructFormer test scenes (Table I)
"""
import contextlib
import copy
import io
import json
import os
import pickle  # nosec B403 - only files written by this script are read
import sys
import time

import cv2
import numpy as np
import pybullet as p

import lgmcts
from lgmcts.algorithm import Region2DSamplerLGMCTS, SampleData, SamplingPlanner
from lgmcts.algorithm.mcts import MCTS
from lgmcts.components.obj_selector import ObjectSelector
from lgmcts.components.patterns import PATTERN_DICT
from lgmcts.components.prompt import PromptGenerator
from lgmcts.components.semantic_patterns import REMAPPING_PATTERN_DICT
from lgmcts.scripts.eval import eval_lgmcts

# RectanglePattern.gen_prior opens a window; there is no display here.
cv2.imshow = lambda *a, **k: None
cv2.waitKey = lambda *a, **k: -1

TASK = "struct_rearrange_0"
STEPS = {"n": 0}
_selection = MCTS.selection


def _counted_selection(self):
    STEPS["n"] += 1
    return _selection(self)


MCTS.selection = _counted_selection


def dump(obj, out):
    with open(out + ".part", "w") as f:
        json.dump(obj, f)
    os.replace(out + ".part", out)


def js(x):
    """numpy to plain types"""
    if isinstance(x, dict):
        return {str(k): js(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [js(v) for v in x]
    if isinstance(x, np.ndarray):
        return js(x.tolist())
    if isinstance(x, np.generic):
        return x.item()
    return x


def task_kwargs(name):
    kw = copy.deepcopy(lgmcts.PARTITION_TO_SPECS["train"][TASK])
    if name == "B":
        kw["pattern_types"] = ["line", "circle", "rectangle"]
        kw["stack_prob"] = 0.3
    return kw


def make_env(name="A", modalities=("rgb", "segm")):
    return lgmcts.make(task_name=TASK, task_kwargs=task_kwargs(name), modalities=list(modalities), seed=5,
                       debug=False, display_debug_window=False, hide_arm_rgb=True)


def gen(out, n, name="A", released=False):
    """Same calls as gen_lgmcts.py. released=True keeps its seeding (0-99); otherwise one new seed per scene."""
    os.makedirs(out, exist_ok=True)
    env = make_env(name)
    prompts, selector = PromptGenerator(env.rng), ObjectSelector(env.rng)
    log, seeds, i, k = [], [], 0, 0
    while i < n and k < 3 * n:
        seed = int(env.rng.integers(0, 100)) if released else 1000 + k
        k += 1
        env.set_seed(seed)
        env.reset()
        prompts.reset()
        selector.reset()
        try:
            env.task.gen_goal_config(env, prompts, selector)
            spec = env.task.gen_goal_spec(env)
            env.task.gen_start_config(env)
        except Exception as e:  # noqa: BLE001 - counted and reported
            log.append({"seed": seed, "error": repr(e)[:200]})
            if released:
                break
            continue
        env.save_checkpoint(f"{out}/checkpoint_{i:06d}.pkl")
        with open(f"{out}/goal_spec_{i:06d}.pkl", "wb") as f:
            pickle.dump(spec, f)
        goal_poses = {o["obj_id"]: o["pose"]["position"] for s in spec for o in s["rearrange"]["objects"]}
        log.append({"scene": i, "seed": seed, "prompt": env.task.prompt, "goals": js(env.task.goals),
                    "goal_poses": js(goal_poses), "start": js(env.get_obj_poses())})
        seeds.append(seed)
        i += 1
    with open(f"{out}/scenes.json", "w") as f:
        json.dump(log, f)
    env.close()
    print(f"[gen] {out}: {i} scenes, {len(log) - i} failed, {len(set(seeds))} different seeds")


def contacts(env):
    ids = env.obj_ids["rigid"]
    out = []
    for a in range(len(ids)):
        for b in range(a + 1, len(ids)):
            pts = p.getClosestPoints(ids[a], ids[b], 0.0, physicsClientId=env.client_id)
            if pts:
                out.append([ids[a], ids[b], min(q[8] for q in pts)])
    return out


def elgr(data, n, gt, mask, out):
    """Run the authors' eval_offline unchanged and record what happens inside it."""
    recs, cur, hold = [], {}, {}
    make0, plan0 = lgmcts.make, SamplingPlanner.plan

    def make1(**kw):
        env = make0(**kw)
        task = env.task
        load0, step0, check0 = env.load_checkpoint, env.step, task.check_success

        def load1(path):
            cur.clear()
            cur.update(scene=int(os.path.basename(path)[11:17]), t0=time.time(), stage="load", exec_steps=0)
            dump({"authors_result": {}, "end_error": "not finished", "scenes": recs}, out)
            recs.append(dict(cur))
            r = load0(path)
            hold["env"] = env
            recs[-1].update(goals=js(task.goals), init=js(env.get_obj_poses()), stage="mask")
            with contextlib.redirect_stdout(io.StringIO()):
                recs[-1]["init_check"] = bool(check0(obj_poses=env.get_obj_poses(), flip_xy=True).success)
            return r

        def step1(action=None):
            try:
                r = step0(action)
            except Exception as e:
                recs[-1]["error"] = "step: " + repr(e)[:200]
                raise
            recs[-1]["exec_steps"] += 1
            return r

        def check1(obj_poses=None, **kw2):
            r = check0(obj_poses=obj_poses, **kw2)
            if obj_poses is not None and recs:
                recs[-1].update(exe=bool(r.success), final=js(obj_poses), contacts=js(contacts(env)), stage="done",
                                time=time.time() - recs[-1]["t0"])
            return r

        env.load_checkpoint, env.step, task.check_success = load1, step1, check1
        return env

    def plan1(self, goals, algo, **kw):
        STEPS["n"], t = 0, time.time()
        recs[-1]["stage"] = "plan"
        try:
            ok, acts = plan0(self, goals, algo, **kw)
        except Exception as e:
            recs[-1]["error"] = "plan: " + repr(e)[:200]
            raise
        recs[-1].update(plan=bool(ok), actions=js(acts), iters=STEPS["n"], plan_time=time.time() - t, stage="exec")
        return ok, acts

    lgmcts.make, SamplingPlanner.plan = make1, plan1
    msg = ""
    try:
        eval_lgmcts.eval_offline(data, 0, n, "mcts", mask, n_epoches=n, debug=False, use_gt_pose=gt,
                                 use_llm=False, run_llm=False)
    except NameError as e:  # last lines of eval_offline use an undefined name, after the result file is written
        msg = repr(e)
    finally:
        lgmcts.make, SamplingPlanner.plan = make0, plan0
    res = {}
    name = f"{data}/mcts_{mask}_0_{n}_{gt}_result.json"
    if os.path.exists(name):
        with open(name) as f:
            res = json.load(f)
    dump({"authors_result": res, "end_error": msg, "scenes": recs}, out)
    print("[elgr]", out, res, msg)
    return recs


def elgr_goals(goals):
    """Same loop as Step 2 of eval_offline."""
    res = []
    for goal in goals:
        pat = goal["type"].split(":")[-1]
        for i, oid in enumerate(goal["obj_ids"]):
            info = goal.get("sample_info", {})
            if pat == "spatial":
                if i == 0:
                    continue
                info["spatial_label"], info["ordered"] = goal["spatial_label"], True
            res.append(SampleData(pat, oid, goal["obj_ids"], {}, info))
    return res


def repeat(data, n, out):
    env = make_env(modalities=("rgb", "segm", "depth"))
    reg = Region2DSamplerLGMCTS(0.01, 1, np.array([[-0.2, 0.2], [-0.4, 0.4], [0.0, 0.5]]))
    recs = []
    for i in range(n):
        env.reset()
        reg.reset()
        env.load_checkpoint(f"{data}/checkpoint_{i:06d}.pkl")
        try:
            reg.load_env(mask_mode="raw_mask", env=env)
        except Exception as e:  # noqa: BLE001
            recs.append({"scene": i, "error": repr(e)[:200]})
            continue
        init, tree = reg.get_object_poses(), reg.obj_support_tree
        for label, seed, reset in [("s0", 0, 0), ("s1", 1, 0), ("s2", 2, 0), ("s3", 3, 0), ("s4", 4, 0), ("s0again", 0, 0),
                                   ("s0fixA", 0, 1), ("s0fixB", 0, 1)]:
            reg.set_object_poses(init)
            reg.obj_support_tree = tree
            if reset:
                reg.rng = np.random.default_rng(0)
            STEPS["n"] = 0
            try:
                ok, acts = SamplingPlanner(reg, n_samples=5).plan(
                    elgr_goals(copy.deepcopy(env.task.goals)), algo="mcts", prior_dict=PATTERN_DICT, max_iter=10000, seed=seed)
                recs.append({"scene": i, "run": label, "plan": bool(ok), "iters": STEPS["n"], "actions": js(acts)})
            except Exception as e:  # noqa: BLE001 - kept as a record
                recs.append({"scene": i, "run": label, "error": repr(e)[:200], "iters": STEPS["n"]})
    dump(recs, out)


# ---------------------------------------------------------------- Table I
def load_h5(path):
    """Object clouds of the start scene, following StructFormer's SequenceDataset.get_raw_data."""
    import h5py
    from PIL import Image

    def png(b):
        return np.array(Image.open(io.BytesIO(b)), dtype=np.uint8)

    with h5py.File(path, "r") as h:
        spec = json.loads(h["goal_specification"][()])
        objs = sorted(k[3:] for k in h if k.startswith("id_object_"))
        n = len(spec["rearrange"]["objects"])
        info = spec["rearrange"]["objects"]
        t = n
        d = h["ee_depth"][t] / 20000.0 * (h["ee_depth_max"][t] - h["ee_depth_min"][t]) + h["ee_depth_min"][t]
        seg = png(h["ee_seg"][t])
        w, hh = int(h["cam_width"][()]), int(h["cam_height"][()])
        f = (w / 2.0) / np.tan(np.radians(h["cam_fov"][()] / 2.0)) * (hh / w)
        x, y = np.meshgrid(np.arange(w), np.arange(hh))
        xyz = np.stack([(x - w / 2.0) * d / f, (y - hh / 2.0) * d / f, d], -1)
        cam = h["ee_camera_view"][t].copy()
        cam[:3, 3] = h["ee_cam_pose"][()][:3, 3]
        xyz = xyz @ cam[:3, :3].T + cam[:3, 3]
        valid = (d > 0.1) & (d < 2.0)
        res = []
        for k, o in enumerate(objs):
            i = int(h["id_" + o][()])
            pts = xyz[(seg == i) & valid]
            res.append({"id": i, "goal": k < n, "cls": info[k]["class"] if k < n else "other", "pts": pts,
                        "now": h[o][t], "end": h[o][0]})
    targets = res[:n]
    if spec["shape"]["type"] in ("line", "circle"):
        targets = targets[::-1]
    return spec["shape"], targets, res[n:]


def struct_check(goals, poses, reg):
    """Same test as Step 4 of eval_lgmcts_struct.py."""
    ok = pat_ok = col_ok = True
    for g in goals:
        info = {"threshold": 0.05, "obj_ids": g["obj_ids"]}
        if "spatial_label" in g:
            info["spatial_label"] = g["spatial_label"]
        sub = {k: v for k, v in poses.items() if k in g["obj_ids"]}
        a = bool(PATTERN_DICT[g["type"].split(":")[-1]].check(obj_poses=sub, pattern_info=info))
        b = g["type"] == "pattern:tower" or not reg.check_collision(g["obj_ids"])
        pat_ok, col_ok, ok = pat_ok and a, col_ok and bool(b), ok and a and bool(b)
    return {"ok": bool(ok), "pattern": bool(pat_ok), "nocol": bool(col_ok)}


def struct_region(objs, res):
    """As in the authors' script; only the goal objects are given to the planner and to the collision test."""
    reg = Region2DSamplerLGMCTS(res, 1, np.array([[-1.0, 1.0], [-1.0, 1.0], [-0.5, 1.0]]))
    import open3d as o3d
    clouds = [o3d.geometry.PointCloud(o3d.utility.Vector3dVector(o)) for o in objs["pts"]]
    for c in clouds:
        c.paint_uniform_color((0.5, 0.5, 0.5))
    reg.load_from_pcds(clouds, objs["names"], mask_mode="convex_hull")
    return reg


def struct(folder, pattern, out, limit=150):
    recs = []
    rng = np.random.default_rng(1)
    names_all = sorted(f for f in os.listdir(folder) if f.endswith(".h5"))
    order = np.random.default_rng(2).permutation(len(names_all))[:limit]
    for name in [names_all[k] for k in order]:
        dump(recs, out)
        r = {"scene": name}
        recs.append(r)
        shape, tg, others = load_h5(f"{folder}/{name}")
        r.update(shape=shape["type"], n_goal=len(tg), n_other=len(others), cls=[o["cls"] for o in tg], ids=[o["id"] for o in tg])
        if any(len(o["pts"]) < 5 for o in tg):
            r["skip"] = "object without visible points"
            continue
        for o in tg:  # 1024 points per object, as in StructFormer
            o["pts"] = o["pts"][rng.choice(len(o["pts"]), 1024, replace=len(o["pts"]) < 1024)]
        r["centre_err"] = max(float(np.linalg.norm((o["pts"].mean(0) - o["now"][:3, 3])[:2])) for o in tg)
        mid = np.mean([o["pts"].mean(0) for o in tg], axis=0)
        names = [[o["cls"] + "_x", o["id"]] for o in tg]
        ids = [o["id"] for o in tg]

        def goals_for(key):
            if key in REMAPPING_PATTERN_DICT:
                return REMAPPING_PATTERN_DICT[key].parse_goal(name_ids=names)
            return [{"type": "pattern:" + pattern, "obj_ids": ids}]

        t = time.time()
        try:
            goals = goals_for("dinner_v2" if pattern == "dinner" else pattern)
            r["goals"] = js(goals)
            reg = struct_region({"pts": [o["pts"] - mid for o in tg], "names": names}, 0.01)
            init = reg.get_object_poses()
            r["init_check"] = struct_check(goals, init, reg)
            done, todo = [], []
            for g in goals:
                ordered = False
                for oid in g["obj_ids"]:
                    info = {"ordered": ordered}
                    if g["type"] == "pattern:spatial":
                        info["spatial_label"] = g["spatial_label"]
                    if oid in done:
                        ordered = True
                        continue
                    todo.append(SampleData(g["type"].split(":")[-1], oid, g["obj_ids"], {}, info))
                    done.append(oid)
            STEPS["n"] = 0
            ok, acts = SamplingPlanner(reg, n_samples=10).plan(todo, algo="mcts", prior_dict=PATTERN_DICT, debug=False,
                                                               max_iter=10000, seed=0, is_virtual=False)
            r.update(plan=bool(ok), iters=STEPS["n"], n_actions=len(acts), time=time.time() - t)
            reg.set_object_poses(init)
            poses = {}
            for a in acts:
                reg.set_object_pose(a["obj_id"], a["new_pose"])
                poses[a["obj_id"]] = a["new_pose"]
            r["final"] = js(reg.get_object_poses())
            r["check"] = struct_check(goals, poses, reg)
            cv = [cv2.convexHull((o["pts"] - (o["pts"].max(0) + o["pts"].min(0)) / 2)[:, :2].astype(np.float32))[:, 0] for o in tg]
            r["hulls"] = {str(o["id"]): js(c) for o, c in zip(tg, cv)}
        except Exception as e:  # noqa: BLE001
            r["error"] = repr(e)[:200]
        # random placement in a 0.6 m square, and the dataset's own goal arrangement, under the same test
        try:
            rnd = {i: np.r_[rng.uniform(-0.3, 0.3, 2), 0, 0, 0, 0] for i in ids}
            reg.set_object_poses(rnd)
            r["random_check"] = struct_check(goals, rnd, reg)
            end = []
            for o in tg:
                m = o["end"] @ np.linalg.inv(o["now"])
                end.append(o["pts"] @ m[:3, :3].T + m[:3, 3])
            c0 = np.mean([e.mean(0) for e in end], axis=0)
            g2 = goals_for(pattern)
            reg2 = struct_region({"pts": [e - c0 for e in end], "names": names}, 0.002)
            r["dataset_goal_check"] = struct_check(g2, reg2.get_object_poses(), reg2)
        except Exception as e:  # noqa: BLE001
            r["error2"] = repr(e)[:200]
    dump(recs, out)


if __name__ == "__main__":
    cmd, a = sys.argv[1], sys.argv[2:]
    if cmd == "gen":
        gen(a[0], int(a[1]), a[2] if len(a) > 2 else "A", len(a) > 3)
    elif cmd == "elgr":
        elgr(a[0], int(a[1]), a[2] == "gt", a[3], a[4])
    elif cmd == "repeat":
        repeat(a[0], int(a[1]), a[2])
    elif cmd == "struct":
        struct(a[0], a[1], a[2])
