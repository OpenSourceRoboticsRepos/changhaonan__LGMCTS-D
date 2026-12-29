"""Own success test, independent of the authors' PATTERN_DICT checks (replication code)."""
import numpy as np
from scipy.optimize import least_squares

TOL = 0.03  # m, three cells of the planner's 1 cm grid


def line_err(q):
    q = q - q.mean(0)
    return float(np.abs(q @ np.linalg.svd(q)[2][1]).max())


def circle_fit(q):
    a = np.c_[2 * q, np.ones(len(q))]
    c = np.linalg.lstsq(a, (q ** 2).sum(1), rcond=None)[0]
    r0 = np.sqrt(max(c[2] + c[0] ** 2 + c[1] ** 2, 1e-9))
    s = least_squares(lambda v: np.hypot(q[:, 0] - v[0], q[:, 1] - v[1]) - v[2], [c[0], c[1], r0])
    return float(np.abs(s.fun).max()), float(abs(s.x[2]))


def pattern_ok(goal, poses, flip_xy=True, tol=TOL, rmax=0.5):
    kind = goal["type"].split(":")[-1]
    q = np.array([poses[str(i)][:2] for i in goal["obj_ids"]], float)
    if kind == "line":
        return len(q) < 3 or line_err(q) <= tol
    if kind == "circle":
        if len(q) < 3:
            return True
        err, rad = circle_fit(q)
        return err <= tol and rad <= rmax  # a much larger radius is a line
    if kind == "rectangle":
        if len(q) != 4:
            return False
        c = q - q.mean(0)
        c = c[np.argsort(np.arctan2(c[:, 1], c[:, 0]))]
        return bool(np.linalg.norm(c[0] + c[2] - c[1] - c[3]) / 4 <= tol
                    and abs(np.linalg.norm(c[0] - c[2]) - np.linalg.norm(c[1] - c[3])) / 2 <= tol)
    if kind == "tower":
        return bool(np.linalg.norm(q - q[0], axis=1).max() <= 0.05)
    if kind == "spatial":
        d = q[1] - q[0]
        lr, fb = (d[1], d[0]) if flip_xy else (d[0], d[1])
        lab = goal["spatial_label"]
        return bool(not (lab[0] and lr >= 0) and not (lab[1] and lr <= 0) and not (lab[2] and fb <= 0) and not (lab[3] and fb >= 0))
    return True


def all_ok(goals, poses, flip_xy=True, rmax=0.5):
    return all(pattern_ok(g, poses, flip_xy, rmax=rmax) for g in goals)
