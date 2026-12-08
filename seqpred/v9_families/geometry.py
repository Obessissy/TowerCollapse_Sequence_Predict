"""Quaternion / box helpers and a `Builder` that places boxes in a local frame, then applies a global scale + yaw."""
import math

import numpy as np

MIN_DIM = 0.04


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]


def quat_axis_angle(axis, angle):
    ax = np.asarray(axis, dtype=np.float64)
    ax = ax / np.linalg.norm(ax)
    s = math.sin(0.5 * angle)
    return [math.cos(0.5 * angle), float(ax[0] * s), float(ax[1] * s), float(ax[2] * s)]


def quat_yaw(yaw):
    return [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]


def rot_matrix(q):
    w, x, y, z = (float(v) for v in q)
    n = math.sqrt(w * w + x * x + y * y + z * z)
    w, x, y, z = w / n, x / n, y / n, z / n
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def corners(pos, dims, q):
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=np.float64)
    return (signs * (0.5 * np.asarray(dims, dtype=np.float64))) @ rot_matrix(q).T + np.asarray(pos, dtype=np.float64)


class Builder:
    """Collect boxes in a local frame. `add` places a yaw-only box by its bottom height; `add_oriented` places an
    arbitrary-orientation box by its centre. `finish()` applies `scale` and a global yaw about the origin."""

    def __init__(self, rng, scale=1.0, yaw0=None):
        self.rng = rng
        self.scale = float(scale)
        self.yaw0 = float(rng.uniform(-math.pi, math.pi)) if yaw0 is None else float(yaw0)
        self.blocks = []

    def add(self, x, y, z_bot, dx, dy, dz, dyaw=0.0, role="body"):
        self.blocks.append(dict(c=[x, y, z_bot + 0.5 * dz], dims=[dx, dy, dz], q=quat_yaw(dyaw), role=role))
        return len(self.blocks) - 1

    def add_oriented(self, center, dims, q, role="body"):
        self.blocks.append(dict(c=list(center), dims=list(dims), q=list(q), role=role))
        return len(self.blocks) - 1

    def finish(self):
        s, cg, sg = self.scale, math.cos(self.yaw0), math.sin(self.yaw0)
        qg = quat_yaw(self.yaw0)
        out = []
        for b in self.blocks:
            x, y, z = (v * s for v in b["c"])
            q = quat_mul(qg, b["q"])
            n = math.sqrt(sum(v * v for v in q))
            out.append(dict(pos=[cg * x - sg * y, sg * x + cg * y, z], dims=[d * s for d in b["dims"]],
                            quat=[v / n for v in q], role=b["role"]))
        if any(min(b["dims"]) < MIN_DIM for b in out):
            return None
        return out


def complexity_bucket(n):
    if n <= 8:
        return "primitive_6_8"
    if n <= 24:
        return "medium_9_24"
    return "complex_25_60"


BUCKETS = ("primitive_6_8", "medium_9_24", "complex_25_60")
BUCKET_RANGE = {"primitive_6_8": (6, 8), "medium_9_24": (9, 24), "complex_25_60": (25, 60)}
