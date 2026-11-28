"""perc_geom.py —— 5 视角感知的几何工具（投影约定只在这里写一次）。

`cam_xmat` 的约定是踩过坑才定下来的，别再自己推一遍：
    M = data.cam_xmat[cid].reshape(3, 3) 的**列**是相机的 x / y / z 轴（世界系），
    所以世界点 p 的相机坐标是  p_cam = (p - cam_pos) @ M ，相机看向 -z。
    像素：u = f * x / (-z) + W/2 ；v = H/2 - f * y / (-z)（**v 要翻**，MuJoCo 图像 y 朝下）。
    f = 0.5 * H / tan(fovy/2)，fovy 是纵向。

验证方式（`_tmp_calib` 那套已跑通）：用 GT 每块的 8 个角点做凸包投影，与背景差分
得到的 mask 求 IoU，5 个视角平均 0.88–0.94（凸包比真实轮廓大，>1 是不可能的，
0.85 以上就说明标定和投影完全对上了）。
"""
import json
import os

import numpy as np


def load_rig(out_dir):
    """读 perceive5.py 写下的机位（`rig.npz` + `manifest.json`）。"""
    z = np.load(os.path.join(out_dir, 'rig.npz'), allow_pickle=False)
    with open(os.path.join(out_dir, 'manifest.json'), encoding='utf-8') as f:
        man = json.load(f)
    return dict(name=[str(s) for s in z['name']], pos=z['pos'], mat=z['mat'],
                fovy=z['fovy'], res=man['res'], views=man['views'])


def focal(rig):
    return 0.5 * rig['res'] / np.tan(np.radians(rig['fovy'][0] / 2.0))


def project(pts, rig, v):
    """世界点 [K,3] → 像素 [K,2]（u, v）+ 深度 [K]。"""
    M, cam = rig['mat'][v], rig['pos'][v]
    f = focal(rig)
    pc = (np.asarray(pts, float) - cam) @ M
    z = -pc[:, 2]
    uv = np.stack([f * pc[:, 0] / z + rig['res'] / 2.0,
                   rig['res'] / 2.0 - f * pc[:, 1] / z], -1)
    return uv, z


def px_per_m(depth, rig):
    """该深度处 1 米是多少像素（反过来 1 px = 多少米，用于误差预算）。"""
    return focal(rig) / np.asarray(depth, float)


def box_corners(pos, dims, yaw):
    """轴对齐长方体 + 绕 z 的 yaw → [8,3] 角点。"""
    pos = np.asarray(pos, float)
    dims = np.asarray(dims, float)
    c, s = np.cos(yaw), np.sin(yaw)
    ex = np.array([c, s, 0.0]) * dims[0] / 2
    ey = np.array([-s, c, 0.0]) * dims[1] / 2
    ez = np.array([0.0, 0.0, 1.0]) * dims[2] / 2
    return np.array([pos + sx * ex + sy * ey + sz * ez
                     for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])


def rotvec_to_mat(rv):
    """旋转向量 [3] → 3×3 旋转矩阵（Rodrigues）。"""
    rv = np.asarray(rv, float)
    ang = float(np.linalg.norm(rv))
    if ang < 1e-12:
        return np.eye(3)
    k = rv / ang
    K = np.array([[0.0, -k[2], k[1]],
                  [k[2], 0.0, -k[0]],
                  [-k[1], k[0], 0.0]])
    return np.eye(3) + np.sin(ang) * K + (1.0 - np.cos(ang)) * (K @ K)


def mat_to_rotvec(R):
    """3×3 旋转矩阵 → 旋转向量 [3]。"""
    R = np.asarray(R, float)
    c = float(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))
    ang = float(np.arccos(c))
    if ang < 1e-9:
        return np.zeros(3)
    if abs(np.pi - ang) < 1e-6:                     # 接近 180°，用对角元取轴
        A = (R + np.eye(3)) / 2.0
        axis = np.sqrt(np.clip(np.diag(A), 0.0, None))
        i = int(np.argmax(axis))
        if axis[i] > 1e-9:
            axis = A[:, i] / axis[i]
        axis = axis / max(np.linalg.norm(axis), 1e-12)
        return axis * ang
    axis = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return axis / (2.0 * np.sin(ang)) * ang


def yaw_to_rotvec(yaw):
    return np.array([0.0, 0.0, float(yaw)])


def rotvec_to_quat(rv):
    """旋转向量 [...,3] → 四元数 [...,4]（批量、向量化）。"""
    rv = np.asarray(rv, float)
    ang = np.linalg.norm(rv, axis=-1, keepdims=True)
    small = ang < 1e-9
    half = ang / 2.0
    s = np.where(small, np.full_like(ang, 0.5), np.sin(half) / np.clip(ang, 1e-12, None))
    q = np.concatenate([np.cos(half), rv * s], axis=-1)
    return q / np.clip(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12, None)


def quat_to_mat(q):
    """四元数 (w,x,y,z) → 3×3 旋转矩阵。支持批量（[...,4] → [...,3,3]）。"""
    q = np.asarray(q, float)
    q = q / np.clip(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12, None)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    return np.stack([
        np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], -1),
        np.stack([2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)], -1),
        np.stack([2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def mat_to_quat(R):
    """3×3 旋转矩阵 → 四元数 (w,x,y,z)，与 seqdata 的约定一致。"""
    m = np.asarray(R, float)
    tr = m[0, 0] + m[1, 1] + m[2, 2]
    if tr > 0:
        s = np.sqrt(tr + 1.0) * 2
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z])
    return q / max(np.linalg.norm(q), 1e-12)


def box_corners_rot(pos, dims, rotvec):
    """带完整三维朝向的长方体角点 [8,3]（**P-1 升级版**用：能表示俯仰/翻滚）。"""
    pos = np.asarray(pos, float)
    dims = np.asarray(dims, float)
    R = rotvec_to_mat(rotvec)
    h = dims / 2.0
    local = np.array([[sx * h[0], sy * h[1], sz * h[2]]
                      for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    return pos + local @ R.T


def seg_mask(img, bg, thr=14):
    """背景差分分割。img [..., H, W, 3] uint8，bg [H, W, 3] uint8 → bool mask。"""
    d = np.abs(np.asarray(img, np.int16) - np.asarray(bg, np.int16)).sum(axis=-1)
    return d > thr


def mask_iou(pm, mm):
    pm, mm = np.asarray(pm, bool), np.asarray(mm, bool)
    return float((pm & mm).sum() / max((pm | mm).sum(), 1))


def hull_mask(uv, res):
    """凸包填成 mask（用来快速比对投影与真实轮廓）。"""
    import cv2

    pm = np.zeros((res, res), np.uint8)
    cv2.fillPoly(pm, [cv2.convexHull(np.asarray(uv, np.float32)).astype(np.int32)], 1)
    return pm.astype(bool)
