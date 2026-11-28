"""perceive_solve.py —— P-0：5 视角 → 每块 (位置, 尺寸, yaw) 的几何重建。

**这一层是 oracle 检测（消融）**：每块的"哪个像素属于我"来自 MuJoCo 的分割渲染，
不是我们自己的检测器。它要回答的问题是：

    假如每一块都认得，5 视角几何重建本身还剩多少误差？

所以重建过程**只允许用 mask + 标定**，不许碰 GT 位姿。GT 只在 `--eval` 之后用来打分。

方法：单个长方体（只有绕 z 的 yaw）+ 5 个视角的轮廓 → 最小化"召回 + 精度"两项损失，
7 个参数 (cx,cy,cz,log w,log d,log h,yaw)，Nelder-Mead。
初值：mask 质心射线最小二乘三角化给中心，面积 × 像素尺度给尺寸。

用法：
    python perceive_solve.py --perc ..\\data\\perc5_v3 --data ..\\data\\v3_scale3 --samples 40 --eval
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import perc_geom as G

MIN_MASK_PX = 40          # 小于这个像素数的 mask 不参与（遮挡太狠，信息量不足）
MIN_FILL = 0.30           # mask 占其 bbox 的比例，太低说明是细条（被切掉一半）


# ------------------------------------------------------------------ 基础几何
def ray_of_pixel(u, v, rig, view):
    """像素 → 世界系射线方向（未归一化，指向远离相机）。"""
    f = G.focal(rig)
    M = rig['mat'][view]
    d_cam = np.array([(u - rig['res'] / 2.0) / f,
                      (rig['res'] / 2.0 - v) / f,
                      -1.0])
    return M @ d_cam                     # 与 project() 的约定互逆：p_cam = (p-cam) @ M


def triangulate(origins, dirs):
    """多视角视线最小二乘交点。"""
    A = np.zeros((3, 3))
    b = np.zeros(3)
    for o, d in zip(origins, dirs):
        d = d / np.linalg.norm(d)
        P = np.eye(3) - np.outer(d, d)
        A += P
        b += P @ o
    return np.linalg.solve(A, b)


def box_silhouette(pos, dims, yaw, rig, view, res):
    """长方体在某个视角下的投影轮廓。

    **凸包必须先算**：8 个角点是按 (±x, ±y, ±z) 生成的、顺序不是绕圈，
    直接丢给 fillConvexPoly 会画出"蝴蝶结"，填充面积只剩一小块
    （实测把位置误差从 0.05 抬到 0.15，是全流程最隐蔽的一个 bug）。
    """
    import cv2

    uv, _ = G.project(G.box_corners(pos, dims, yaw), rig, view)
    hull = cv2.convexHull(np.round(uv).astype(np.int32))
    m = np.zeros((res, res), np.uint8)
    cv2.fillConvexPoly(m, hull, 1)
    return m


def box_silhouette_rot(pos, dims, rv, rig, view, res):
    """带完整三维朝向的投影轮廓（P-1 升级版）。"""
    import cv2

    uv, _ = G.project(G.box_corners_rot(pos, dims, rv), rig, view)
    hull = cv2.convexHull(np.round(uv).astype(np.int32))
    m = np.zeros((res, res), np.uint8)
    cv2.fillConvexPoly(m, hull, 1)
    return m


def params_to_box(p):
    return p[:3], np.exp(p[3:6]), float(p[6])


def make_simplex(q0, steps):
    """显式给 Nelder-Mead 一个初始单纯形。

    **必须给**：不指定时 NM 对每个参数的初始步长是 `0.05*|q|`，参数接近 0 时退化成
    0.00025。我们很多量本来就贴近 0（x/y 偏心、yaw），于是优化器几乎不动——
    实测 yaw 一帧都不变（角速度恒为 0），就是这个原因。
    """
    S = np.tile(np.asarray(q0, float), (len(q0) + 1, 1))
    for i, st in enumerate(steps):
        S[i + 1, i] += st
    return S


POS_STEP = 3e-3        # 3 mm
LOG_STEP = 3e-2        # 尺寸 ~3%
YAW_STEP = 5e-2        # ~2.9°
ROT_STEP = 4e-2        # ~2.3°，三维朝向的初始步长
ROT_SMOOTH = 0.5       # 时间平滑先验强度：惩罚 |rotvec_t − rotvec_{t−1}|²
ROT_SCALE = np.radians(15.0)   # 该先验的尺度（15° 的偏离约等于 1 个单位的代价）


# ------------------------------------------------------------------ 单块拟合
def fit_block(obs, uni, rig, res, maxiter=2500, z_fixed=None):
    """obs: {view: 该块自己的 mask}，uni: {view: 该视角下所有块的并集 mask}。

    损失用**非对称**两项而不是 IoU，因为块常被上面的块挡住：
      * 召回：拟合轮廓必须盖住自己看得见的部分（|proj∩own| / |own|）；
      * 精度：拟合轮廓必须落在所有块的并集里（|proj∩union| / |proj|）。
    直接用 IoU 会把被遮挡的块缩成"可见碎片"，尺寸系统性偏小。

    `z_fixed`：给定则固定高度中心（堆叠装配用）。**这一项是必需的**：不让它固定时，
    被上层挡住的块会整块往下滑（上面那部分落在 union 里、不罚），实测 z 系统性偏
    −10.5 mm，占位置误差的一半。
    """
    from scipy.optimize import minimize

    views = sorted(obs)
    origins, dirs, areas = [], [], []
    mpp = float(1.0 / G.px_per_m(2.6, rig))
    for v in views:
        ys, xs = np.nonzero(obs[v])
        dirs.append(ray_of_pixel(xs.mean(), ys.mean(), rig, v))
        origins.append(rig['pos'][v])
        areas.append(len(xs))
    p0 = triangulate(origins, dirs) if len(views) >= 2 else np.array([0.0, 0.0, 0.3])
    s = float(np.sqrt(np.median(areas))) * mpp
    z0 = float(z_fixed) if z_fixed is not None else max(p0[2], 0.02)

    if z_fixed is None:
        x0 = np.array([p0[0], p0[1], z0, np.log(s), np.log(s), np.log(s), 0.0])

        def unpack(q):
            return q
    else:
        x0 = np.array([p0[0], p0[1], np.log(s), np.log(s), np.log(s), 0.0])

        def unpack(q):
            return np.array([q[0], q[1], z0, q[2], q[3], q[4], q[5]])

    def loss(q):
        p = unpack(q)
        pos, dims, yaw = params_to_box(p)
        if dims.min() < 1e-3 or dims.max() > 2.0 or not np.all(np.isfinite(p)):
            return 10.0
        tot = 0.0
        for v in views:
            pm = box_silhouette(pos, dims, yaw, rig, v, res).astype(bool)
            n_pm = pm.sum()
            if n_pm == 0:
                tot += 2.0
                continue
            recall = (pm & obs[v]).sum() / max(obs[v].sum(), 1)
            prec = (pm & uni[v]).sum() / n_pm
            tot += (1.0 - recall) + (1.0 - prec)
        return tot / len(views)

    r = minimize(loss, x0, method='Nelder-Mead',
                 options=dict(maxiter=maxiter, xatol=1e-3, fatol=1e-5))
    pos, dims, yaw = params_to_box(unpack(r.x))
    return pos, dims, yaw, dict(loss=float(r.fun), n_views=len(views),
                                nfev=int(r.nfev), success=bool(r.success))


# ------------------------------------------------------------------ 整样本
def collect_obs(obj, bid):
    """该块在每个视角下可用的 mask（像素太少 / 被切成细条的直接丢掉）。"""
    obs = {}
    for v in range(obj.shape[0]):
        m = obj[v] == bid
        n = int(m.sum())
        if n < MIN_MASK_PX:
            continue
        ys, xs = np.nonzero(m)
        fill = n / max((xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1), 1)
        if fill < MIN_FILL:
            continue
        obs[v] = m
    return obs


def solve_frame(obj, rig, res, stack=False):
    """obj: [V,H,W] int16 块编号。返回每个块 dict(id,pos,dims,yaw,info)。

    `stack=True` 时做**堆叠装配**：块必须一块压一块、最底下的压在地面上，
    所以 z 由"从地面往上累加高度"决定，而不是各块自由漂移。
    先自由拟合一圈拿到高度，再按底面高度分组（同一层的并排块算一组），
    逐组固定 z 重新拟合 xy/尺寸/yaw。
    """
    ids = [int(i) for i in np.unique(obj) if i > 0]
    uni = {v: (obj[v] > 0) for v in range(obj.shape[0])}
    out = []
    for bid in ids:
        obs = collect_obs(obj, bid)
        if len(obs) < 2:
            out.append(dict(id=bid, pos=np.zeros(3), dims=np.zeros(3), yaw=0.0,
                            info=dict(loss=-1.0, n_views=len(obs), nfev=0,
                                      success=False)))
            continue
        pos, dims, yaw, info = fit_block(obs, uni, rig, res)
        out.append(dict(id=bid, pos=pos, dims=dims, yaw=yaw, info=info,
                        _obs=obs))
    if not stack:
        for b in out:
            b.pop('_obs', None)
        return out

    ok = [b for b in out if b['info']['loss'] >= 0]
    if len(ok) < 2:
        for b in out:
            b.pop('_obs', None)
        return out

    # 按自由拟合的底面高度排序、并把"同一层并排"的块合成一组
    ok.sort(key=lambda b: b['pos'][2] - b['dims'][2] / 2)
    edge = float(np.median([b['dims'].min() for b in ok]))
    groups, cur = [], [ok[0]]
    for b in ok[1:]:
        prev_bot = cur[-1]['pos'][2] - cur[-1]['dims'][2] / 2
        bot = b['pos'][2] - b['dims'][2] / 2
        if abs(bot - prev_bot) <= 0.25 * edge:
            cur.append(b)
        else:
            groups.append(cur)
            cur = [b]
    groups.append(cur)

    z_bot = 0.0
    for grp in groups:
        for b in grp:
            z_fix = z_bot + b['dims'][2] / 2
            pos, dims, yaw, info = fit_block(b['_obs'], uni, rig, res, z_fixed=z_fix)
            b.update(pos=pos, dims=dims, yaw=yaw, info=info)
        z_bot += max(b['dims'][2] for b in grp)     # 这一组的顶面 = 下一组的底面

    for b in out:
        b.pop('_obs', None)
    return out


# ------------------------------------------------------------------ 联合求解
def solve_frame_joint(obj, rig, res, n_sweeps=2, maxiter=900):
    """先用单块拟合拿初值，再在**全局目标**上做坐标下降。

    全局目标 = 所有块投影的**并集**与观测并集的对称差（按视角归一化）。
    这一步是必需的：单块损失无法决定"块的下边界在哪"（下边界常常是两块之间的
    接缝，剪影里看不见），于是被挡住的块会整块往下滑；而全局目标里一旦某块滑走，
    它原本该盖住的那段并集就没人解释，损失立刻变大。
    """
    from scipy.optimize import minimize

    blocks = solve_frame(obj, rig, res)
    ok = [b for b in blocks if b['info']['loss'] >= 0]
    if len(ok) < 2:
        return blocks

    V = obj.shape[0]
    obs = {v: (obj[v] > 0) for v in range(V)}
    n_obs = {v: max(int(obs[v].sum()), 1) for v in range(V)}
    P = {b['id']: np.array([*b['pos'], *b['dims'], b['yaw']]) for b in ok}

    def sil(p, v):
        return box_silhouette(p[:3], p[3:6], p[6], rig, v, res).astype(bool)

    def uniq(params_of, v):
        m = np.zeros((res, res), bool)
        for p in params_of:
            m |= sil(p, v)
        return m

    for _ in range(n_sweeps):
        for b in ok:
            others = [P[k] for k in P if k != b['id']]
            # "其他块"的并集在该块的优化过程中是常量，**必须**提到循环外，
            # 否则每次损失评估都要重新光栅化 n-1 个块（实测慢 20 倍以上）
            other_union = {v: uniq(others, v) for v in range(V)}

            def loss(q):
                if np.exp(q[3:6]).max() > 2.0 or np.exp(q[3:6]).min() < 1e-3:
                    return 10.0
                tot = 0.0
                for v in range(V):
                    u = other_union[v] | sil(q, v)
                    tot += ((u & ~obs[v]).sum() + (obs[v] & ~u).sum()) / n_obs[v]
                return tot / V

            q0 = P[b['id']].copy()
            q0[3:6] = np.log(np.maximum(q0[3:6], 1e-3))
            r = minimize(loss, q0, method='Nelder-Mead',
                         options=dict(maxiter=maxiter, xatol=5e-4, fatol=1e-6))
            P[b['id']] = np.array([*r.x[:3], *np.exp(r.x[3:6]), r.x[6]])
            b['info']['joint_loss'] = float(r.fun)

    for b in ok:
        p = P[b['id']]
        b['pos'], b['dims'], b['yaw'] = p[:3], p[3:6], float(p[6])
    return blocks


def track_fit(obj, blocks0, rig, res, maxiter=150, res_track=None, fit_yaw=False):
    """逐帧拟合**位置 +（可选）yaw**，尺寸沿用 frame 0，初值 = 上一帧。

    为什么不能用质心三角化：块常常被上层挡住，**可见像素的质心不等于投影后的块中心**，
    被挡一侧缺失多少就偏多少。实测质心法在 frame 1..12 的中位误差是 **0.21–0.24×edge**
    （frame 0 全参数拟合是 0.12）。

    `fit_yaw=True` 时必须开：模型吃的 `obs` 里有 **角速度**（逐帧相对旋转），
    如果 yaw 冻结在 frame 0，模型看到的角速度就恒等于 0，而倒塌样本真实角速度很大。
    消融实测：只把朝向通道换回 GT，端到端代价从 +90.8% 掉到 **+58.6%**。

    `res_track`：追踪时把轮廓降采样到更低分辨率（默认 res//2），4 倍快，
    对"只求位置"足够（0.15 m/px 的量化误差远小于目标精度）。
    """
    from scipy.optimize import minimize

    r2 = int(res_track or max(res // 2, 96))
    stride = max(int(round(res / r2)), 1)
    rig2 = dict(rig)
    rig2['res'] = r2
    n = len(blocks0)
    T, V = obj.shape[0], obj.shape[1]
    npar = 4 if fit_yaw else 3
    pos = np.zeros((T, n, 3))
    yaw_t = np.zeros((T, n))
    dims = np.stack([b['dims'] for b in blocks0])
    yaw = np.array([b['yaw'] for b in blocks0])
    ids = [b['id'] for b in blocks0]
    pos[0] = np.stack([b['pos'] for b in blocks0])
    yaw_t[0] = yaw
    for t in range(1, T):
        own = {bid: [(obj[t][v] == bid)[::stride, ::stride] for v in range(V)] for bid in ids}
        uni = [((obj[t][v] > 0)[::stride, ::stride]).astype(bool) for v in range(V)]
        for k, bid in enumerate(ids):
            views = [v for v in range(V) if int(own[bid][v].sum()) >= MIN_MASK_PX // 4]
            if len(views) < 2:
                pos[t, k] = pos[t - 1, k]
                yaw_t[t, k] = yaw_t[t - 1, k]
                continue

            def loss(q, k=k, bid=bid, views=views):
                yv = q[3] if npar == 4 else yaw[k]
                tot = 0.0
                for v in views:
                    pm = box_silhouette(q[:3], dims[k], yv, rig2, v, r2).astype(bool)
                    n_pm = int(pm.sum())
                    if n_pm == 0:
                        tot += 2.0
                        continue
                    ow = own[bid][v]
                    tot += (1.0 - (pm & ow).sum() / max(ow.sum(), 1))
                    tot += (1.0 - (pm & uni[v]).sum() / n_pm)
                return tot / len(views)

            q0 = np.concatenate([pos[t - 1, k], [yaw_t[t - 1, k]]])[:npar]
            # 只用显式单纯形去**打开 yaw**：位置的量级本来就够大（NM 默认步长是
            # 0.05|q|），而 yaw 常常接近 0 → 默认步长退化成 0.00025，yaw 一帧都不动。
            steps = [max(0.05 * abs(q0[i]), 1e-3) for i in range(3)]
            if npar == 4:
                steps.append(YAW_STEP)
            r = minimize(loss, q0, method='Nelder-Mead',
                         options=dict(maxiter=maxiter, xatol=1e-3, fatol=1e-5,
                                      initial_simplex=make_simplex(q0, steps)))
            pos[t, k] = r.x[:3]
            yaw_t[t, k] = r.x[3] if npar == 4 else yaw[k]
    return pos, yaw_t


def fit_yaw_traj(obj, blocks0, pos_t, rig, res, maxiter=120, res_track=None):
    """整窗联合拟合 yaw 轨迹：`yaw(t) = yaw0 + dy + omega * t/T`。

    为什么不能逐帧独立拟合 yaw：块底面接近正方形，剪影对 yaw 是**弱可观测**的，
    逐帧独立优化会乱跑——实测真实每帧只转 **0.01°**，逐帧拟合却造出 **2.85°/帧** 的伪转动。
    改成一个"常数角速度"轨迹后，噪声被 13 帧平均掉，而真实倒塌块本来就是近似匀角速。
    """
    from scipy.optimize import minimize

    r2 = int(res_track or max(res // 2, 96))
    stride = max(int(round(res / r2)), 1)
    rig2 = dict(rig)
    rig2['res'] = r2
    T, V = obj.shape[0], obj.shape[1]
    dims = np.stack([b['dims'] for b in blocks0])
    yaw0 = np.array([b['yaw'] for b in blocks0])
    ids = [b['id'] for b in blocks0]

    own = {bid: [[(obj[t][v] == bid)[::stride, ::stride] for v in range(V)]
                 for t in range(T)] for bid in ids}
    uni = [[((obj[t][v] > 0)[::stride, ::stride]).astype(bool) for v in range(V)]
           for t in range(T)]

    yaw_t = np.repeat(yaw0[None], T, axis=0)
    for k, bid in enumerate(ids):
        def loss(q, k=k, bid=bid):
            dy, om = q
            tot, cnt = 0.0, 0
            for t in range(T):
                yv = yaw0[k] + dy + om * (t / max(T - 1, 1))
                for v in range(V):
                    ow = own[bid][t][v]
                    if int(ow.sum()) < MIN_MASK_PX // 4:
                        continue
                    pm = box_silhouette(pos_t[t, k], dims[k], yv, rig2, v, r2).astype(bool)
                    n_pm = int(pm.sum())
                    if n_pm == 0:
                        tot += 2.0
                        cnt += 1
                        continue
                    tot += (1.0 - (pm & ow).sum() / max(ow.sum(), 1))
                    tot += (1.0 - (pm & uni[t][v]).sum() / n_pm)
                    cnt += 1
            return tot / max(cnt, 1)

        q0 = np.array([0.0, 0.0])
        steps = [YAW_STEP, YAW_STEP * 4]
        r = minimize(loss, q0, method='Nelder-Mead',
                     options=dict(maxiter=maxiter, xatol=1e-3, fatol=1e-5,
                                  initial_simplex=make_simplex(q0, steps)))
        dy, om = r.x
        yaw_t[:, k] = yaw0[k] + dy + om * (np.arange(T) / max(T - 1, 1))
    return yaw_t


def track_fit_rot(obj, blocks0, rig, res, maxiter=260, res_track=None, smooth=None):
    """**P-1 升级版**：逐帧拟合位置 + 完整三维朝向（6 参数），尺寸沿用 frame 0。

    为什么必须加这两个自由度：我们的感知原来只给"绕 z 的 yaw"，而 GT 的块在倒塌初期
    是三维旋转。消融实测——把整个朝向通道换回 GT，端到端代价从 +104% 掉到 +59%，
    而这 45 个百分点**修 yaw 修不回来**（yaw 已压到 0.1–0.4°，代价纹丝不动）。
    所以缺的是 **tilt（俯仰/翻滚）**。

    返回 (pos [T,n,3], rotvec [T,n,3])。
    """
    from scipy.optimize import minimize

    smooth = ROT_SMOOTH if smooth is None else smooth
    r2 = int(res_track or max(res // 2, 96))
    stride = max(int(round(res / r2)), 1)
    rig2 = dict(rig)
    rig2['res'] = r2
    T, V = obj.shape[0], obj.shape[1]
    n = len(blocks0)
    dims = np.stack([b['dims'] for b in blocks0])
    ids = [b['id'] for b in blocks0]
    pos = np.zeros((T, n, 3))
    rv = np.zeros((T, n, 3))
    pos[0] = np.stack([b['pos'] for b in blocks0])
    rv[0] = np.stack([G.yaw_to_rotvec(b['yaw']) for b in blocks0])

    for t in range(1, T):
        own = {bid: [(obj[t][v] == bid)[::stride, ::stride] for v in range(V)] for bid in ids}
        uni = [((obj[t][v] > 0)[::stride, ::stride]).astype(bool) for v in range(V)]
        for k, bid in enumerate(ids):
            views = [v for v in range(V) if int(own[bid][v].sum()) >= MIN_MASK_PX // 4]
            if len(views) < 2:
                pos[t, k] = pos[t - 1, k]
                rv[t, k] = rv[t - 1, k]
                continue

            def loss(q, k=k, bid=bid, views=views):
                tot = 0.0
                for v in views:
                    pm = box_silhouette_rot(q[:3], dims[k], q[3:], rig2, v, r2).astype(bool)
                    n_pm = int(pm.sum())
                    if n_pm == 0:
                        tot += 2.0
                        continue
                    ow = own[bid][v]
                    tot += (1.0 - (pm & ow).sum() / max(ow.sum(), 1))
                    tot += (1.0 - (pm & uni[v]).sum() / n_pm)
                tot = tot / len(views)
                # 时间平滑先验：轮廓对 tilt 本来就很弱，不加这一项优化器会**凭空造出**
                # 3–6° 的转动（实测静止块的平均伪转动）。加了之后只有轮廓明确要求时才转。
                if smooth > 0:
                    d = (q[3:] - rv_prev) / ROT_SCALE
                    tot = tot + smooth * float(d @ d)
                return tot

            q0 = np.concatenate([pos[t - 1, k], rv[t - 1, k]])
            rv_prev = rv[t - 1, k].copy()
            steps = [max(0.05 * abs(q0[i]), 1e-3) for i in range(3)] + [ROT_STEP] * 3
            r = minimize(loss, q0, method='Nelder-Mead',
                         options=dict(maxiter=maxiter, xatol=1e-3, fatol=1e-5,
                                      initial_simplex=make_simplex(q0, steps)))
            pos[t, k] = r.x[:3]
            rv[t, k] = r.x[3:]
    return pos, rv


# ------------------------------------------------------------------ 逐帧追踪（质心法，快但偏）
def track_centroid(obj, ids, rig):
    """第 1..T-1 帧：几何固定（尺寸/yaw 沿用 frame 0），只用**掩模质心三角化**定位。

    这是"真实跟踪器"会做的事：不做逐帧全参数拟合（既慢又不稳），只用多视质心
    射线求交。少于 2 个视角看到时沿用上一帧位置。
    """
    T = obj.shape[0]
    pos = np.zeros((T, len(ids), 3))
    prev = None
    for t in range(T):
        for k, bid in enumerate(ids):
            origins, dirs = [], []
            for v in range(obj.shape[1]):
                m = obj[t][v] == bid
                if int(m.sum()) < MIN_MASK_PX:
                    continue
                ys, xs = np.nonzero(m)
                dirs.append(ray_of_pixel(xs.mean(), ys.mean(), rig, v))
                origins.append(rig['pos'][v])
            if len(origins) >= 2:
                pos[t, k] = triangulate(origins, dirs)
            elif prev is not None:
                pos[t, k] = prev[k]
            elif t == 0:
                pos[t, k] = np.array([0.0, 0.0, 0.5])
        prev = pos[t].copy()
    return pos


# ------------------------------------------------------------------ 评测
def match(pred, gt_pos, gt_dims):
    """匈牙利匹配：代价 = 中心距离 / 平均最短边 + 尺寸相对差。"""
    from scipy.optimize import linear_sum_assignment

    n, m = len(pred), len(gt_pos)
    edge = gt_dims.min(axis=1).mean()
    C = np.full((n, m), 50.0)
    for i, b in enumerate(pred):
        for j in range(m):
            if b['info']['loss'] < 0:
                C[i, j] = 50.0
                continue
            C[i, j] = (np.linalg.norm(b['pos'] - gt_pos[j]) / edge
                       + 0.5 * np.abs(np.log(np.maximum(b['dims'], 1e-6)
                                             / np.maximum(gt_dims[j], 1e-6))).mean())
    ri, ci = linear_sum_assignment(C)
    return [(int(i), int(j), float(C[i, j])) for i, j in zip(ri, ci) if C[i, j] < 10.0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--perc', required=True, help='perceive5.py 的输出目录')
    ap.add_argument('--data', default=None, help='源数据集（--eval 时需要，取 GT）')
    ap.add_argument('--samples', type=int, default=20)
    ap.add_argument('--frame', type=int, default=0)
    ap.add_argument('--eval', action='store_true')
    ap.add_argument('--stack', action='store_true', help='开启堆叠装配（z 由累加高度决定）')
    ap.add_argument('--all-frames', action='store_true',
                    help='逐帧输出：frame0 全参数联合求解 + 之后用质心三角化追踪')
    ap.add_argument('--joint', action='store_true', help='frame0 用全局联合求解（实测退化，别用）')
    ap.add_argument('--track', default='centroid', choices=('centroid', 'fit'),
                    help='frame1.. 的定位方式：centroid=质心三角化(快但偏)；fit=只拟合位置(准)')
    ap.add_argument('--no-yaw', action='store_true',
                    help='追踪时冻结 yaw（不推荐：会让模型看到角速度恒为 0）')
    ap.add_argument('--yaw-traj', action='store_true',
                    help='yaw 用整窗"常数角速度"轨迹拟合（抗弱可观测噪声）')
    ap.add_argument('--perc-name', default='perc.npz',
                    help='输出的逐帧结果文件名（不同设置互不覆盖，便于 A/B）')
    ap.add_argument('--rot3d', action='store_true',
                    help='P-1 升级版：逐帧拟合位置 + 完整三维朝向（6 参数，不再假设纯 yaw）')
    ap.add_argument('--out', default=None, help='把重建结果写 npz（给缓存用）')
    ap.add_argument('--shard', type=int, default=0, help='多进程分片：第 k 片')
    ap.add_argument('--nshard', type=int, default=1, help='多进程分片：共 n 片')
    args = ap.parse_args()

    perc = os.path.abspath(args.perc)
    rig = G.load_rig(perc)
    with open(os.path.join(perc, 'manifest.json'), encoding='utf-8') as f:
        man = json.load(f)
    sids = man['sample_ids'][:args.samples]
    if args.nshard > 1:
        sids = sids[args.shard::args.nshard]
        print(f'[perceive_solve] 分片 {args.shard}/{args.nshard}: {len(sids)} 个样本')
    t0 = time.perf_counter()

    results, rows = {}, []
    n_mismatch = 0
    for k, sid in enumerate(sids):
        obj_all = np.load(os.path.join(perc, 'samples', sid, 'seg.npz'))['obj']
        obj = obj_all[args.frame]

        if args.all_frames:
            blocks = (solve_frame_joint(obj, rig, rig['res']) if args.joint
                      else solve_frame(obj, rig, rig['res'], stack=args.stack))
            ok = [b for b in blocks if b['info']['loss'] >= 0]
            ids = [b['id'] for b in ok]
            if args.rot3d:
                pos_t, rv_t = track_fit_rot(obj_all, ok, rig, rig['res'])
                pos_t[0] = np.stack([b['pos'] for b in ok])
                rv_t[0] = np.stack([G.yaw_to_rotvec(b['yaw']) for b in ok])
                np.savez_compressed(
                    os.path.join(perc, 'samples', sid, args.perc_name),
                    pos=pos_t, rotvec=rv_t,
                    yaw=rv_t[..., 2],
                    dims=np.stack([b['dims'] for b in ok]),
                    ids=np.array(ids, np.int16),
                    loss0=np.array([b['info']['loss'] for b in ok]))
            else:
                if args.track == 'fit':
                    pos_t, yaw_t = track_fit(obj_all, ok, rig, rig['res'],
                                             fit_yaw=not args.no_yaw)
                    pos_t[0] = np.stack([b['pos'] for b in ok])
                    yaw_t[0] = np.array([b['yaw'] for b in ok])
                    if args.yaw_traj:
                        # 位置沿用逐帧拟合；yaw 换成整窗"常数角速度"轨迹（抗噪）
                        yaw_t = fit_yaw_traj(obj_all, ok, pos_t, rig, rig['res'])
                else:
                    pos_t = track_centroid(obj_all, ids, rig)
                    pos_t[0] = np.stack([b['pos'] for b in ok])
                    yaw_t = np.repeat(np.array([b['yaw'] for b in ok])[None], pos_t.shape[0], 0)
                np.savez_compressed(
                    os.path.join(perc, 'samples', sid, args.perc_name),
                    pos=pos_t,
                    yaw=yaw_t,                  # [T,n]，逐帧 yaw（之前是 [n] 广播）
                    dims=np.stack([b['dims'] for b in ok]),
                    ids=np.array(ids, np.int16),
                    loss0=np.array([b['info']['loss'] for b in ok]))
            blocks = ok
        else:
            blocks = (solve_frame_joint(obj, rig, rig['res']) if args.joint
                      else solve_frame(obj, rig, rig['res'], stack=args.stack))
        results[sid] = blocks

        if args.eval and args.data:
            gt = json.load(open(os.path.join(args.data, 'samples', sid, 'spec.json'),
                                encoding='utf-8'))
            gp = np.array([b['position_m'] for b in gt['blocks']])
            gd = np.array([b['dimensions_m'] for b in gt['blocks']])
            gy = np.array([b['yaw_rad'] for b in gt['blocks']])
            if len(blocks) != len(gp):
                n_mismatch += 1
                print(f'  [块数不一致] {sid}: GT {len(gp)} / 预测 {len(blocks)}')
            for i, j, _ in match(blocks, gp, gd):
                b = blocks[i]
                e = gd[j].min()
                rows.append(dict(sid=sid, block=j, n_views=b['info']['n_views'],
                                 nfev=b['info']['nfev'], loss=b['info']['loss'],
                                 pos_err=float(np.linalg.norm(b['pos'] - gp[j]) / e),
                                 dz=float(np.linalg.norm(b['pos'][:2] - gp[j][:2]) / e),
                                 z_err=float(b['pos'][2] - gp[j][2]),
                                 dims_abs=float(np.abs(b['dims'] / gd[j] - 1).mean()),
                                 h_rel=float(b['dims'][2] / gd[j][2] - 1),
                                 yaw_err=float(np.degrees(np.angle(
                                     np.exp(1j * (b['yaw'] - gy[j]))))),
                                 n_gt=len(gp), n_pred=len(blocks)))
        if (k + 1) % 5 == 0:
            el = time.perf_counter() - t0
            print(f'[{k + 1}/{len(sids)}] {el:.1f}s '
                  f'eta={el / (k + 1) * (len(sids) - k - 1):.0f}s', flush=True)

    print(f'[perceive_solve] {len(sids)} 样本 in {time.perf_counter() - t0:.1f}s')

    if args.out:
        payload = {sid: np.array([[*b['pos'], *b['dims'], b['yaw'], b['info']['loss']]
                                  for b in bl]) for sid, bl in results.items()}
        np.savez_compressed(args.out, **payload)

    if rows:
        def agg(key):
            a = np.array([r[key] for r in rows], dtype=float)
            return np.median(a), np.percentile(a, 90), np.mean(a)

        nv = np.array([r['n_views'] for r in rows])
        print(f'\n[P-0 重建误差] 匹配上 {len(rows)} 块次；块数不一致的样本 {n_mismatch}/{len(sids)}')
        print('  可用视角数分布: ' +
              ' '.join(f'{k}视角×{int((nv == k).sum())}' for k in sorted(set(nv.tolist()))))
        for key, name, unit in (('pos_err', '位置误差/最短边', ''),
                                ('dz', '水平误差/最短边', ''),
                                ('z_err', 'z 误差', ' m'),
                                ('dims_abs', '尺寸相对误差', ''),
                                ('h_rel', '高度相对误差', ''),
                                ('yaw_err', 'yaw 误差', ' deg'),
                                ('loss', '损失', '')):
            med, p90, avg = agg(key)
            print(f'  {name}: 中位 {med:+.4f}{unit}  p90 {p90:.4f}{unit}  均值 {avg:+.4f}')


if __name__ == '__main__':
    main()
