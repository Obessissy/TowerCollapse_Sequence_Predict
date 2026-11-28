"""Block-Transformer 的数据管线：把数据集整理成固定形状的张量。

任务定义（12 fps 图像时钟，对齐 `tower_sim` 的常量）
-----------------------------------------------------
    观测：0.0 – 0.5 s   → K = 7 帧（下标 0..6）
    预测：0.583 – 3.0 s → H = 30 帧（下标 7..36）

为什么这么切（见 `../RESULTS_v3.md` §4）：
  * 倒塌样本的运动在 1.5 s 时已经结束 55%，3 s 时 97% —— 3 s 之外基本是废帧；
  * 观测 0.5 s 让模型能看到"已经开始动"的那几帧（倒塌起点中位 0.27 s）。

目标参数化
----------
每块、每个未来时刻预测两个量（**都相对于最后观测帧**）：

    Δp(t)  = (p(t) - p(t_K)) / e        位移，以该块最短边 e 为单位
    Δr(t)  = log(R(t_K)^T R(t))          相对旋转向量（rad）

不做绝对坐标预测：绝对坐标会逼模型去背坐标分布，而"怎么动"是平移不变的。
所有量都除以该块自己的最短边，所以整张表无量纲 —— 这是跨尺度泛化的前提，
也是能直接和 `baselines.py` 的指标对比的原因（两边同一单位）。
"""
import json
import os

import numpy as np

STATE_FPS = 60
IMAGE_FPS = 12
FRAMES_PER_IMAGE = STATE_FPS // IMAGE_FPS      # 5
N_IMAGES = 73

N_STATIC = 28      # 每块静态特征维数（16 基础 + 8 结构 + 4 "绝对尺度/支撑裕度"）

# 第 24–27 维（v2 缓存之后新增）。**必须追加在末尾**：`--static-dims 16/24` 的切前缀
# 语义因此保持不变，老缓存与老权重仍可复现。
#   24 log10(最短边/米)  —— 归一化把绝对尺度抹掉了，而"重力在该单位下=9.81g/edge"需要它
#   25 支撑裕度 margin2d  —— 本块质心压在自己主支撑上的有符号裕度（>0 在面内，带 yaw）
#   26 全塔最小裕度       —— 这座塔离"翻"还有多远（广播到每块）
#   27 是否顶层           —— 规划时新增的块永远是顶层
STATIC_V3_BASE = 24

N_STATE = 15       # 每块每帧状态特征维数
N_FOURIER = 16     # 时间编码：每频一对 sin/cos -> 32 维
N_EDGE = 6         # 块间边特征维数（GNN 用）

MATERIALS = ('wood', 'stone', 'metal')


# ------------------------------------------------------------------ 四元数工具
def quat_conj(q):
    return np.concatenate([q[..., :1], -q[..., 1:]], axis=-1)


def quat_mul(a, b):
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
    ], axis=-1)


def quat_normalize(q):
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def quat_to_rotmat(q):
    """q [...,4] (w,x,y,z) -> R [...,3,3]"""
    q = quat_normalize(q)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    ww, xx, yy, zz = w * w, x * x, y * y, z * z
    wx, wy, wz = w * x, w * y, w * z
    xy, xz, yz = x * y, x * z, y * z
    R = np.stack([
        np.stack([ww + xx - yy - zz, 2 * (xy - wz), 2 * (xz + wy)], -1),
        np.stack([2 * (xy + wz), ww - xx + yy - zz, 2 * (yz - wx)], -1),
        np.stack([2 * (xz - wy), 2 * (yz + wx), ww - xx - yy + zz], -1),
    ], -2)
    return R


def rotmat_to_6d(R):
    """旋转矩阵前两列（去掉正交约束的 6D 表示，避免四元数的双覆盖问题）。"""
    return np.concatenate([R[..., :, 0], R[..., :, 1]], axis=-1)


def rotvec_between_quat(q0, q1):
    """相对旋转 q0^-1 * q1 的旋转向量（rad）。小角和 π 附近都稳定。"""
    qr = quat_mul(quat_conj(q0), q1)
    qr = np.where(qr[..., :1] < 0, -qr, qr)        # 统一到同一半球
    v = qr[..., 1:]
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    ang = 2.0 * np.arctan2(n, np.clip(qr[..., :1], -1.0, 1.0))
    axis = v / np.maximum(n, 1e-12)
    return axis * ang


def fourier_time(t, n_freq=N_FOURIER, f_max=None):
    """t（秒，任意形状）-> [..., 2*n_freq] 的 Fourier 特征。

    频率取几何级数，f_max 取 2 Hz（12 fps 下奈奎斯特是 6 Hz，
    但运动的主要能量在 0.5–2 Hz），覆盖 0.02–2 Hz 三个数量级。
    """
    t = np.asarray(t, dtype=np.float64)
    if f_max is None:
        f_max = 2.0
    f = np.geomspace(0.02, f_max, n_freq)
    phase = 2.0 * np.pi * t[..., None] * f
    return np.concatenate([np.sin(phase), np.cos(phase)], axis=-1)


# ------------------------------------------------------------------ 单样本
def structure_features(spec):
    """由**初始几何**算支撑关系，返回 (结构特征 [n,8], 邻接 [n,n], 边特征 [n,n,N_EDGE])。

    这是原来模型缺的那块信息：每块相对支撑块的偏心量（就是"会不会滑"的直接决定因素）。

    支撑判定：i 支撑 j，要求 i 顶面接近 j 底面（间隙在 [-2%, 25%] 个块最短边内），
    且水平投影有重叠；多个候选时取重叠面积最大的。找不到支撑就视为"直接站在地上"。

    结构特征（每块 8 维）：
        Δx/e, Δy/e, Δz/e, 支撑重叠率, x 方向余量, y 方向余量, 是否落地, 支撑块宽度/e
    边特征（每对支撑关系 6 维）：
        Δx/e, Δy/e, Δz/e, 重叠率, x 余量, y 余量
    余量 = (支撑块半宽 − 水平偏心)/支撑块半宽，夹到 [-1,1]：1 表示正中心，0 表示压在边缘，
    负数表示已经悬空。**这是塔倒不倒的核心量。**

    水平重叠按轴对齐矩形算（忽略 yaw，yaw ≤ 0.2 rad，误差可接受，注释在此说明）。
    """
    blocks = spec['blocks']
    n = len(blocks)
    dims = np.array([b['dimensions_m'] for b in blocks], dtype=np.float64)
    pos = np.array([b['position_m'] for b in blocks], dtype=np.float64)
    edge = dims.min(axis=1)
    half = dims[:, :2] / 2.0
    bottom = pos[:, 2] - dims[:, 2] / 2.0
    top = pos[:, 2] + dims[:, 2] / 2.0

    static = np.zeros((n, 8), dtype=np.float32)
    adj = np.zeros((n, n), dtype=bool)
    efeat = np.zeros((n, n, N_EDGE), dtype=np.float32)

    for j in range(n):
        best, best_area = -1, 0.0
        for i in range(n):
            if i == j:
                continue
            gap = bottom[j] - top[i]
            if gap < -0.02 * edge[j] or gap > 0.25 * edge[j]:
                continue
            ox = (min(pos[i, 0] + half[i, 0], pos[j, 0] + half[j, 0])
                  - max(pos[i, 0] - half[i, 0], pos[j, 0] - half[j, 0]))
            oy = (min(pos[i, 1] + half[i, 1], pos[j, 1] + half[j, 1])
                  - max(pos[i, 1] - half[i, 1], pos[j, 1] - half[j, 1]))
            if ox <= 0 or oy <= 0:
                continue
            area = ox * oy
            if area > best_area:
                best_area, best = area, i

        if best < 0:                                   # 站在地面上
            dx = dy = 0.0
            dz = float(bottom[j])
            frac = 1.0
            mx = my = 1.0
            ground = 1.0
            sup_w = 5.0                                # 地面等效很宽
        else:
            dx = float(pos[j, 0] - pos[best, 0]) / edge[j]
            dy = float(pos[j, 1] - pos[best, 1]) / edge[j]
            dz = float(bottom[j] - top[best]) / edge[j]
            frac = float(best_area / max(dims[j, 0] * dims[j, 1], 1e-12))
            mx = float((half[best, 0] - abs(pos[j, 0] - pos[best, 0])) / max(half[best, 0], 1e-9))
            my = float((half[best, 1] - abs(pos[j, 1] - pos[best, 1])) / max(half[best, 1], 1e-9))
            mx = float(np.clip(mx, -1.0, 1.0))
            my = float(np.clip(my, -1.0, 1.0))
            ground = 0.0
            sup_w = float(dims[best].min() / edge[j])
            adj[best, j] = adj[j, best] = True
            efeat[best, j] = efeat[j, best] = [dx, dy, dz, frac, mx, my]

        static[j] = [dx, dy, dz, frac, mx, my, ground, sup_w]

    return static, adj, efeat


def support_margins(spec):
    """yaw-aware 的支撑裕度：每块"质心压在主支撑面上的有符号裕度"，以及全塔最小值。

    margin > 0：质心投影落在支撑面内（静止解存在）；< 0：已经探出支撑面外。
    与 `structure_features` 里的 mx/my 的区别：
      * 这里把上层质心**旋转到下层块的局部系**（mx/my 直接用世界坐标差，忽略 yaw）；
      * 取两轴更紧的那个轴（min），而不是分别给两个值；
      * **不裁剪**（mx/my 裁到 [-1,1]，临界附近的梯度会消失）。
    支撑关系沿用 structure_features 的判据：竖直方向紧贴、水平投影有重叠，取重叠面积最大者。

    注意 spec 的键名是**数据集里落盘的那套**（`dimensions_m` / `position_m` / `yaw_rad`），
    不是 `tower_sim.sample_spec()` 返回的内部那套（`dims` / `pos` / `yaw`）。
    """
    blocks = spec['blocks']
    n = len(blocks)
    dims = np.array([b['dimensions_m'] for b in blocks], dtype=np.float64)
    pos = np.array([b['position_m'] for b in blocks], dtype=np.float64)
    yaw = np.array([b.get('yaw_rad', 0.0) for b in blocks], dtype=np.float64)
    half = dims[:, :2] / 2.0
    bottom = pos[:, 2] - dims[:, 2] / 2.0
    top = pos[:, 2] + dims[:, 2] / 2.0
    edge = dims.min(axis=1)

    margin = np.zeros(n, dtype=np.float64)
    has_sup = np.zeros(n, dtype=bool)
    for j in range(n):
        best, best_area, best_m = -1, 0.0, 0.0
        for i in range(n):
            if i == j:
                continue
            gap = bottom[j] - top[i]
            if gap < -0.02 * edge[j] or gap > 0.25 * edge[j]:
                continue
            ox = (min(pos[i, 0] + half[i, 0], pos[j, 0] + half[j, 0])
                  - max(pos[i, 0] - half[i, 0], pos[j, 0] - half[j, 0]))
            oy = (min(pos[i, 1] + half[i, 1], pos[j, 1] + half[j, 1])
                  - max(pos[i, 1] - half[i, 1], pos[j, 1] - half[j, 1]))
            if ox <= 0 or oy <= 0:
                continue
            area = ox * oy
            if area <= best_area:
                continue
            c, s = np.cos(-yaw[i]), np.sin(-yaw[i])
            dx, dy = pos[j, 0] - pos[i, 0], pos[j, 1] - pos[i, 1]
            lx, ly = c * dx - s * dy, s * dx + c * dy
            m = min(1.0 - abs(lx) / max(half[i, 0], 1e-9),
                    1.0 - abs(ly) / max(half[i, 1], 1e-9))
            best, best_area, best_m = i, area, float(m)
        if best >= 0:
            has_sup[j] = True
            margin[j] = best_m
        else:                                  # 直接站在地面上，等效支撑很宽
            margin[j] = 1.0
    tower_min = float(margin.min()) if n else 0.0
    return margin.astype(np.float32), tower_min, has_sup


def static_features(spec):
    """每块一份的静态特征 [n, N_STATIC]。含全局量（广播到每块）。"""
    blocks = spec['blocks']
    n = len(blocks)
    dims = np.array([b['dimensions_m'] for b in blocks], dtype=np.float64)
    edge = dims.min(axis=1)
    mass = np.array(spec['block_mass_kg'], dtype=np.float64)
    prof = spec['physical_profile']
    lay_col = 10.0 ** -3
    ones = np.ones(n)

    feats = [
        dims / edge[:, None],                                  # 0-2 形状（最短边=1）
        np.log10(np.maximum(mass, 1e-9))[:, None] / 3.0,        # 3   质量
        np.full((n, 1), np.log10(prof['density_kg_m3']) / 4.0), # 4   密度
        np.full((n, 1), prof['block_friction']),                # 5   块摩擦
        np.full((n, 1), prof['ground_friction']),               # 6   地摩擦
        np.full((n, 1), spec['gravity_m_s2'] / 9.81),           # 7   重力倍数
        np.array([[b['layer']] for b in blocks]) / max(1, spec['layers']),  # 8 层号
        np.full((n, 1), spec['layers'] / 9.0),                  # 9   总层数
        np.full((n, 1), n / 9.0),                              # 10  总块数
        np.full((n, 3), [1.0 if prof['material'] == m else 0.0
                         for m in MATERIALS]),                  # 11-13 材质 one-hot
        np.full((n, 1), spec['stress_design_param']),           # 14  设计偏心度 u
        np.array([[1.0 if b['layer'] == 0 else 0.0] for b in blocks]),  # 15 是否底层
        structure_features(spec)[0],                           # 16-23 结构（支撑/偏心）
    ]
    # ---- 24-27：绝对尺度与支撑裕度（追加在末尾，保证切前缀的语义不变）
    m_self, m_tower, _ = support_margins(spec)
    top_layer = max(b['layer'] for b in blocks)
    feats += [
        np.log10(np.maximum(edge, 1e-6))[:, None],              # 24 log10(最短边/米)
        np.clip(m_self, -2.0, 2.0)[:, None],                    # 25 本块支撑裕度
        np.full((n, 1), float(np.clip(m_tower, -2.0, 2.0))),    # 26 全塔最小裕度
        np.array([[1.0 if b['layer'] == top_layer else 0.0]      # 27 是否顶层
                   for b in blocks]),
    ]
    return np.concatenate(feats, axis=1).astype(np.float32)


def observation_features(qpos12, edge):
    """每块每帧的状态特征 [K, n, N_STATE]（观察窗内）。"""
    pos = qpos12[:, :, :3]                       # [T,n,3]
    quat = qpos12[:, :, 3:7]                     # [T,n,4]
    T = pos.shape[0]
    disp = (pos - pos[0][None]) / edge[None, :, None]         # 相对 t=0 的位移
    vel = np.zeros_like(disp)
    vel[1:] = (pos[1:] - pos[:-1]) / edge[None, :, None]      # 逐帧速度（帧/帧）
    R = quat_to_rotmat(quat)                                  # [T,n,3,3]
    rot6 = rotmat_to_6d(R)                                    # [T,n,6]
    ang = np.zeros((T, pos.shape[1], 3))
    ang[1:] = rotvec_between_quat(quat[:-1], quat[1:])        # 逐帧角速度
    return np.concatenate([disp, vel, rot6, ang], axis=-1).astype(np.float32)


def future_targets(qpos12, edge, last_obs_idx, pred_idx):
    """每块每个未来时刻的 (Δp, Δr) —— 都相对于第 last_obs_idx 帧。"""
    pos = qpos12[:, :, :3]
    quat = qpos12[:, :, 3:7]
    p0 = pos[last_obs_idx]
    q0 = quat[last_obs_idx]
    dp = (pos[pred_idx] - p0[None]) / edge[None, :, None]
    dr = rotvec_between_quat(q0[None], quat[pred_idx])
    return np.concatenate([dp, dr], axis=-1).astype(np.float32)


# ------------------------------------------------------------------ 整库构建
def build_dataset(roots, manifest='index.jsonl', obs_steps=7, pred_start=7,
                  pred_end=37, n_max=None, obs_start=0):
    """读一个或多个数据集目录，返回固定形状的张量字典（见文件头）。

    roots：单个目录或目录列表（多个目录会被合并成一个库，v3 + v4 一起训就用这个）
    obs_steps：观测窗帧数（12 fps）
    obs_start：观测窗从第几帧开始。**做"信息量"实验时不要改预测参考帧**：
               例如 `obs_start=6, obs_steps=7, pred_start=13` = 只看 0.5–1.0 s，
               但参考帧仍在 1.0 s，这样"信息变多/变少"是唯一变量。
    pred_start/pred_end：预测窗的起始/结束帧下标（不含 pred_end）
    """
    if isinstance(roots, str):
        roots = [roots]
    rows = []
    seen = set()
    for root in roots:
        with open(os.path.join(root, manifest), encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if r.get('status') == 'ok' and r['sample_id'] not in seen:
                    seen.add(r['sample_id'])
                    r['_root'] = root
                    rows.append(r)
    rows.sort(key=lambda r: r['seed'])

    pred_idx = list(range(pred_start, pred_end))
    H = len(pred_idx)

    samples, statics = [], []
    if n_max is None:
        # index.jsonl 里已经有 n_blocks，直接取全库最大值（不要只看前几个样本！）
        n_max = max((int(r.get('n_blocks') or 0) for r in rows), default=9)
        n_max = max(n_max, 9)
    print(f'[seqdata] {len(rows)} 个样本，n_max={n_max}，K={obs_steps}，'
          f'H={H}（{pred_start}..{pred_end - 1} 帧 = '
          f'{pred_start / IMAGE_FPS:.2f}–{(pred_end - 1) / IMAGE_FPS:.2f} s）')

    N = len(rows)
    X_static = np.zeros((N, n_max, N_STATIC), dtype=np.float32)
    X_obs = np.zeros((N, obs_steps, n_max, N_STATE), dtype=np.float32)
    Y = np.zeros((N, H, n_max, 6), dtype=np.float32)
    X_edge = np.zeros((N, n_max, n_max, N_EDGE), dtype=np.float32)
    A = np.zeros((N, n_max, n_max), dtype=bool)
    mask = np.zeros((N, n_max), dtype=bool)
    label = np.zeros((N,), dtype=np.int64)
    sample_id = []

    for i, row in enumerate(rows):
        folder = os.path.join(row['_root'], 'samples', row['sample_id'])
        with open(os.path.join(folder, 'spec.json'), encoding='utf-8') as f:
            spec = json.load(f)
        with np.load(os.path.join(folder, 'trajectory.npz')) as z:
            qpos = z['qpos_primary'].astype(np.float64)[::FRAMES_PER_IMAGE]   # 73 帧
        n = len(spec['blocks'])
        if n > n_max:
            raise ValueError(f'{row["sample_id"]} 有 {n} 块，超过 n_max={n_max}')
        edge = np.array([min(b['dimensions_m']) for b in spec['blocks']])
        _, adj, efeat = structure_features(spec)

        X_static[i, :n] = static_features(spec)
        X_edge[i, :n, :n] = efeat
        A[i, :n, :n] = adj
        X_obs[i, :, :n] = observation_features(
            qpos[obs_start:obs_start + obs_steps], edge)
        Y[i, :, :n] = future_targets(qpos, edge, obs_start + obs_steps - 1, pred_idx)
        mask[i, :n] = True
        label[i] = int(row['collapse_by_6s'])
        sample_id.append(row['sample_id'])
        if (i + 1) % 500 == 0:
            print(f'[seqdata] {i + 1}/{N}', flush=True)

    meta = dict(obs_steps=obs_steps, obs_start=obs_start,
                pred_start=pred_start, pred_end=pred_end,
                n_max=n_max, n_static=N_STATIC, n_state=N_STATE,
                n_edge=N_EDGE, n_fourier=N_FOURIER, image_fps=IMAGE_FPS,
                manifest=manifest, static_version=3,
                n_samples=N, collapse_rate=float(label.mean()),
                obs_times=[(obs_start + k) / IMAGE_FPS for k in range(obs_steps)],
                pred_times=[k / IMAGE_FPS for k in pred_idx])
    return dict(static=X_static, obs=X_obs, y=Y, mask=mask, label=label,
                adj=A, edge_feat=X_edge,
                sample_id=np.array(sample_id), meta=meta)


def build_ar_dataset(roots, manifest='index.jsonl', obs_steps=4,
                     anchors=None, n_max=None):
    """自回归（next-step）数据：滑窗取样的"看 K 帧 → 预测下一帧"。

    和一次性出全窗的区别：
      * 每个 anchor 是一个训练样本，所以样本数 = 原样本数 × anchor 数；
      * 时间特征用**窗口相对时间**（0..K/12，下一帧 = K/12），因为窗口在滑动，
        绝对时刻在自回归里没有意义；
      * 目标就是下一帧，所以 n_future = 1。

    这样做出来的模型必须一步步滚（见 ar_rollout.py），误差会累积 —— 正是要对比的东西。
    """
    if isinstance(roots, str):
        roots = [roots]
    if anchors is None:
        anchors = list(range(12, 36, 3))          # 12,15,...,33
    rows = []
    seen = set()
    for root in roots:
        with open(os.path.join(root, manifest), encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if r.get('status') == 'ok' and r['sample_id'] not in seen:
                    seen.add(r['sample_id'])
                    r['_root'] = root
                    rows.append(r)
    rows.sort(key=lambda r: r['seed'])
    if n_max is None:
        n_max = max(max(int(r.get('n_blocks') or 0) for r in rows), 9)

    M = len(rows) * len(anchors)
    print(f'[seqdata/ar] {len(rows)} 样本 × {len(anchors)} anchor = {M} 条训练样本，'
          f'K={obs_steps}，预测 1 帧')

    X_static = np.zeros((M, n_max, N_STATIC), dtype=np.float32)
    X_obs = np.zeros((M, obs_steps, n_max, N_STATE), dtype=np.float32)
    Y = np.zeros((M, 1, n_max, 6), dtype=np.float32)
    X_edge = np.zeros((M, n_max, n_max, N_EDGE), dtype=np.float32)
    A = np.zeros((M, n_max, n_max), dtype=bool)
    mask = np.zeros((M, n_max), dtype=bool)
    label = np.zeros((M,), dtype=np.int64)
    sample_id = []
    anchor_arr = np.zeros((M,), dtype=np.int32)

    i = 0
    for row in rows:
        folder = os.path.join(row['_root'], 'samples', row['sample_id'])
        with open(os.path.join(folder, 'spec.json'), encoding='utf-8') as f:
            spec = json.load(f)
        with np.load(os.path.join(folder, 'trajectory.npz')) as z:
            qpos = z['qpos_primary'].astype(np.float64)[::FRAMES_PER_IMAGE]
        n = len(spec['blocks'])
        edge = np.array([min(b['dimensions_m']) for b in spec['blocks']])
        st = static_features(spec)
        _, adj, efeat = structure_features(spec)
        for t in anchors:
            lo = t - obs_steps + 1
            X_static[i, :n] = st
            X_obs[i, :, :n] = observation_features(qpos[lo:t + 1], edge)
            Y[i, 0, :n] = future_targets(qpos, edge, t, [t + 1])[0]
            X_edge[i, :n, :n] = efeat
            A[i, :n, :n] = adj
            mask[i, :n] = True
            label[i] = int(row['collapse_by_6s'])
            sample_id.append(row['sample_id'])
            anchor_arr[i] = t
            i += 1

    meta = dict(obs_steps=obs_steps, obs_start=0, pred_start=obs_steps,
                pred_end=obs_steps + 1, n_max=n_max, n_static=N_STATIC,
                n_state=N_STATE, n_edge=N_EDGE, n_fourier=N_FOURIER,
                image_fps=IMAGE_FPS, manifest=manifest, static_version=3,
                task='ar', anchors=list(anchors), n_samples=M,
                collapse_rate=float(label.mean()),
                obs_times=[k / IMAGE_FPS for k in range(obs_steps)],
                pred_times=[obs_steps / IMAGE_FPS])
    return dict(static=X_static, obs=X_obs, y=Y, mask=mask, label=label,
                adj=A, edge_feat=X_edge, anchor=anchor_arr,
                sample_id=np.array(sample_id), meta=meta)


def save_cache(data, path):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    payload = dict(static=data['static'], obs=data['obs'], y=data['y'],
                   mask=data['mask'], label=data['label'],
                   sample_id=data['sample_id'],
                   meta=np.array(json.dumps(data['meta'], ensure_ascii=False)))
    for extra in ('adj', 'edge_feat', 'anchor'):   # 老缓存没有这些，保持向后兼容
        if extra in data:
            payload[extra] = data[extra]
    np.savez_compressed(path, **payload)
    print(f'[seqdata] 缓存写入 {path}')


def load_cache(path):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z['meta']))
        out = dict(static=z['static'], obs=z['obs'], y=z['y'], mask=z['mask'],
                   label=z['label'], sample_id=z['sample_id'], meta=meta)
        for extra in ('adj', 'edge_feat'):
            if extra in z:
                out[extra] = z[extra]
        return out


# ------------------------------------------------------------------ 切分
def make_splits(label, frac=(0.8, 0.1, 0.1), seed=0):
    """按标签分层切 train/val/test，返回下标数组（保证阳性率一致）。"""
    rng = np.random.default_rng(seed)
    idx = np.arange(len(label))
    train, val, test = [], [], []
    for cls in np.unique(label):
        pool = idx[label == cls]
        rng.shuffle(pool)
        n = len(pool)
        n_tr, n_va = int(round(n * frac[0])), int(round(n * frac[1]))
        train.append(pool[:n_tr])
        val.append(pool[n_tr:n_tr + n_va])
        test.append(pool[n_tr + n_va:])
    out = {k: np.sort(np.concatenate(v)) for k, v in
           (('train', train), ('val', val), ('test', test))}
    return out


if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True, nargs='+',
                    help='数据集目录，可给多个（合并成一个库）')
    ap.add_argument('--out', required=True, help='缓存 npz 路径')
    ap.add_argument('--obs-steps', type=int, default=7)
    ap.add_argument('--obs-start', type=int, default=0,
                    help='观测窗起始帧（默认 0；做信息量实验时用它把窗口往前收）')
    ap.add_argument('--pred-start', type=int, default=7)
    ap.add_argument('--pred-end', type=int, default=37)
    ap.add_argument('--task', default='oneshot', choices=('oneshot', 'ar'),
                    help='oneshot=一次出全窗；ar=滑窗 next-step（自回归用）')
    args = ap.parse_args()
    if args.task == 'ar':
        d = build_ar_dataset(args.data, obs_steps=args.obs_steps)
    else:
        d = build_dataset(args.data, obs_steps=args.obs_steps,
                          obs_start=args.obs_start,
                          pred_start=args.pred_start, pred_end=args.pred_end)
    save_cache(d, args.out)
    print(json.dumps({k: (list(v.shape) if hasattr(v, 'shape') else v)
                      for k, v in d.items() if k not in ('meta', 'sample_id')},
                     ensure_ascii=False))
    print('meta:', json.dumps(d['meta'], ensure_ascii=False)[:400])
