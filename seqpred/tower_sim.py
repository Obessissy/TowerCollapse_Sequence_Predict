"""MuJoCo 塔倒塌仿真：结构采样 + 材质 + 滚动仿真 + 标签。

对齐 V7 协议的要点：
  - 物理 0-10 s，60 Hz 采样（601 个状态）
  - 图像窗 0-6 s，12 fps（73 帧，60/12=5 帧取一帧）
  - 双分支独立观测（8 与 16 子步），两分支标签必须一致
  - 倒塌判据：某块相对初始姿态旋转 > 30°，或相对位移 > 0.5×该块最短边，且持续 >= 0.1 s

与 V7 的差异（有意为之，写进报告）：
  - 引擎换成 MuJoCo（更快，接触模型不同）
  - 增加材质（木/石/金属）、重力倍数、地面摩擦、初始扰动
"""
import math
import xml.etree.ElementTree as ET

import numpy as np


# ---------------------------------------------------------------- 材质 / 尺度
# rgb1/rgb2 是棋盘纹理的两个颜色，直接用作出图的反照率；specular/shininess/
# reflectance 让金属有高光、石头偏哑、木头偏漫反射，视觉上三种材质能区分。
MATERIALS = {
    'wood':  dict(density=600.,  friction=0.50,
                  rgb1='0.74 0.55 0.35', rgb2='0.60 0.43 0.26',
                  specular=0.10, shininess=0.20, reflectance=0.00),
    'stone': dict(density=2600., friction=0.65,
                  rgb1='0.71 0.70 0.67', rgb2='0.62 0.61 0.58',
                  specular=0.22, shininess=0.35, reflectance=0.00),
    'metal': dict(density=7800., friction=0.40,
                  rgb1='0.64 0.69 0.76', rgb2='0.54 0.59 0.66',
                  specular=0.85, shininess=0.90, reflectance=0.20),
}
TIER_LAYERS = {'simple': (3, 3), 'medium': (3, 4), 'complex': (4, 6)}

# 仿真/协议常量
PHYSICS_S = 10.0
STATE_FPS = 60
IMAGE_FPS = 12
IMAGE_WINDOW_S = 6.0
FRAMES_PER_IMAGE = STATE_FPS // IMAGE_FPS          # 5
N_STATES = int(PHYSICS_S * STATE_FPS) + 1          # 601
N_IMAGES = int(IMAGE_WINDOW_S * IMAGE_FPS) + 1      # 73

# 倒塌判据（对齐 V7 critical_v7 的 diagnostics）
COLLAPSE_ROTATION_DEG = 30.0
COLLAPSE_TRANSLATION_SCALE = 0.5    # × 该块最短边
MAJOR_MOTION_HOLD_S = 0.1


# ---------------------------------------------------------------- 结构采样
def _block_dims(rng, scale):
    """采一块砖的尺寸 (w, d, h)。

    旧版三个轴独立均匀采样，会采出 0.15×0.055×0.035 这种 4:1 的"薄木片"。
    现在先定底面，再让高度跟最短边挂钩：h ∈ [0.60, 1.00]·min(w, d)，
    d ∈ [0.78, 1.00]·w。最长边/最短边因此被限制在 2.2 以内，中位数约 1.2，
    视觉上就是正常砌块而不是切片。
    """
    w = float(rng.uniform(0.075, 0.135)) * scale
    d = w * float(rng.uniform(0.78, 1.00))
    h = min(w, d) * float(rng.uniform(0.60, 1.00))
    return w, d, h


def sample_spec(seed, u_lo=0.12, u_hi=0.85, g_lo=0.80, g_hi=1.20, layer_bonus=0,
                kick_max=0.015, scale=1.0, layers_override=None):
    """采样一座塔的初始几何与物理条件。返回纯 Python 字典，可序列化。

    堆叠方式：每层都放在下一层某个支撑块的正上方，再叠加一个随偏心度 u 增大的
    水平偏移；u 接近 1 时质心接近临界，塔就会在重力下倾覆。

    g_lo/g_hi：重力倍数（相对 9.81）。降低重力会让倒塌过程变慢，图像序列里才有
    足够长的"运动中段"可学；layer_bonus：所有档位的层数整体加高，让倒塌更彻底。
    layers_override：**直接指定层数**，绕过 tier 采样。默认 None（不生效），
    所以已有数据集仍逐位可复现；高塔实验（A）用它把层数推到 7–10。
    """
    rng = np.random.default_rng(seed)
    tier = ('simple', 'medium', 'complex')[int(rng.integers(0, 3))]
    lo, hi = TIER_LAYERS[tier]
    lo, hi = lo + layer_bonus, hi + layer_bonus
    layers = int(rng.integers(lo, hi + 1))
    if layers_override is not None:
        layers = int(layers_override)

    material = ('wood', 'stone', 'metal')[int(rng.integers(0, 3))]
    gravity = float(9.81 * rng.uniform(g_lo, g_hi))
    ground_friction = float(rng.uniform(0.35, 0.85))
    # 偏心度 u：0=正对支撑中心，1=被支撑块中心正好在支撑边缘（临界），>1 立即倾覆。
    # 逐层独立采样，使同一座塔里既有很稳的接头，也有关键接头。
    us = []

    blocks = []
    z = 0.0
    support = None                       # (x, y, w, d) 上一层被当作支撑的块
    for layer in range(layers):
        # 双块层只在下面那块够宽时才出现，否则两块都会悬空、必然瞬间倾覆
        twin = (layer > 0) and (support is not None and support[2] >= 0.105 * scale) and (rng.random() < 0.30)
        if support is None:
            bx, by, bw, bd = 0.0, 0.0, 0.08 * scale, 0.08 * scale
        else:
            bx, by, bw, bd = support

        # 双块层两块共用一个高度，否则其中一块会悬在下一层上方、t=0 就开始掉。
        # 宽度差控制在 12% 以内、高度按两块里更小的最短边算，否则"底面大 3 倍"的
        # 那一块会被拉成薄片（v3 首版就是这样漏出 0.2% 的 3:1 块）。
        if twin:
            w0, d0, _ = _block_dims(rng, scale)
            s = float(rng.uniform(0.88, 1.00))
            w1, d1 = w0 * s, d0 * s
            h0 = min(min(w0, d0), min(w1, d1)) * float(rng.uniform(0.70, 1.00))
            dims = [(w0, d0, h0), (w1, d1, h0)]
        else:
            dims = [_block_dims(rng, scale)]
        h = dims[0][2]
        if support is None:
            dx = dy = 0.0
            u_layer = 0.0
        else:
            u_layer = float(rng.uniform(u_lo, u_hi))
            reach_x = bw / 2 + dims[0][0] / 2
            reach_y = bd / 2 + dims[0][1] / 2
            dx = float(rng.uniform(-1, 1)) * u_layer * reach_x
            dy = float(rng.uniform(-1, 1)) * u_layer * reach_y * 0.7
        us.append(u_layer)

        if len(dims) == 1:
            xs = [bx + dx]
        else:
            # 双块并排：内侧几乎贴合，整对居中压在支撑块上（桥式），不额外偏心
            gap = 0.010 * scale
            xs = [bx + dx - (dims[0][0] + gap) / 2,
                  bx + dx + (dims[1][0] + gap) / 2]

        for k, (w, d, hk) in enumerate(dims):
            yaw = float(rng.uniform(-1, 1)) * (0.04 + 0.16 * u_layer)
            blocks.append(dict(id=f'b{layer:02d}_{k}', dims=[w, d, hk],
                               pos=[xs[k], by + dy, z + hk / 2], yaw=yaw,
                               layer=layer))
        last = blocks[-1]
        support = (last['pos'][0], last['pos'][1], last['dims'][0], last['dims'][1])
        z += h

    # 关键度：最“悬”的那一层的偏心度（0 稳、1 临界）
    stress = float(max(us)) if us else 0.0
    # 初始扰动：水平轻推最上层块。它是"在临界平衡附近摇一摇"的触发器，
    # 幅度大一点时，本来稳定的塔会在 0.5–3 s 后倒塌（序列里才有运动中段）。
    kick = float(rng.uniform(-1, 1)) * kick_max
    kick_y = float(rng.uniform(-1, 1)) * kick_max

    spec = dict(
        seed=int(seed), tier=tier, layers=layers, material=material,
        density=MATERIALS[material]['density'],
        friction=MATERIALS[material]['friction'],
        gravity=gravity, ground_friction=ground_friction, stress=stress,
        kick=[[kick, kick_y, 0.0, 0.0, 0.0, 0.0]],   # 施加给最后一个块（水平速度）
        blocks=blocks,
    )
    spec['valid'] = bool(validate_spec(spec))
    return spec


def _obb_overlap_2d(c1, dims1, yaw1, c2, dims2, yaw2, tol=1e-6):
    """两个（可能带 yaw 的）矩形在 xy 平面上是否重叠（分离轴定理）。"""
    axes = []
    for yaw in (yaw1, yaw2):
        ca, sa = math.cos(yaw), math.sin(yaw)
        axes.append((ca, sa))
        axes.append((-sa, ca))
    for ax in axes:
        def proj(c, dims, yaw):
            ca, sa = math.cos(yaw), math.sin(yaw)
            ex = (ca * dims[0] / 2, sa * dims[0] / 2)
            ey = (-sa * dims[1] / 2, ca * dims[1] / 2)
            r = abs(ex[0] * ax[0] + ex[1] * ax[1]) + abs(ey[0] * ax[0] + ey[1] * ax[1])
            return c[0] * ax[0] + c[1] * ax[1], r
        m1, r1 = proj(c1, dims1, yaw1)
        m2, r2 = proj(c2, dims2, yaw2)
        if abs(m1 - m2) >= r1 + r2 - tol:
            return False
    return True


def validate_spec(spec, tol=1e-6):
    """拒绝初始互相穿插的几何（MuJoCo 会在 t=0 爆开，产生假倒塌）。"""
    blocks = spec['blocks']
    for i in range(len(blocks)):
        for j in range(i + 1, len(blocks)):
            a, b = blocks[i], blocks[j]
            # 竖直方向必须真正重叠（接触面正好相切时不算）
            za1 = a['pos'][2] + a['dims'][2] / 2
            za0 = a['pos'][2] - a['dims'][2] / 2
            zb1 = b['pos'][2] + b['dims'][2] / 2
            zb0 = b['pos'][2] - b['dims'][2] / 2
            if min(za1, zb1) - max(za0, zb0) <= 1e-5:
                continue
            if _obb_overlap_2d((a['pos'][0], a['pos'][1]), a['dims'][:2], a['yaw'],
                               (b['pos'][0], b['pos'][1]), b['dims'][:2], b['yaw'], tol):
                return False
    return True


# ---------------------------------------------------------------- MJCF 构建
def _quat_from_yaw(yaw):
    return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


def build_model(spec, substeps, off=1024):
    """由 spec 构建 MuJoCo model/data。substeps: 每个 60 Hz 帧的子步数（8 或 16）。"""
    import mujoco

    dt = 1.0 / (STATE_FPS * substeps)
    mat = MATERIALS[spec['material']]
    fr = f"{spec['friction']:.4f} 0.005 0.0001"
    gfr = f"{spec['ground_friction']:.4f} 0.005 0.0001"

    root = ET.Element('mujoco', model='tower')
    ET.SubElement(root, 'compiler', angle='radian', inertiafromgeom='true')
    ET.SubElement(root, 'option', timestep=f'{dt:.12f}',
                  gravity=f"0 0 {-spec['gravity']:.6f}",
                  integrator='implicitfast', solver='Newton', iterations='100',
                  cone='pyramidal', impratio='10')
    visual = ET.SubElement(root, 'visual')
    ET.SubElement(visual, 'global', offwidth=str(off), offheight=str(off))
    ET.SubElement(visual, 'headlight', ambient='0.28 0.28 0.28', diffuse='0.62 0.62 0.62',
                  specular='0.20 0.20 0.20')
    ET.SubElement(visual, 'map', znear='0.001', zfar='50', shadowclip='5')
    ET.SubElement(visual, 'rgba', haze='0.90 0.92 0.95 1')

    default = ET.SubElement(root, 'default')
    ET.SubElement(default, 'geom', friction=fr, condim='3',
                  solref='0.004 1', solimp='0.9 0.95 0.001 0.5 2')

    asset = ET.SubElement(root, 'asset')
    # 天空盒：不给的话背景是纯黑，视觉分支会把这个假线索当特征
    ET.SubElement(asset, 'texture', name='sky', type='skybox', builtin='gradient',
                  rgb1='0.58 0.66 0.78', rgb2='0.93 0.95 0.99',
                  width='256', height='1536')
    for name, mt in MATERIALS.items():
        ET.SubElement(asset, 'texture', name=f'{name}_tex', type='2d', builtin='checker',
                      rgb1=mt['rgb1'], rgb2=mt['rgb2'], width='64', height='64')
        ET.SubElement(asset, 'material', name=name, texture=f'{name}_tex',
                      texuniform='true', texrepeat='2 2',
                      specular=f"{mt['specular']:.3f}", shininess=f"{mt['shininess']:.3f}",
                      reflectance=f"{mt['reflectance']:.3f}")

    world = ET.SubElement(root, 'worldbody')
    ET.SubElement(world, 'geom', name='ground', type='plane', size='10 10 0.1',
                  rgba='0.86 0.87 0.90 1', friction=gfr)
    ET.SubElement(world, 'light', name='key', pos='-1.0 -1.4 2.0', dir='0.5 0.7 -1',
                  directional='true', diffuse='0.7 0.7 0.7', specular='0.2 0.2 0.2',
                  castshadow='true')

    for b in spec['blocks']:
        q = _quat_from_yaw(b['yaw'])
        body = ET.SubElement(world, 'body', name=b['id'],
                             pos=' '.join(f'{v:.6f}' for v in b['pos']),
                             quat=' '.join(f'{v:.6f}' for v in q))
        ET.SubElement(body, 'freejoint')
        ET.SubElement(body, 'geom', name=b['id'] + '_g', type='box',
                      size=' '.join(f'{v / 2:.6f}' for v in b['dims']),
                      material=spec['material'], density=f"{spec['density']:.3f}")

    xml = ET.tostring(root, encoding='unicode')
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    return model, data, xml


# ---------------------------------------------------------------- 滚动仿真
def rollout(spec, substeps, record_every=1):
    """跑 PHYSICS_S 秒，返回 (qpos [T, n, 7], qvel [T, n, 6], body_mass [n])。"""
    import mujoco

    model, data, _ = build_model(spec, substeps)
    mujoco.mj_forward(model, data)

    n = len(spec['blocks'])
    steps_per_state = substeps * record_every
    qpos = np.zeros((N_STATES, n, 7))
    qvel = np.zeros((N_STATES, n, 6))

    # 初始扰动
    kick = np.zeros((6,))
    kick[0] = spec['kick'][0][0]
    data.qvel[-6:] += kick

    for t in range(N_STATES):
        if t:
            for _ in range(steps_per_state):
                mujoco.mj_step(model, data)
        qpos[t] = data.qpos.reshape(n, 7)
        qvel[t] = data.qvel.reshape(n, 6)

    mass = model.body_mass[1:].copy()   # 跳过世界 body
    return qpos, qvel, mass


# ---------------------------------------------------------------- 标签
def _quat_angle_deg(q0, qt):
    """q0, qt: [..., 4] (w,x,y,z)。返回相对旋转角（度）。"""
    w = np.abs(np.sum(q0 * qt, axis=-1))
    return np.degrees(2.0 * np.arccos(np.clip(w, -1.0, 1.0)))


def label_trajectory(qpos, spec):
    """按 V7 的运动学判据给 6 s / 10 s 标签，并返回逐块首次运动时刻。"""
    n = len(spec['blocks'])
    dims = np.array([b['dims'] for b in spec['blocks']])
    scale = COLLAPSE_TRANSLATION_SCALE * dims.min(axis=1)      # [n]
    p0 = qpos[0, :, :3]
    q0 = qpos[0, :, 3:7]

    dist = np.linalg.norm(qpos[:, :, :3] - p0[None], axis=-1)   # [T, n]
    ang = _quat_angle_deg(q0[None], qpos[:, :, 3:7])            # [T, n]
    moving = (dist > scale[None]) | (ang > COLLAPSE_ROTATION_DEG)

    hold = max(1, int(round(MAJOR_MOTION_HOLD_S * STATE_FPS)))
    first_move = np.full(n, -1, dtype=np.int32)
    for b in range(n):
        m = moving[:, b]
        if not m.any():
            continue
        # 连续 hold 帧才算“真的开始动”
        run = 0
        for t, v in enumerate(m):
            run = run + 1 if v else 0
            if run >= hold:
                first_move[b] = t - hold + 1
                break

    i6 = int(IMAGE_WINDOW_S * STATE_FPS)
    i10 = N_STATES - 1
    idx = first_move[first_move >= 0]
    t6 = int(idx.min()) if idx.size else -1
    collapse6 = int(idx.size > 0 and idx.min() <= i6)
    collapse10 = int(idx.size > 0 and idx.min() <= i10)

    # 6 s 时运动是否已停止（注意：倒塌后也可能是静止，所以这不是“稳定性”标签）
    tail = slice(max(0, i6 - STATE_FPS), i6 + 1)
    v = np.linalg.norm(qpos[tail, :, :3] - qpos[i6, :, :3][None], axis=-1).max()
    w = np.abs(qpos[tail, :, 3:7] - qpos[i6, :, 3:7][None]).max()
    stopped6 = bool(v < 0.01 and w < 0.01)

    # 质量门：飞出场地 / 穿地 的样本记为 rejected（MuJoCo 数值异常或真实爆散）
    xy = np.abs(qpos[:, :, :2]).max()
    zmin = qpos[:, :, 2].min()
    rejected = []
    if xy > 3.0:
        rejected.append('ejected_xy_gt_3m')
    if zmin < -0.05:
        rejected.append('below_ground')

    return dict(
        collapse_by_6s=collapse6, collapse_by_10s=collapse10,
        first_move_frame=first_move.tolist(),
        first_move_s=(first_move / STATE_FPS).tolist(),
        collapse_start_s=(t6 / STATE_FPS if t6 >= 0 else None),
        motion_stopped_by_6s=stopped6,
        moved_any=bool(dist.max() > 0.01),
        max_displacement_m=float(dist.max()),
        max_abs_xy_m=float(xy),
        min_z_m=float(zmin),
        rejected=rejected,
    )


# ---------------------------------------------------------------- 静止时刻
def settle_time(qpos, spec, qvel=None, speed_thr=0.15, rot_thr=0.3):
    """最后一个"明显还在动"的时刻（秒）。用来判断 6 s 窗口里有多少帧是废的。

    speed_thr：质心速度 / 该块最短边 / 秒（0.15 表示每秒移动 15% 的块最短边）；
    rot_thr：角速度 rad/s。没给 qvel 时用 60 Hz 位置差分估速度。
    """
    dims = np.array([b['dims'] for b in spec['blocks']], dtype=np.float64)
    edge = dims.min(axis=1)
    if qvel is not None:
        lin = np.linalg.norm(qvel[:, :, :3], axis=-1) / edge[None]
        rot = np.linalg.norm(qvel[:, :, 3:], axis=-1)
    else:
        dt = 1.0 / STATE_FPS
        lin = np.linalg.norm(np.diff(qpos[:, :, :3], axis=0), axis=-1) / edge[None] / dt
        rot = np.abs(np.diff(qpos[:, :, 3:7], axis=0)).max(axis=-1) / dt
        lin = np.vstack([lin, lin[-1:]])
        rot = np.vstack([rot, rot[-1:]])
    active = (lin.max(axis=1) > speed_thr) | (rot.max(axis=1) > rot_thr)
    if not active.any():
        return 0.0
    return float(active.nonzero()[0][-1] / STATE_FPS)


# ---------------------------------------------------------------- 图像帧索引
def image_frame_indices():
    """12 fps 的 73 个时刻在 60 Hz 状态序列里的下标：0, 5, 10, ..., 360。"""
    return np.arange(N_IMAGES) * FRAMES_PER_IMAGE
