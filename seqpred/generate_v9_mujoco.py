"""复用组长 v9 的 13 个塔家族几何生成器，在本地 MuJoCo 中批量生成跨家族测试集。

说明：
- 不修改任何现有 seqpred/*.py，产物目录结构与 spec.json / trajectory.npz / index.jsonl
  完全兼容 seqdata.py（可直接用 seqdata.py 构建 k13_h24 或 k73 缓存）。
- 支持完整 3D 四元数（wxyz），因此可以正确仿真 v9 中带倾斜初始姿态的 leaning_planks。
- 物理参数对齐 v9 主配置（静止释放 kick=0、density=600、friction=0.6、gravity=9.81、6.0 s），
  求解器沿用本项目 MuJoCo 协议（implicitfast / Newton / 100 iters / 8 substeps @ 60 Hz）。

用法：
    python generate_v9_mujoco.py --out ../data/v9_mj_test --target-each 10 --workers 12
"""
import argparse
import json
import math
import os
import sys
import time
import xml.etree.ElementTree as ET
from multiprocessing import Pool

import numpy as np

# 引入本项目常量与 v9 13 家族几何生成器（纯 numpy，不依赖 pybullet）
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
try:
    from v9_families.families import NO_LEAN, SEEN, UNSEEN, sample_tower
    from v9_families.geometry import BUCKETS, corners
except ImportError:
    V9_CODE = os.path.abspath(
        os.path.join(HERE, '..', '..', 'work_related', 'v9-bullet-tower-collapse', 'code')
    )
    sys.path.insert(0, V9_CODE)
    from task2_v8.bullet_datagen.families import NO_LEAN, SEEN, UNSEEN, sample_tower
    from task2_v8.bullet_datagen.geometry import BUCKETS, corners
from tower_sim import (
    COLLAPSE_ROTATION_DEG,
    COLLAPSE_TRANSLATION_SCALE,
    FRAMES_PER_IMAGE,
    IMAGE_FPS,
    MAJOR_MOTION_HOLD_S,
    MATERIALS,
    STATE_FPS,
    _quat_angle_deg,
)

# v9 剔除了 settled_pile（需要 pybullet 掉落且 0 倒塌），其余 13 族全为纯 numpy
ACTIVE_SEEN = tuple(f for f in SEEN if f != 'settled_pile')
ACTIVE_UNSEEN = tuple(UNSEEN)
ACTIVE_FAMILIES = ACTIVE_SEEN + ACTIVE_UNSEEN

SIM_SECONDS = 6.0
N_STATES_6S = int(round(SIM_SECONDS * STATE_FPS)) + 1     # 361 (0..6 s @ 60 Hz -> 73 frames @ 12 Hz)
PEN_TOL = 0.0015          # t=0 最大允许穿插深度 (m)
CONTACT_TOL = 0.002       # t=0 判定接触的距离阈值 (m)


def _dump_json(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def _yaw_from_quat(q):
    """wxyz -> yaw (rad)，用于写进 spec.json 给 support_margins 兼容。"""
    w, x, y, z = q
    return float(math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))


def _assign_layers(blocks, tol=0.025):
    """按每块底面最低 z 聚类成整数层号 0..L-1，兼容 seqdata.py 的层特征。"""
    z_bots = []
    for b in blocks:
        cs = corners(b['pos'], b['dims'], b['quat'])
        z_bots.append(float(cs[:, 2].min()))
    order = np.argsort(z_bots)
    layers = [0] * len(blocks)
    cur_layer = 0
    ref_z = z_bots[order[0]] if len(order) else 0.0
    for idx in order:
        if z_bots[idx] - ref_z > tol:
            cur_layer += 1
            ref_z = z_bots[idx]
        layers[idx] = cur_layer
    return layers, cur_layer + 1


def build_mjcf(blocks, substeps=8, density=600.0, friction=0.60, ground_friction=0.60,
               gravity=9.81, material='wood', geom_margin=0.0, off=1024):
    """构建支持任意 3D 四元数（wxyz）的 MuJoCo 模型。"""
    import mujoco

    dt = 1.0 / (STATE_FPS * substeps)
    fr = f'{friction:.4f} 0.005 0.0001'
    gfr = f'{ground_friction:.4f} 0.005 0.0001'

    root = ET.Element('mujoco', model='v9_tower')
    ET.SubElement(root, 'compiler', angle='radian', inertiafromgeom='true')
    ET.SubElement(
        root, 'option', timestep=f'{dt:.12f}',
        gravity=f'0 0 {-gravity:.6f}',
        integrator='implicitfast', solver='Newton', iterations='100',
        cone='pyramidal', impratio='10',
    )
    visual = ET.SubElement(root, 'visual')
    ET.SubElement(visual, 'global', offwidth=str(off), offheight=str(off))
    ET.SubElement(visual, 'headlight', ambient='0.28 0.28 0.28',
                  diffuse='0.62 0.62 0.62', specular='0.20 0.20 0.20')
    ET.SubElement(visual, 'map', znear='0.001', zfar='80', shadowclip='10')
    ET.SubElement(visual, 'rgba', haze='0.90 0.92 0.95 1')

    default = ET.SubElement(root, 'default')
    geom_attrs = dict(
        friction=fr, condim='3',
        solref='0.004 1', solimp='0.9 0.95 0.001 0.5 2',
    )
    if geom_margin > 0.0:
        geom_attrs['margin'] = f'{geom_margin:.6f}'
    ET.SubElement(default, 'geom', **geom_attrs)

    asset = ET.SubElement(root, 'asset')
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
    ET.SubElement(world, 'geom', name='ground', type='plane', size='40 40 0.1',
                  rgba='0.86 0.87 0.90 1', friction=gfr)
    ET.SubElement(world, 'light', name='key', pos='-2.0 -2.8 4.0', dir='0.5 0.7 -1',
                  directional='true', diffuse='0.7 0.7 0.7', specular='0.2 0.2 0.2',
                  castshadow='true')

    for i, b in enumerate(blocks):
        bid = f'b{i:02d}'
        q = b['quat']
        body = ET.SubElement(
            world, 'body', name=bid,
            pos=' '.join(f'{v:.6f}' for v in b['pos']),
            quat=' '.join(f'{v:.6f}' for v in q),
        )
        ET.SubElement(body, 'freejoint')
        ET.SubElement(
            body, 'geom', name=bid + '_g', type='box',
            size=' '.join(f'{v / 2.0:.6f}' for v in b['dims']),
            material=material, density=f'{density:.3f}',
        )

    xml = ET.tostring(root, encoding='unicode')
    model = mujoco.MjModel.from_xml_string(xml)
    data = mujoco.MjData(model)
    return model, data


def check_initial_geometry_mujoco(blocks, pen_tol=PEN_TOL, contact_tol=CONTACT_TOL):
    """用 MuJoCo 在 t=0 做精确 3D 几何合法性检查（穿插 + 地面连通性）。"""
    import mujoco

    n = len(blocks)
    # 开启略大于 contact_tol 的 margin，确保相距 <= contact_tol 的接触对都会出现在 data.contact
    model, data = build_mjcf(blocks, substeps=8, geom_margin=contact_tol + 0.001)
    mujoco.mj_forward(model, data)

    grounded = [False] * n
    adj = [set() for _ in range(n)]
    min_dist = math.inf

    for k in range(data.ncon):
        c = data.contact[k]
        d = float(c.dist)
        g1, g2 = int(c.geom1), int(c.geom2)
        b1, b2 = int(model.geom_bodyid[g1]) - 1, int(model.geom_bodyid[g2]) - 1
        if d < min_dist:
            min_dist = d
        if d <= contact_tol:
            if b1 < 0 and b2 >= 0:
                grounded[b2] = True
            elif b2 < 0 and b1 >= 0:
                grounded[b1] = True
            elif b1 >= 0 and b2 >= 0 and b1 != b2:
                adj[b1].add(b2)
                adj[b2].add(b1)

    if min_dist < -pen_tol:
        return False, f'interpenetration_{min_dist:.4f}'
    if not any(grounded):
        return False, 'nothing_grounded'

    seen = set()
    stack = [i for i, g in enumerate(grounded) if g]
    while stack:
        u = stack.pop()
        if u not in seen:
            seen.add(u)
            stack.extend(adj[u] - seen)
    if len(seen) != n:
        return False, f'unsupported_{n - len(seen)}'
    return True, ''


def rollout_6s(blocks, substeps=8, density=600.0, friction=0.60, ground_friction=0.60,
               gravity=9.81, material='wood', early_stop=True):
    """在 MuJoCo 中静止释放仿真 6.0 s（60 Hz，361 帧）。"""
    import mujoco

    model, data = build_mjcf(
        blocks, substeps=substeps, density=density, friction=friction,
        ground_friction=ground_friction, gravity=gravity, material=material,
    )
    mujoco.mj_forward(model, data)

    n = len(blocks)
    qpos = np.zeros((N_STATES_6S, n, 7), dtype=np.float64)
    qvel = np.zeros((N_STATES_6S, n, 6), dtype=np.float64)
    qpos[0] = data.qpos.reshape(n, 7)
    qvel[0] = data.qvel.reshape(n, 6)

    quiet = 0
    quiet_need = int(round(1.0 * STATE_FPS))
    for t in range(1, N_STATES_6S):
        for _ in range(substeps):
            mujoco.mj_step(model, data)
        qpos[t] = data.qpos.reshape(n, 7)
        qvel[t] = data.qvel.reshape(n, 6)
        if early_stop:
            vmax = float(np.linalg.norm(qvel[t, :, :3], axis=-1).max())
            wmax = float(np.linalg.norm(qvel[t, :, 3:], axis=-1).max())
            quiet = quiet + 1 if (vmax < 0.005 and wmax < 0.05) else 0
            if quiet >= quiet_need:
                qpos[t + 1:] = qpos[t]
                qvel[t + 1:] = 0.0
                break

    mass = model.body_mass[1:].copy()
    return qpos, qvel, mass


def label_6s(qpos, blocks, mass):
    """同时计算本项目标准 6s 标签 + v9 风格整体倒塌比例信息。"""
    n = len(blocks)
    dims = np.array([b['dims'] for b in blocks], dtype=np.float64)
    edge = dims.min(axis=1)
    scale = COLLAPSE_TRANSLATION_SCALE * edge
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
        run = 0
        for t, v in enumerate(m):
            run = run + 1 if v else 0
            if run >= hold:
                first_move[b] = t - hold + 1
                break

    idx = first_move[first_move >= 0]
    t_first = int(idx.min()) if idx.size else -1
    collapse6 = int(idx.size > 0)

    # 质量受影响比例（用于对比 v9 的“整体倒塌”与“局部倒塌”）
    end_affected = (dist[-1] > scale) | (ang[-1] > COLLAPSE_ROTATION_DEG)
    mass_affected_frac = float(mass[end_affected].sum() / max(mass.sum(), 1e-9))

    # 质量门：按塔高缩放防误杀高塔正常倒塌，同时过滤数值爆炸/穿地
    tower_h = max(float((p0[:, 2] + dims[:, 2] / 2.0).max()), 0.5)
    xy_limit = max(6.0, 3.0 * tower_h)
    xy = float(np.abs(qpos[:, :, :2]).max())
    zmin = float(qpos[:, :, 2].min())
    rejected = []
    if not np.isfinite(qpos).all():
        rejected.append('non_finite')
    if xy > xy_limit:
        rejected.append(f'ejected_xy_gt_{xy_limit:.1f}m')
    if zmin < -0.10:
        rejected.append('fell_through_ground')

    return dict(
        collapse_by_6s=collapse6,
        collapse_by_10s=collapse6,
        collapse_start_s=(None if t_first < 0 else round(t_first / STATE_FPS, 4)),
        first_move_s=[(-1.0 if v < 0 else round(int(v) / STATE_FPS, 4)) for v in first_move],
        max_displacement_m=float(dist.max()),
        max_disp_edges=float((dist / edge[None]).max()),
        max_rot_deg=float(ang.max()),
        mass_affected_frac=round(mass_affected_frac, 4),
        tower_height_m=round(tower_h, 4),
        rejected=rejected,
    )


def generate_cell(args_tuple):
    """为一个 (family, bucket) 格子自适应采样并仿真，尽量收集均衡的稳/倒样本。"""
    (cell_idx, family, bucket, target_each, max_attempts, seed_base,
     out_root, substeps, density, friction, ground_friction, gravity, material) = args_tuple

    rng = np.random.default_rng(seed_base + cell_idx * 10007)
    # 10 个风险区间自适应采样（复刻 v9 思路）
    n_bins = 10
    bin_stats = np.ones((n_bins, 2), dtype=np.float64)   # Laplace 平滑 [stable, collapse]

    collected = {0: 0, 1: 0}
    rows = []
    stats = dict(family=family, bucket=bucket, attempts=0,
                 gen_fail=0, geom_fail=0, phys_fail=0, ok_stable=0, ok_collapse=0)
    t_cell = time.perf_counter()

    while (collected[0] < target_each or collected[1] < target_each) and stats['attempts'] < max_attempts:
        stats['attempts'] += 1
        # 选择当前稀缺的标签对应的风险区间（前几次先探测低/高风险端，避免大塔白费尝试）
        need0 = max(0, target_each - collected[0])
        need1 = max(0, target_each - collected[1])
        want = 1 if (need1 > need0 or (need1 == need0 and rng.random() < 0.5)) else 0

        if stats['attempts'] == 1:
            b_idx = 0
        elif stats['attempts'] == 2:
            b_idx = n_bins - 2
        elif want == 0 and collected[0] == 0 and stats['attempts'] <= 6:
            b_idx = 0
        elif want == 1 and collected[1] == 0 and stats['attempts'] <= 6:
            b_idx = n_bins - 1
        elif rng.random() < 0.20:
            b_idx = int(rng.integers(0, n_bins))
        else:
            probs = bin_stats[:, want] / bin_stats.sum(axis=1)
            probs = probs / probs.sum()
            b_idx = int(rng.choice(n_bins, p=probs))

        u = float((b_idx + rng.random()) / n_bins)
        lean = max(0.0, (u - 0.3) / 0.7) * 1.6 if family not in NO_LEAN else 0.0

        blocks, n_blocks, meta = sample_tower(rng, family, bucket, u, lean=lean, max_tries=25)
        if blocks is None:
            stats['gen_fail'] += 1
            continue

        ok_geom, reason = check_initial_geometry_mujoco(blocks)
        if not ok_geom:
            stats['geom_fail'] += 1
            continue

        t0 = time.perf_counter()
        qpos, qvel, mass = rollout_6s(
            blocks, substeps=substeps, density=density, friction=friction,
            ground_friction=ground_friction, gravity=gravity, material=material,
        )
        lab = label_6s(qpos, blocks, mass)
        wall = time.perf_counter() - t0

        if lab['rejected']:
            stats['phys_fail'] += 1
            continue

        y = int(lab['collapse_by_6s'])
        bin_stats[b_idx, y] += 1.0

        if collected[y] >= target_each:
            continue

        collected[y] += 1
        if y == 0:
            stats['ok_stable'] += 1
        else:
            stats['ok_collapse'] += 1

        sample_seed = seed_base + cell_idx * 100000 + stats['attempts']
        sid = f'v9mj_{family}_{bucket[:4]}_{sample_seed:07d}'
        folder = os.path.join(out_root, 'samples', sid)
        os.makedirs(folder, exist_ok=True)

        layers, n_layers = _assign_layers(blocks)
        initial_gt = dict(
            schema_version='towercollapse-v9mj-1',
            sample_id=sid,
            family=family,
            bucket=bucket,
            v9_split=('seen' if family in ACTIVE_SEEN else 'unseen'),
            risk_u=meta['risk'],
            lean_ratio=meta['lean_ratio'],
            lean_gamma=meta['lean_gamma'],
            blocks=[dict(
                id=f'b{i:02d}',
                layer=int(layers[i]),
                role=b.get('role', 'body'),
                dimensions_m=[float(v) for v in b['dims']],
                position_m=[float(v) for v in b['pos']],
                yaw_rad=_yaw_from_quat(b['quat']),
                quat_wxyz=[float(v) for v in b['quat']],
            ) for i, b in enumerate(blocks)],
            physical_profile=dict(
                material=material,
                density_kg_m3=float(density),
                block_friction=float(friction),
                ground_friction=float(ground_friction),
            ),
            gravity_m_s2=float(gravity),
            tier=bucket,
            layers=int(n_layers),
            n_blocks=int(n_blocks),
            stress_design_param=float(u),
            block_mass_kg=mass.tolist(),
            physics=dict(
                engine='mujoco',
                state_fps=STATE_FPS,
                image_fps=IMAGE_FPS,
                observation_s=SIM_SECONDS,
                substeps=substeps,
                collision='box-box, condim=3',
            ),
        )
        _dump_json(os.path.join(folder, 'spec.json'), initial_gt)
        np.savez_compressed(
            os.path.join(folder, 'trajectory.npz'),
            qpos_primary=qpos.astype(np.float32),
            qvel_primary=qvel.astype(np.float32),
            mass_kg=mass.astype(np.float32),
        )
        labels_out = dict(
            sample_id=sid,
            collapse_by_6s=lab['collapse_by_6s'],
            collapse_by_10s=lab['collapse_by_10s'],
            first_move_s=[(v if v >= 0 else None) for v in lab['first_move_s']],
            collapse_start_s=lab['collapse_start_s'],
            max_displacement_m=lab['max_displacement_m'],
            max_disp_edges=lab['max_disp_edges'],
            max_rot_deg=lab['max_rot_deg'],
            mass_affected_frac=lab['mass_affected_frac'],
        )
        _dump_json(os.path.join(folder, 'labels.json'), labels_out)

        rows.append(dict(
            seed=sample_seed,
            sample_id=sid,
            status='ok',
            family=family,
            bucket=bucket,
            v9_split=('seen' if family in ACTIVE_SEEN else 'unseen'),
            tier=bucket,
            material=material,
            layers=int(n_layers),
            n_blocks=int(n_blocks),
            gravity=float(gravity),
            stress=float(u),
            lean_ratio=float(meta['lean_ratio']),
            collapse_by_6s=lab['collapse_by_6s'],
            collapse_by_10s=lab['collapse_by_10s'],
            collapse_start_s=lab['collapse_start_s'],
            max_displacement_m=lab['max_displacement_m'],
            max_disp_edges=lab['max_disp_edges'],
            mass_affected_frac=lab['mass_affected_frac'],
            tower_height_m=lab['tower_height_m'],
            wall_s=round(wall, 4),
        ))

    stats['wall_s'] = round(time.perf_counter() - t_cell, 2)
    return rows, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True, help='输出数据集目录，如 ../data/v9_mj_test')
    ap.add_argument('--families', nargs='*', default=list(ACTIVE_FAMILIES))
    ap.add_argument('--buckets', nargs='*', default=list(BUCKETS))
    ap.add_argument('--target-each', type=int, default=10,
                    help='每个 (family, bucket) 格子的目标稳/倒样本数（各 target-each 座）')
    ap.add_argument('--max-attempts', type=int, default=80,
                    help='每个格子最大尝试次数（防止极难倒塌的格子卡住）')
    ap.add_argument('--workers', type=int, default=max(1, min(16, (os.cpu_count() or 8) - 2)))
    ap.add_argument('--seed0', type=int, default=20261207)
    ap.add_argument('--substeps', type=int, default=8)
    ap.add_argument('--density', type=float, default=600.0)
    ap.add_argument('--friction', type=float, default=0.60)
    ap.add_argument('--ground-friction', type=float, default=0.60)
    ap.add_argument('--gravity', type=float, default=9.81)
    ap.add_argument('--material', default='wood')
    args = ap.parse_args()

    out_root = os.path.abspath(args.out)
    os.makedirs(os.path.join(out_root, 'samples'), exist_ok=True)

    jobs = []
    idx = 0
    # 先派发耗时的 complex_25_60 格子，避免并行末尾出现长尾等待
    bucket_prio = {'complex_25_60': 0, 'medium_9_24': 1, 'primitive_6_8': 2}
    ordered_buckets = sorted(args.buckets, key=lambda b: bucket_prio.get(b, 9))
    for bkt in ordered_buckets:
        for fam in args.families:
            jobs.append((
                idx, fam, bkt, args.target_each, args.max_attempts, args.seed0,
                out_root, args.substeps, args.density, args.friction,
                args.ground_friction, args.gravity, args.material,
            ))
            idx += 1

    print(f'[v9_mj] 开始生成：{len(args.families)} 家族 × {len(args.buckets)} 档 = '
          f'{len(jobs)} 格，每格目标 {args.target_each} 稳 + {args.target_each} 倒，'
          f'workers={args.workers}', flush=True)

    t_all = time.perf_counter()
    all_rows, all_stats = [], []
    if args.workers <= 1:
        for job in jobs:
            rows, st = generate_cell(job)
            all_rows.extend(rows)
            all_stats.append(st)
            print(f"  [{st['family']:20s} | {st['bucket']:13s}] "
                  f"ok={st['ok_stable']}稳/{st['ok_collapse']}倒 "
                  f"(尝试{st['attempts']}, 几何拒{st['geom_fail']}, 物理拒{st['phys_fail']}, {st['wall_s']}s)",
                  flush=True)
    else:
        with Pool(processes=args.workers) as pool:
            for rows, st in pool.imap_unordered(generate_cell, jobs):
                all_rows.extend(rows)
                all_stats.append(st)
                print(f"  [{st['family']:20s} | {st['bucket']:13s}] "
                      f"ok={st['ok_stable']}稳/{st['ok_collapse']}倒 "
                      f"(尝试{st['attempts']}, 几何拒{st['geom_fail']}, 物理拒{st['phys_fail']}, {st['wall_s']}s)",
                      flush=True)

    all_rows.sort(key=lambda r: (r['family'], r['bucket'], r['seed']))
    all_stats.sort(key=lambda s: (s['family'], s['bucket']))

    with open(os.path.join(out_root, 'index.jsonl'), 'w', encoding='utf-8') as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

    total_wall = round(time.perf_counter() - t_all, 2)
    n_ok = len(all_rows)
    n_col = sum(r['collapse_by_6s'] for r in all_rows)
    meta = dict(
        generator='seqpred/generate_v9_mujoco.py',
        source_families='work_related/v9-bullet-tower-collapse/code/task2_v8/bullet_datagen/families.py',
        engine='mujoco',
        families=args.families,
        buckets=args.buckets,
        target_each=args.target_each,
        max_attempts=args.max_attempts,
        seed0=args.seed0,
        substeps=args.substeps,
        physics=dict(
            density=args.density, friction=args.friction,
            ground_friction=args.ground_friction, gravity=args.gravity,
            material=args.material, seconds=SIM_SECONDS, state_fps=STATE_FPS,
            image_fps=IMAGE_FPS, frames_per_image=FRAMES_PER_IMAGE,
        ),
        n_samples=n_ok,
        n_collapse=n_col,
        n_stable=n_ok - n_col,
        collapse_rate=round(n_col / max(n_ok, 1), 4),
        wall_s=total_wall,
        cell_stats=all_stats,
    )
    _dump_json(os.path.join(out_root, 'meta.json'), meta)
    print(f'[v9_mj] 完成：{n_ok} 座有效塔（{n_col} 倒 / {n_ok - n_col} 稳，'
          f'倒塌率 {n_col / max(n_ok, 1):.1%}），耗时 {total_wall} s -> {out_root}')


if __name__ == '__main__':
    main()
