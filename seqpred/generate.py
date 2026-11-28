"""批量生成 MuJoCo 塔倒塌数据集（V7 协议 + 材质/重力/摩擦变化）。

用法：
    python generate.py --out data/v1 --samples 2000 --workers 6 --branches 2

产物：
    data/v1/meta.json
    data/v1/index.jsonl                 # 每行一个样本
    data/v1/samples/<sid>/spec.json     # 初始 GT（白名单：几何 + 物理条件 + 材质）
    data/v1/samples/<sid>/trajectory.npz# qpos_primary/confirmation [601,n,7], qvel, mass
    data/v1/samples/<sid>/labels.json   # 6s/10s 标签、逐块首次运动时刻、质量门
"""
import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tower_sim import (IMAGE_FPS, MATERIALS, N_STATES, PHYSICS_S, STATE_FPS,
                       image_frame_indices, label_trajectory, rollout, sample_spec,
                       settle_time)

SUBSTEPS = {'primary': 8, 'confirmation': 16}


def _dump_json(path, obj):
    tmp = path + '.tmp'
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=1)
    os.replace(tmp, path)


def work(job):
    # 兼容两种 job：9 元组（原行为，层数由 tier 采样）或 10 元组（末尾追加层数）
    seed, out_root, branches, u_lo, u_hi, scale, g_lo, g_hi, kick_max = job[:9]
    layers_override = job[9] if len(job) > 9 else None
    sid = f'tc_{seed:06d}'
    folder = os.path.join(out_root, 'samples', sid)
    try:
        spec = sample_spec(seed, u_lo, u_hi, g_lo=g_lo, g_hi=g_hi,
                           kick_max=kick_max, scale=scale,
                           layers_override=layers_override)
        if not spec['valid']:
            return dict(seed=seed, sample_id=sid, status='rejected_geometry')

        t0 = time.perf_counter()
        qpos, qvel, mass = rollout(spec, SUBSTEPS['primary'])
        lab = label_trajectory(qpos, spec)
        traj = dict(qpos_primary=qpos.astype(np.float32),
                    qvel_primary=qvel.astype(np.float32),
                    mass_kg=mass.astype(np.float32))

        agree = None
        if branches > 1:
            qpos2, qvel2, _ = rollout(spec, SUBSTEPS['confirmation'])
            lab2 = label_trajectory(qpos2, spec)
            traj['qpos_confirmation'] = qpos2.astype(np.float32)
            agree = bool(lab['collapse_by_6s'] == lab2['collapse_by_6s']
                         and lab['collapse_by_10s'] == lab2['collapse_by_10s'])

        if lab['rejected']:
            return dict(seed=seed, sample_id=sid, status='rejected_physics',
                        reasons=lab['rejected'])

        os.makedirs(folder, exist_ok=True)
        # 模型侧白名单：只有几何 + 物理条件，不含未来信息、不含标签
        initial_gt = dict(
            schema_version='towercollapse-mj-1',
            sample_id=sid,
            blocks=[dict(id=b['id'], layer=b['layer'],
                         dimensions_m=b['dims'], position_m=b['pos'],
                         yaw_rad=b['yaw']) for b in spec['blocks']],
            physical_profile=dict(material=spec['material'],
                                  density_kg_m3=spec['density'],
                                  block_friction=spec['friction'],
                                  ground_friction=spec['ground_friction']),
            gravity_m_s2=spec['gravity'],
            tier=spec['tier'], layers=spec['layers'], n_blocks=len(spec['blocks']),
            stress_design_param=spec['stress'],
            block_mass_kg=mass.tolist(),
            physics=dict(engine='mujoco', version=_mujoco_version(),
                         state_fps=STATE_FPS, image_fps=IMAGE_FPS,
                         observation_s=PHYSICS_S, collision='box-box, condim=3'),
            note='Initial geometry and declared physical conditions only. '
                 'No future state, label or generator outcome included.',
        )
        _dump_json(os.path.join(folder, 'spec.json'), initial_gt)
        np.savez_compressed(os.path.join(folder, 'trajectory.npz'), **traj)
        labels = dict(sample_id=sid,
                      collapse_by_6s=lab['collapse_by_6s'],
                      collapse_by_10s=lab['collapse_by_10s'],
                      # -1 是"这块从头到尾没动"的哨兵，写进 json 前换成 null，
                      # 否则会看到 -0.0167 s 这种"比 t=0 还早"的假时刻
                      first_move_s=[(v if v >= 0 else None) for v in lab['first_move_s']],
                      collapse_start_s=lab['collapse_start_s'],
                      settle_s=settle_time(qpos, spec, qvel),
                      max_displacement_m=lab['max_displacement_m'],
                      motion_stopped_by_6s=lab['motion_stopped_by_6s'],
                      branch_agreement_6s_10s=agree)

        _dump_json(os.path.join(folder, 'labels.json'), labels)

        return dict(seed=seed, sample_id=sid, status='ok',
                    tier=spec['tier'], material=spec['material'],
                    layers=spec['layers'], n_blocks=len(spec['blocks']),
                    gravity=spec['gravity'], stress=spec['stress'],
                    collapse_by_6s=lab['collapse_by_6s'],
                    collapse_by_10s=lab['collapse_by_10s'],
                    collapse_start_s=lab['collapse_start_s'],
                    max_displacement_m=lab['max_displacement_m'],
                    branch_agreement=agree,
                    wall_s=round(time.perf_counter() - t0, 4))
    except Exception as error:                      # 单样本失败不能拖垮整批
        import traceback
        return dict(seed=seed, sample_id=sid, status='error',
                    error=f'{type(error).__name__}: {error}',
                    traceback=traceback.format_exc()[-1500:])


def _mujoco_version():
    try:
        import mujoco
        return mujoco.__version__
    except Exception:
        return 'unknown'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--samples', type=int, default=2000)
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 4) // 2))
    ap.add_argument('--branches', type=int, default=2, choices=(1, 2))
    ap.add_argument('--seed0', type=int, default=1)
    ap.add_argument('--u_lo', type=float, default=0.12, help='偏心度下限')
    ap.add_argument('--u_hi', type=float, default=0.85, help='偏心度上限')
    ap.add_argument('--scale', type=float, default=1.0, help='整体几何尺度倍数')
    ap.add_argument('--g_lo', type=float, default=0.80, help='重力倍数下限（相对 9.81）')
    ap.add_argument('--g_hi', type=float, default=1.20, help='重力倍数上限')
    ap.add_argument('--kick_max', type=float, default=0.015, help='初始扰动幅度上限')
    args = ap.parse_args()

    out_root = os.path.abspath(args.out)
    os.makedirs(os.path.join(out_root, 'samples'), exist_ok=True)
    _dump_json(os.path.join(out_root, 'meta.json'), dict(
        generator='seqpred/tower_sim.py', engine='mujoco',
        mujoco_version=_mujoco_version(),
        samples_requested=args.samples, workers=args.workers, branches=args.branches,
        seed0=args.seed0, eccentricity=[args.u_lo, args.u_hi], scale=args.scale,
        gravity_range=[args.g_lo, args.g_hi], kick_max=args.kick_max,
        protocol=dict(physics_s=PHYSICS_S, state_fps=STATE_FPS, image_fps=IMAGE_FPS,
                      n_states=N_STATES, n_images=len(image_frame_indices()),
                      substeps=SUBSTEPS,
                      collapse_rotation_deg=30.0, collapse_translation_scale=0.5,
                      hold_s=0.1),
        materials={k: dict(density=v['density'], friction=v['friction'])
                   for k, v in MATERIALS.items()},
        started_at=time.strftime('%Y-%m-%d %H:%M:%S'),
    ))

    jobs = [(args.seed0 + i, out_root, args.branches, args.u_lo, args.u_hi, args.scale,
             args.g_lo, args.g_hi, args.kick_max)
            for i in range(args.samples)]
    t0 = time.perf_counter()
    rows, done = [], 0
    with Pool(processes=args.workers) as pool:
        for row in pool.imap_unordered(work, jobs, chunksize=4):
            rows.append(row)
            done += 1
            if done % 50 == 0 or done == len(jobs):
                ok = sum(r['status'] == 'ok' for r in rows)
                el = time.perf_counter() - t0
                print(f'[{done}/{len(jobs)}] ok={ok} '
                      f'elapsed={el:.0f}s eta={el / done * (len(jobs) - done):.0f}s',
                      flush=True)

    rows.sort(key=lambda r: r['seed'])
    with open(os.path.join(out_root, 'index.jsonl'), 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

    ok = [r for r in rows if r['status'] == 'ok']
    pos = sum(r['collapse_by_6s'] for r in ok)
    summary = dict(
        requested=args.samples, ok=len(ok),
        rejected_geometry=sum(r['status'] == 'rejected_geometry' for r in rows),
        rejected_physics=sum(r['status'] == 'rejected_physics' for r in rows),
        errors=sum(r['status'] == 'error' for r in rows),
        collapse_6s=pos, collapse_rate=round(pos / max(1, len(ok)), 4),
        branch_agreement=round(sum(bool(r['branch_agreement']) for r in ok) / max(1, len(ok)), 4),
        wall_min=round((time.perf_counter() - t0) / 60, 2),
        by_tier={t: sum(1 for r in ok if r['tier'] == t) for t in ('simple', 'medium', 'complex')},
        by_material={m: sum(1 for r in ok if r['material'] == m) for m in MATERIALS},
        finished_at=time.strftime('%Y-%m-%d %H:%M:%S'),
    )
    _dump_json(os.path.join(out_root, 'summary.json'), summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()

