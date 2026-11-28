"""generate_tall.py —— 生成"高塔"数据集（实验 A：把块数从 ≤9 推到 12–18）。

为什么单独一个脚本而不是改 `generate.py`：现有数据集（v3/v4）的可复现性不能动。
这里**复用同一个 `work()`**、同一个落盘格式，唯一区别是把层数从"按 tier 采样"
改成**显式指定 7–10 层**（每层可能是双块层，所以块数会到 12–18）。

同时输出 `meta.json` / `index.jsonl` / `summary.json`，三者格式与 `generate.py` 一致，
所以后面的 `seqdata.build_dataset` 不用任何改动。

用法：
    python generate_tall.py --out ..\\data\\v5_tall --samples 1200 --layers 7 10
"""
import argparse
import json
import os
import time
from multiprocessing import Pool

from generate import _dump_json, _mujoco_version, work
from tower_sim import (IMAGE_FPS, MATERIALS, N_STATES, PHYSICS_S, STATE_FPS,
                       image_frame_indices)

# 与 generate.py 保持一致；主分支 8 子步、验证分支 16 子步
SUBSTEPS = {'primary': 8, 'confirmation': 16}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', required=True)
    ap.add_argument('--samples', type=int, default=1200)
    ap.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 4) // 2))
    ap.add_argument('--layers', type=int, nargs=2, default=[7, 10],
                    metavar=('LO', 'HI'), help='层数范围（含端点）')
    ap.add_argument('--branches', type=int, default=1, choices=(1, 2),
                    help='默认 1：高塔仿真更贵，双分支验证先不做')
    ap.add_argument('--seed0', type=int, default=950000, help='与 v3/v4 的种子错开')
    ap.add_argument('--u_lo', type=float, default=0.12)
    ap.add_argument('--u_hi', type=float, default=0.85)
    ap.add_argument('--scale', type=float, default=1.0)
    ap.add_argument('--g_lo', type=float, default=0.80)
    ap.add_argument('--g_hi', type=float, default=1.20)
    ap.add_argument('--kick_max', type=float, default=0.015)
    a = ap.parse_args()

    lo, hi = a.layers
    layers_cycle = list(range(lo, hi + 1))
    out_root = os.path.abspath(a.out)
    os.makedirs(os.path.join(out_root, 'samples'), exist_ok=True)
    _dump_json(os.path.join(out_root, 'meta.json'), dict(
        generator='seqpred/generate_tall.py (reuses generate.work)',
        engine='mujoco', mujoco_version=_mujoco_version(),
        experiment='A: tall towers',
        samples_requested=a.samples, workers=a.workers, branches=a.branches,
        seed0=a.seed0, layers_range=[lo, hi],
        eccentricity=[a.u_lo, a.u_hi], scale=a.scale,
        gravity_range=[a.g_lo, a.g_hi], kick_max=a.kick_max,
        protocol=dict(physics_s=PHYSICS_S, state_fps=STATE_FPS, image_fps=IMAGE_FPS,
                      n_states=N_STATES, n_images=len(image_frame_indices()),
                      substeps=SUBSTEPS, collapse_rotation_deg=30.0,
                      collapse_translation_scale=0.5, hold_s=0.1),
        materials={k: dict(density=v['density'], friction=v['friction'])
                   for k, v in MATERIALS.items()},
        started_at=time.strftime('%Y-%m-%d %H:%M:%S')))

    # 每个 seed 固定一个层数，取模轮转 —— 保证各层数都有足够样本，便于按块数分层评估
    jobs = [(a.seed0 + i, out_root, a.branches, a.u_lo, a.u_hi, a.scale,
             a.g_lo, a.g_hi, a.kick_max, layers_cycle[i % len(layers_cycle)])
            for i in range(a.samples)]

    t0 = time.perf_counter()
    rows, done = [], 0
    with Pool(processes=a.workers) as pool:
        for row in pool.imap_unordered(work, jobs, chunksize=2):
            rows.append(row)
            done += 1
            if done % 50 == 0 or done == len(jobs):
                ok = sum(r['status'] == 'ok' for r in rows)
                el = time.perf_counter() - t0
                print(f'[{done}/{len(jobs)}] ok={ok} elapsed={el:.0f}s '
                      f'eta={el / done * (len(jobs) - done):.0f}s', flush=True)

    rows.sort(key=lambda r: r['seed'])
    with open(os.path.join(out_root, 'index.jsonl'), 'w', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

    ok = [r for r in rows if r['status'] == 'ok']
    pos = sum(r['collapse_by_6s'] for r in ok)
    nb = {}
    for r in ok:
        nb[r['n_blocks']] = nb.get(r['n_blocks'], 0) + 1
    summary = dict(
        requested=a.samples, ok=len(ok),
        rejected_geometry=sum(r['status'] == 'rejected_geometry' for r in rows),
        rejected_physics=sum(r['status'] == 'rejected_physics' for r in rows),
        errors=sum(r['status'] == 'error' for r in rows),
        collapse_6s=pos, collapse_rate=round(pos / max(1, len(ok)), 4),
        n_blocks_hist={int(k): int(v) for k, v in sorted(nb.items())},
        max_n_blocks=max(nb) if nb else 0,
        wall_min=round((time.perf_counter() - t0) / 60, 2),
        finished_at=time.strftime('%Y-%m-%d %H:%M:%S'))
    _dump_json(os.path.join(out_root, 'summary.json'), summary)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
