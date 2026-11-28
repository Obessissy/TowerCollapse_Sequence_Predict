"""make_contact_labels.py -- 生成"未来每帧每块的接触度数"标签（方向 B 的监督信号）。

**为什么这个信号有价值**：它是位移目标里**没有的**额外信息，而且是离散的
（块在几块/地面之间受挤压），正好落在模型擅长的那一侧——我们的崩塌判别
AUC 已达 0.9987，而 24×n×3 个连续数字却学不好。

**怎么做**：`spec.json` 不存初始 kick，所以不能靠 spec 重建；从 `trajectory.npz`
的 `qpos_primary[0]` / `qvel_primary[0]` 起步（完整状态），用与数据生成相同的
substeps 步进，读取 MuJoCo 的接触表，把 geom 映射回块号（body_id − 1）。

输出一个 npz：`ids`（sample_id 列表）+ `deg`（[N, n_max, H] uint8，接触度数），
只有 15 MB 左右，传远端很便宜。

    python make_contact_labels.py --data ..\\data\\v5_tall ..\\data\\v5_tall2 ... \\
        --out ..\\data\\cache\\contact_v5tall6.npz --workers 20
"""
import argparse
import json
import os
from multiprocessing import Pool
from pathlib import Path

import numpy as np

SUBSTEPS = 8
IMG_FPS, STATE_FPS = 12, 60
FRAMES = list(range(13, 37))            # 预测窗口（与缓存 pred_start..pred_end 一致）


def block_contact_degree(model, data):
    """把当前接触表压成每块的接触度数 [n]（只算块-块，地面不算）。"""
    import mujoco
    n = model.nq // 7
    deg = np.zeros(n, dtype=np.uint8)
    for j in range(data.ncon):
        c = data.contact[j]
        b1 = int(model.geom_bodyid[c.geom1])        # 0 = world/ground
        b2 = int(model.geom_bodyid[c.geom2])
        if b1 > 0:
            deg[b1 - 1] = min(255, int(deg[b1 - 1]) + 1)
        if b2 > 0:
            deg[b2 - 1] = min(255, int(deg[b2 - 1]) + 1)
    return deg


def work(job):
    root, sid, n_max, H = job
    import mujoco
    folder = Path(root) / 'samples' / sid
    try:
        with open(folder / 'spec.json', encoding='utf-8') as f:
            gt = json.load(f)
        with np.load(folder / 'trajectory.npz') as z:
            q0 = z['qpos_primary'][0].copy()
            v0 = z['qvel_primary'][0].copy()
        from render import spec_from_initial_gt
        from tower_sim import build_model
        spec = spec_from_initial_gt(gt, None)
        model, _d, _x = build_model(spec, SUBSTEPS)
        data = mujoco.MjData(model)
        data.qpos[:] = np.asarray(q0, float).reshape(-1)
        data.qvel[:] = np.asarray(v0, float).reshape(-1)
        mujoco.mj_forward(model, data)

        n = model.nq // 7
        deg = np.zeros((n_max, H), np.uint8)
        want = {f * (STATE_FPS // IMG_FPS): k for k, f in enumerate(FRAMES)}
        last = max(want)
        for t in range(last + 1):
            if t:
                for _ in range(SUBSTEPS):
                    mujoco.mj_step(model, data)
            if t in want:
                deg[:n, want[t]] = block_contact_degree(model, data)
        return sid, deg
    except Exception as e:                      # 单样本失败不影响整批
        return sid, f'{type(e).__name__}: {e}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', nargs='+', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--workers', type=int, default=20)
    ap.add_argument('--n-max', type=int, default=28)
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()

    H = len(FRAMES)
    jobs = []
    for root in a.data:
        p = Path(root) / 'index.jsonl'
        if not p.exists():
            continue
        for line in p.read_text(encoding='utf-8').splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get('status') == 'ok':
                jobs.append((root, r['sample_id'], a.n_max, H))
    if a.limit:
        jobs = jobs[:a.limit]
    print(f'[contact] {len(jobs)} 个样本，n_max={a.n_max}，H={H}，workers={a.workers}')

    ids, degs, bad = [], [], 0
    with Pool(a.workers) as pool:
        for i, (sid, d) in enumerate(pool.imap_unordered(work, jobs, chunksize=8)):
            if isinstance(d, str):
                bad += 1
                if bad <= 3:
                    print(f'  [fail] {sid}: {d}')
                continue
            ids.append(sid)
            degs.append(d)
            if (i + 1) % 2000 == 0:
                print(f'  {i + 1}/{len(jobs)}', flush=True)

    arr = np.stack(degs) if degs else np.zeros((0, a.n_max, H), np.uint8)
    order = np.argsort(ids)
    np.savez_compressed(a.out, ids=np.array([ids[i] for i in order]),
                        deg=arr[order], frames=np.array(FRAMES))
    print(f'[contact] 写入 {a.out}  shape={arr.shape}  失败 {bad} 个')
    if len(arr):
        print(f'  度数均值 {arr.mean():.2f} 最大 {arr.max()}  '
              f'全零样本占比 {(arr.sum(axis=(1,2)) == 0).mean() * 100:.1f}%')


if __name__ == '__main__':
    main()
