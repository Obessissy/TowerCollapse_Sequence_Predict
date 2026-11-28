"""给小组报告用的数据集统计 + "哪座塔最复杂"的排名。

复杂度分（越大越复杂）：
    6*层数 + 2*块数 + 3*支撑边数 + 2*(最终翻转>30°的块数) + 1*(最终位移>0.5行的块数)
只用 v4_big（最大的那份）排名，其他数据集只给分布。

用法：python data_report.py
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import seqdata

ROOTS = [('v1', '../data/v1'), ('v3', '../data/v3_scale3'),
         ('v4', '../data/v4_big'), ('v5', '../data/v5_shift_g06')]


def load_rows(root):
    rows = []
    with open(os.path.join(root, 'index.jsonl'), encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            if r.get('status') == 'ok':
                r['_root'] = root
                rows.append(r)
    return rows


def block_counts(rows, root, sample_fn, cap=400):
    """抽一部分样本算"支撑边数"这类需要读 spec 的量。"""
    import random
    random.seed(0)
    pick = random.sample(rows, min(cap, len(rows)))
    out = []
    for r in pick:
        folder = os.path.join(root, 'samples', r['sample_id'])
        with open(os.path.join(folder, 'spec.json'), encoding='utf-8') as f:
            spec = json.load(f)
        out.append(sample_fn(spec))
    return np.array(out)


def main():
    print('=' * 70)
    print('各数据集规模 / 层数 / 块数分布')
    print('=' * 70)
    for tag, root in ROOTS:
        rows = load_rows(root)
        layers = np.array([r['layers'] for r in rows])
        nb = np.array([r['n_blocks'] for r in rows])
        col = np.array([r['collapse_by_6s'] for r in rows])
        mat = {}
        for r in rows:
            mat[r['material']] = mat.get(r['material'], 0) + 1
        print(f'{tag:4s} n={len(rows):6d}  层数 {layers.min()}-{layers.max()}'
              f'（均值 {layers.mean():.2f}）  块数 {nb.min()}-{nb.max()}'
              f'（均值 {nb.mean():.2f}）  6s 倒塌率 {col.mean():.1%}  '
              f'材质 {mat}')

    # ---------------- 最复杂的塔
    root = '../data/v4_big'
    rows = load_rows(root)
    print('\n' + '=' * 70)
    print('v4_big 里最复杂的塔（按块数→层数→实测运动量排序）')
    print('=' * 70)
    cand = sorted(rows, key=lambda r: (-r['n_blocks'], -r['layers'],
                                       -r['max_displacement_m']))[:12]
    print(f'{"sample_id":12s} {"块数":>3s} {"层":>2s} {"tier":8s} {"材质":6s} '
          f'{"重力":>5s} {"偏心u":>5s} {"倒塌s":>6s} {"最大位移m":>9s} {"翻转块数":>6s}')
    best = []
    for r in cand:
        folder = os.path.join(root, 'samples', r['sample_id'])
        with open(os.path.join(folder, 'spec.json'), encoding='utf-8') as f:
            spec = json.load(f)
        dims = np.array([b['dimensions_m'] for b in spec['blocks']])
        edge = dims.min(axis=1)
        with np.load(os.path.join(folder, 'trajectory.npz')) as z:
            q = z['qpos_primary'].astype(np.float64)
        pos, quat = q[:, :, :3], q[:, :, 3:7]
        n = len(spec['blocks'])
        pos, quat = pos[:, :n], quat[:, :n]
        disp = np.linalg.norm(pos[-1] - pos[0], axis=-1) / edge      # 末帧相对 t=0
        R0, R1 = seqdata.quat_to_rotmat(quat[0]), seqdata.quat_to_rotmat(quat[-1])
        rel = np.einsum('nij,nkj->nik', R0, R1)                      # R0ᵀR1
        ang = np.degrees(np.arccos(np.clip((np.trace(rel, axis1=1, axis2=2) - 1) / 2, -1, 1)))
        n_rot = int((ang > 30).sum())
        n_mov = int((disp > 0.5).sum())
        # 支撑边数 = 有接触关系的块对数（用 seqdata 的支撑图）
        st, adj, _ = seqdata.structure_features(spec)
        n_edge = int(adj.sum() // 2)
        score = 6 * r['layers'] + 2 * n + 3 * n_edge + 2 * n_rot + n_mov
        best.append((score, r, n_rot, n_mov, n_edge, ang.max()))
        cs = r['collapse_start_s']
        print(f'{r["sample_id"]:12s} {n:3d} {r["layers"]:2d} {r["tier"]:8s} '
              f'{r["material"]:6s} {r["gravity"] / 9.81:5.2f} {r["stress"]:5.2f} '
              f'{cs if cs is not None else float("nan"):6.2f} '
              f'{r["max_displacement_m"]:9.3f} {n_rot:6d}')

    best.sort(key=lambda x: -x[0])
    score, r, n_rot, n_mov, n_edge, amax = best[0]
    print(f'\n>>> 综合复杂度最高：{r["sample_id"]}（复杂度分 {score}）')
    print(f'    {r["layers"]} 层 / {r["n_blocks"]} 块 / {r["tier"]} 档 / {r["material"]} / '
          f'重力 {r["gravity"] / 9.81:.2f} g / 设计偏心 u={r["stress"]:.2f}')
    print(f'    {n_edge} 条支撑边；6 s 内 {n_rot} 块翻转 >30°、{n_mov} 块位移 >0.5×最短边，'
          f'最大转角 {amax:.0f}°')
    print(f'    倒塌起始 {r["collapse_start_s"]} s；最大位移 {r["max_displacement_m"]:.3f} m')
    print(f'    路径 data/v4_big/samples/{r["sample_id"]}/')


if __name__ == '__main__':
    main()
