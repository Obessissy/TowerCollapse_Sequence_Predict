"""双分支差异 = 这个任务"数值/混沌地板"的估计。

数据里每个样本有两条**独立仿真**的轨迹（8 子步 primary、16 子步 confirmation），
初始条件完全相同。它们的差异只来自积分器/接触求解的微小扰动，被动力学放大。
如果模型在 3 s 的误差已经接近这个差异，说明剩下的误差不是"模型没学好"，
而是"这条轨迹本身对初始状态极其敏感"（倒塌是混沌的）。

**参考帧必须和模型一致**（观测窗最后一帧）：观测窗改成 13 帧（1.0 s）时，
地板也要从第 12 帧开始量，否则新旧数字不可比。

用法：
    python branch_divergence.py --data ../data/v3_scale3 --split-file ../data/cache/splits_v3test.json
    python branch_divergence.py ... --obs-steps 13 --pred-start 13 --pred-end 37
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from seqdata import FRAMES_PER_IMAGE, quat_normalize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--split-file', required=True, help='splits.json（只用 test 里的样本）')
    ap.add_argument('--obs-steps', type=int, default=7, help='观测窗帧数（12 fps）')
    ap.add_argument('--pred-start', type=int, default=7)
    ap.add_argument('--pred-end', type=int, default=37)
    ap.add_argument('--out', default='')
    args = ap.parse_args()

    with open(args.split_file, encoding='utf-8') as f:
        ids = json.load(f)['test']
    rows = {}
    with open(os.path.join(args.data, 'index.jsonl'), encoding='utf-8') as f:
        for line in f:
            r = json.loads(line)
            if r.get('status') == 'ok' and r['sample_id'] in set(ids):
                rows[r['sample_id']] = r

    pred_idx = np.arange(args.pred_start, args.pred_end)
    last = args.obs_steps - 1
    pos_err, rot_err, labels = [], [], []
    for sid in ids:
        row = rows.get(sid)
        if row is None:
            continue
        folder = os.path.join(args.data, 'samples', sid)
        with open(os.path.join(folder, 'spec.json'), encoding='utf-8') as f:
            spec = json.load(f)
        with np.load(os.path.join(folder, 'trajectory.npz')) as z:
            qa = z['qpos_primary'].astype(np.float64)[::FRAMES_PER_IMAGE]
            qb = z['qpos_confirmation'].astype(np.float64)[::FRAMES_PER_IMAGE]
        edge = np.array([min(b['dimensions_m']) for b in spec['blocks']])[None, :, None]
        da = (qa[pred_idx, :, :3] - qa[last, :, :3][None]) / edge        # [H,n,3]
        db = (qb[pred_idx, :, :3] - qb[last, :, :3][None]) / edge
        pos_err.append(np.linalg.norm(da - db, axis=-1).mean(axis=1))    # [H]
        rot_err.append(2.0 * np.degrees(np.arccos(np.clip(
            np.abs((quat_normalize(qa[pred_idx, :, 3:7]) *
                    quat_normalize(qb[pred_idx, :, 3:7])).sum(-1)), -1, 1))).mean(axis=1))
        labels.append(int(row['collapse_by_6s']))

    pos_err = np.array(pos_err)          # [N,H]
    rot_err = np.array(rot_err)
    labels = np.array(labels)
    times = (args.pred_start + np.arange(len(pred_idx))) / 12.0

    print(f'{len(labels)} 个测试样本（阳性 {labels.sum()}）')
    print(f'{"时刻s":>6} {"位置(全体)":>10} {"位置(仅倒塌)":>12} {"旋转(全体)":>10} {"旋转(仅倒塌)":>12}')
    for t in (1.0, 1.5, 2.0, 3.0):
        i = int(np.argmin(np.abs(times - t)))
        pc = pos_err[labels == 1, i].mean() if (labels == 1).any() else float('nan')
        rc = rot_err[labels == 1, i].mean() if (labels == 1).any() else float('nan')
        print(f'{times[i]:6.2f} {pos_err[:, i].mean():10.4f} {pc:12.4f} '
              f'{rot_err[:, i].mean():10.2f} {rc:12.2f}')

    if args.out:
        with open(args.out, 'w', encoding='utf-8') as f:
            json.dump(dict(times=times.tolist(), n=int(len(labels)),
                           pos_all=pos_err.mean(0).tolist(),
                           pos_collapse=pos_err[labels == 1].mean(0).tolist(),
                           rot_all=rot_err.mean(0).tolist(),
                           rot_collapse=rot_err[labels == 1].mean(0).tolist()),
                      f, ensure_ascii=False, indent=1)
        print('写入', args.out)


if __name__ == '__main__':
    main()
