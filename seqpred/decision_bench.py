"""决策质量基准 · 数据侧：为"逐层放置"生成候选塔 + MuJoCo 真值。

要回答的问题（对应任务三）：**给定一座塔，在顶部再放一块，放在哪里会倒？**
模型只能靠"当前几何 + 零动力学"回答 —— 这正是规划循环每一步真实可得的信息。

四条设计纪律（第一版踩过的坑都在这儿）：

1. **base 塔必须自己站得住**。数据集里的塔是按 u∈[0.12,0.85] 采的，很多本身就在临界，
   放什么都倒 —— 那样测出来的不是"放置决策"，而是"这个塔本来就快倒"。所以先单独仿真
   base（不加新块），只保留 `collapse_by_6s==0` 的塔。
2. **每座塔必须有两种标签的候选**，否则塔内排序（Spearman / top-1）无定义。全倒或全不倒
   的塔整座丢弃。
3. **新块不加初始扰动**（kick=0）。问的是"放上去自己会不会倒"，不是"摇一摇倒不倒"。
4. **必须带非学习基线**：重心是否落在支撑面内（COM-in-support）。学习模型打不赢它就没有
   资格上 planner。注意基线要分两个量：
     margin_all = 全塔最小裕度（决定会不会倒，但 base 固定时它往往是常数）
     margin_top = 新块与它下面那块之间的裕度（**随候选变化**，才是决策变量）

产出（`--out`）：
    index.jsonl                      每行一个候选：放置参数、标签、真值风险、几何基线
    samples/t<tid>/cand_<k>.json     完整 spec（含新块）+ 标签，供打分脚本读取
    summary.json                     倒塌率、按 u 的单调性、基线 AUC、丢弃原因统计、耗时

用法（纯 CPU，不需要 GPU）：
    python decision_bench.py --out ../data/decision_bench --towers 40 --workers 6
    python decision_bench.py --out ../data/_db_smoke --towers 3 --workers 6   # 冒烟
"""
import argparse
import copy
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tower_sim import label_trajectory, rollout, sample_spec, validate_spec

DIRS = ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))
US = (0.0, 0.55, 0.90)


def candidates():
    return [(dx, dy, u) for i, (dx, dy) in enumerate(DIRS)
            for u in (US[:1] if i == 0 else US[1:])]


# ------------------------------------------------------------------ 几何基线
def margin_2d(upper_xy, lower_xy, lower_dims, lower_yaw):
    """上层重心在其支撑块局部系里的归一化裕度（>0 在支撑面内）。"""
    c, s = np.cos(-lower_yaw), np.sin(-lower_yaw)
    dx, dy = upper_xy[0] - lower_xy[0], upper_xy[1] - lower_xy[1]
    lx, ly = c * dx - s * dy, s * dx + c * dy
    return float(min(1.0 - abs(lx) / (lower_dims[0] / 2.0),
                     1.0 - abs(ly) / (lower_dims[1] / 2.0)))


def support_margins(spec, top_id=None):
    """返回 (margin_all, margin_top)：全塔最小裕度、以及顶层接缝的裕度。"""
    blocks = spec['blocks']
    per_block = {}
    for a in blocks:
        best = None
        for b in blocks:
            if b is a:
                continue
            if abs((b['pos'][2] + b['dims'][2] / 2) - (a['pos'][2] - a['dims'][2] / 2)) > 1e-4:
                continue
            m = margin_2d((a['pos'][0], a['pos'][1]), (b['pos'][0], b['pos'][1]),
                          b['dims'][:2], b['yaw'])
            if best is None or m > best:
                best = m
        if best is not None:
            per_block[a['id']] = best
    if not per_block:
        return None, None
    allm = float(min(per_block.values()))
    top = None
    if top_id is not None and top_id in per_block:
        top = per_block[top_id]
    elif blocks:
        last = blocks[-1]['id']
        top = per_block.get(last)
    return allm, (float(top) if top is not None else None)


# ------------------------------------------------------------------ 候选生成
def make_candidates(spec, seed):
    top = spec['blocks'][-1]
    hw, hd = top['dims'][0] / 2.0, top['dims'][1] / 2.0
    z = top['pos'][2] + top['dims'][2] / 2.0
    out = []
    for k, (dx, dy, u) in enumerate(candidates()):
        sp = copy.deepcopy(spec)
        nb = dict(id=f'b{spec["layers"]:02d}_0', dims=list(top['dims']),
                  pos=[top['pos'][0] + dx * u * hw, top['pos'][1] + dy * u * hd,
                       z + top['dims'][2] / 2.0],
                  yaw=top['yaw'], layer=spec['layers'])
        sp['blocks'] = list(spec['blocks']) + [nb]
        sp['layers'] = spec['layers'] + 1
        sp['kick'] = [[0.0] * 6]                  # 不加初始扰动
        sp['valid'] = bool(validate_spec(sp))
        sp['base_seed'] = int(seed)
        sp['cand'] = dict(k=k, u=u, dx=float(dx), dy=float(dy))
        out.append(sp)
    return out


# ------------------------------------------------------------------ 仿真
def simulate(spec, substeps, branches):
    """跑一次（或多次）仿真，返回标签字典。"""
    labs = []
    qpos3 = None
    for _ in range(max(1, branches)):
        qpos, _qvel, _mass = rollout(spec, substeps=substeps)
        lab = label_trajectory(qpos, spec)
        i3 = int(min(len(qpos) - 1, 3.0 * 60))
        p0 = qpos[0, :, :3]
        lab['max_disp_3s_m'] = float(np.linalg.norm(qpos[i3, :, :3] - p0, axis=-1).max())
        labs.append(lab)
        qpos3 = qpos
    lab = labs[0]
    return dict(collapse_by_6s=int(lab['collapse_by_6s']),
                collapse_start_s=lab['collapse_start_s'],
                max_displacement_m=float(lab['max_displacement_m']),
                max_disp_3s_m=float(lab['max_disp_3s_m']),
                motion_stopped_by_6s=bool(lab['motion_stopped_by_6s']),
                rejected=lab['rejected'],
                branch_agree=bool(all(x['collapse_by_6s'] == lab['collapse_by_6s']
                                      for x in labs)))


def run_base(job):
    seed, spec, substeps, branches = job
    a = time.perf_counter()
    lab = simulate(spec, substeps, branches)
    ma, mt = support_margins(spec)
    lab.update(seed=seed, margin_all=ma, margin_top=mt, layers=spec['layers'],
               n_blocks=len(spec['blocks']), tier=spec.get('tier'),
               material=spec.get('material'), sim_s=time.perf_counter() - a)
    return lab


def run_cand(job):
    tid, k, spec, substeps, branches = job
    if not spec['valid']:
        return dict(tid=tid, k=k, invalid=True, cand=spec['cand'])
    a = time.perf_counter()
    lab = simulate(spec, substeps, branches)
    ma, mt = support_margins(spec, top_id=spec['blocks'][-1]['id'])
    lab.update(tid=tid, k=k, invalid=False, cand=spec['cand'],
               n_blocks=len(spec['blocks']), margin_all=ma, margin_top=mt,
               sim_s=time.perf_counter() - a, substeps=substeps)
    return lab


def auc(score, label):
    """score 越大越危险。"""
    pos, neg = score[label == 1], score[label == 0]
    if len(pos) == 0 or len(neg) == 0:
        return None, int(len(pos)), int(len(neg))
    cmp = (pos[:, None] > neg[None, :]).astype(float) + \
          0.5 * (pos[:, None] == neg[None, :]).astype(float)
    return float(cmp.mean()), int(len(pos)), int(len(neg))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='../data/decision_bench')
    ap.add_argument('--towers', type=int, default=40, help='要凑够多少个"有区分度"的塔')
    ap.add_argument('--workers', type=int, default=6)
    ap.add_argument('--substeps', type=int, default=8)
    ap.add_argument('--branches', type=int, default=1)
    ap.add_argument('--seed0', type=int, default=900000)
    ap.add_argument('--layers_lo', type=int, default=3)
    ap.add_argument('--layers_hi', type=int, default=5)
    ap.add_argument('--base_pool', type=int, default=6,
                    help='先批量生成多少个 base 候选（最终塔数不足时会自动再补一批）')
    args = ap.parse_args()
    os.makedirs(os.path.join(args.out, 'samples'), exist_ok=True)

    def next_bases(n, seed):
        """扫 seed 收 n 个层数合法的 base。"""
        out = []
        while len(out) < n:
            sp = sample_spec(seed)
            if sp['valid'] and args.layers_lo <= sp['layers'] <= args.layers_hi:
                out.append((seed, sp))
            seed += 1
            if seed - args.seed0 > 500000:
                break
        return out, seed

    t_start = time.perf_counter()
    accepted, seed = [], args.seed0
    stats = dict(base_tried=0, base_unstable=0, base_rejected=0,
                 tower_no_signal=0, cand_invalid=0)
    round_no = 0
    while len(accepted) < args.towers:
        round_no += 1
        bases, seed = next_bases(args.base_pool * 2, seed)
        if not bases:
            break
        # ① base 自身是否站得住
        with Pool(args.workers) as pool:
            blabs = pool.map(run_base, [(sd, sp, args.substeps, args.branches)
                                        for sd, sp in bases], chunksize=2)
        stable = []
        for (sd, sp), b in zip(bases, blabs):
            stats['base_tried'] += 1
            if b['rejected']:
                stats['base_rejected'] += 1
            elif b['collapse_by_6s'] == 1:
                stats['base_unstable'] += 1
            else:
                stable.append((sd, sp, b))
        print(f'  第 {round_no} 轮：base {len(bases)} 个 → 站得住 {len(stable)} 个')

        # ② 站得住的塔上生成候选
        tid0 = len(accepted)
        jobs = []
        for i, (sd, sp, b) in enumerate(stable):
            for sp2 in make_candidates(sp, sd):
                jobs.append((tid0 + i, sp2['cand']['k'], sp2, args.substeps, args.branches))
        if not jobs:
            continue
        with Pool(args.workers) as pool:
            clabs = pool.map(run_cand, jobs, chunksize=4)

        for i, (sd, sp, b) in enumerate(stable):
            tid = tid0 + i
            rows = [r for r in clabs if r['tid'] == tid]
            stats['cand_invalid'] += sum(1 for r in rows if r['invalid'])
            ok = [r for r in rows if not r['invalid'] and not r['rejected']]
            if len(ok) < 4 or len({r['collapse_by_6s'] for r in ok}) < 2:
                stats['tower_no_signal'] += 1
                continue
            accepted.append(dict(tid=len(accepted), seed=sd, base=b, spec=sp, rows=ok))

    if not accepted:
        raise SystemExit('没凑够有区分度的塔，试调 --layers_lo/--layers_hi 或换 --seed0')

    # ③ 重新编号、落盘
    os.makedirs(os.path.join(args.out, 'samples'), exist_ok=True)
    index = []
    for t in accepted:
        d = os.path.join(args.out, 'samples', f't{t["tid"]:03d}')
        os.makedirs(d, exist_ok=True)
        with open(os.path.join(d, 'base.json'), 'w', encoding='utf-8') as f:
            json.dump(dict(seed=t['seed'], spec=t['spec'], label=t['base']),
                      f, ensure_ascii=False)
        for sp2 in make_candidates(t['spec'], t['seed']):
            k = sp2['cand']['k']
            with open(os.path.join(d, f'cand_{k}.json'), 'w', encoding='utf-8') as f:
                json.dump(sp2, f, ensure_ascii=False)
        for r in t['rows']:
            r = dict(r, tid=t['tid'], base_seed=t['seed'], base_layers=t['spec']['layers'],
                     tier=t['base'].get('tier'), material=t['base'].get('material'))
            index.append(r)
    with open(os.path.join(args.out, 'index.jsonl'), 'w', encoding='utf-8') as f:
        for r in index:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')

    # ④ 汇总 + 基准有效性检查
    y = np.array([r['collapse_by_6s'] for r in index])
    u = np.array([r['cand']['u'] for r in index])
    mt = np.array([-9.9 if r['margin_top'] is None else r['margin_top'] for r in index])
    ma = np.array([-9.9 if r['margin_all'] is None else r['margin_all'] for r in index])
    by_u = {f'{v:.2f}': dict(n=int((u == v).sum()), collapse=float(y[u == v].mean()))
            for v in sorted(set(u.tolist()))}
    a_top = auc(-mt, y)
    a_all = auc(-ma, y)
    # 有效性检查：偏移最大的那档必须明显更危险（u=0 与 u=0.55 之间不必单调）
    u_keys = sorted(by_u)
    u90_worst = (by_u[u_keys[-1]]['collapse'] > by_u[u_keys[0]]['collapse']
                 and by_u[u_keys[-1]]['collapse'] > by_u[u_keys[1]]['collapse'])
    summary = dict(
        towers=len(accepted), candidates=len(index),
        collapse_rate=float(y.mean()), by_u=by_u,
        u90_worst=bool(u90_worst),
        baseline_com_margin_top=dict(auc=a_top[0], n_pos=a_top[1], n_pos_label='会倒',
                                     n_neg=a_top[2]),
        baseline_com_margin_all=dict(auc=a_all[0], n_pos=a_all[1]),
        per_tower=[dict(tid=t['tid'], layers=t['spec']['layers'],
                        tier=t['base'].get('tier'),
                        n=len(t['rows']),
                        collapse=int(sum(r['collapse_by_6s'] for r in t['rows'])))
                   for t in accepted],
        branch_agree_rate=float(np.mean([r['branch_agree'] for r in index])),
        stats=stats, substeps=args.substeps, branches=args.branches,
        layers_range=[args.layers_lo, args.layers_hi],
        wall_s=round(time.perf_counter() - t_start, 1),
        note=('新块不加初始扰动；base 塔单独仿真且要求自己站得住；'
              '每塔要求候选里同时出现"倒/不倒"两种标签；'
              '标签判据与训练数据一致（旋转>30° 或 位移>0.5×最短边，持续 0.1 s）'),
    )
    with open(os.path.join(args.out, 'summary.json'), 'w', encoding='utf-8') as f:
        json.dump(summary, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != 'per_tower'},
                     ensure_ascii=False, indent=1))
    print(f'\n写出 {os.path.abspath(args.out)}')


if __name__ == '__main__':
    main()
