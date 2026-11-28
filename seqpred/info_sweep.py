"""观测窗扫描（信息量 vs 误差）：把多个观测窗长度的结果放在一起比。

关键：不同观测窗的可预测"提前量"上限不同（3 s 窗口下，1.5 s 观测最多只能提前 1.5 s），
所以必须**按相同提前量**比，否则比的其实是"提前量变短"而不是"信息变多"。

用法：
    python info_sweep.py --runs bt_k4_mean:0.25:floor_k4 bt_k7_mean:0.5:... \
        --out ../runs/info_sweep.png --lead 1.5
"""
import argparse
import json
import os

import numpy as np

RUNS_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'runs')


def load(run):
    with open(os.path.join(RUNS_ROOT, run, 'eval_test.json'), encoding='utf-8') as f:
        return json.load(f)


def floor_of(name):
    with open(os.path.join(RUNS_ROOT, name if name.endswith('.json') else name + '.json'),
              encoding='utf-8') as f:
        return json.load(f)


def at(times, curve, target):
    t = np.asarray(times)
    i = int(np.argmin(np.abs(t - target)))
    return float(curve[i]), float(t[i])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', nargs='+', required=True,
                    help='格式 name:观测秒数:地板文件（省略 .json）')
    ap.add_argument('--lead', type=float, default=1.5, help='统一提前量（秒）')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei',
                                              'Noto Sans CJK SC', 'DejaVu Sans']
    matplotlib.rcParams['axes.unicode_minus'] = False

    rows, curves = [], []
    for spec in args.runs:
        parts = spec.split(':')
        run, obs_s = parts[0], float(parts[1])
        floor_name = parts[2] if len(parts) > 2 else ''
        ev = load(run)
        b = ev['results']['BlockTransformer']
        t_obs = obs_s - 1.0 / 12.0                      # 参考帧时刻
        v, tt = at(b['times'], b['pos_collapse'], t_obs + args.lead)
        r, _ = at(b['times'], b['rot_collapse'], t_obs + args.lead)
        v3 = float(b['pos_collapse'][-1])
        r3 = float(b['rot_collapse'][-1])
        p3 = float(ev['results']['persistence_last']['pos_collapse'][-1])
        s_lead = s3 = float('nan')
        if floor_name:
            fl = floor_of(floor_name)
            s_lead, _ = at(fl['times'], fl['pos_collapse'], t_obs + args.lead)
            s3 = float(fl['pos_collapse'][-1])
        rows.append(dict(run=run, obs=obs_s, ref=t_obs, t=t_obs + args.lead,
                         pos_lead=v, rot_lead=r, pos3=v3, rot3=r3,
                         persistence3=p3, s_lead=s_lead, s3=s3))
        curves.append((obs_s, b['times'], b['pos_collapse'], t_obs))

    print(f'统一提前量 {args.lead} s：')
    print(f'{"观测窗":>8} {"参考":>6} {"读取时刻":>8} {"位置误差":>9} {"旋转":>7} '
          f'{"敏感性s":>9} {"3.0s位置":>9} {"3.0s敏感性":>10}')
    for r in rows:
        print(f'{r["obs"]:8.2f} {r["ref"]:6.2f} {r["t"]:8.2f} {r["pos_lead"]:9.4f} '
              f'{r["rot_lead"]:7.2f} {r["s_lead"]:9.4f} {r["pos3"]:9.4f} {r["s3"]:10.4f}')

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    obs = [r['obs'] for r in rows]
    ax[0].plot(obs, [r['pos_lead'] for r in rows], 'o-', label=f'模型（提前 {args.lead} s）')
    if all(not np.isnan(r['s_lead']) for r in rows):
        ax[0].plot(obs, [r['s_lead'] for r in rows], 's--', color='tab:red',
                   label='敏感性尺度 s')
    ax[0].set_xlabel('观测窗长度 (s)')
    ax[0].set_ylabel('仅倒塌子集的位置误差（÷块最短边）')
    ax[0].set_title(f'信息量 vs 误差（统一提前量 {args.lead} s）')
    ax[0].grid(alpha=0.3)
    ax[0].legend(fontsize=9)

    for obs_s, times, curve, t_obs in curves:
        lead = np.asarray(times) - t_obs
        ax[1].plot(lead, curve, label=f'观测 {obs_s:.2f} s')
    ax[1].set_xlabel('提前量（秒，从观测窗最后一帧算起）')
    ax[1].set_ylabel('仅倒塌子集的位置误差')
    ax[1].set_title('不同观测窗的误差-提前量曲线')
    ax[1].grid(alpha=0.3)
    ax[1].legend(fontsize=9)
    ax[1].set_xlim(0, None)
    fig.tight_layout()
    fig.savefig(args.out, dpi=140)
    plt.close(fig)
    print('saved', args.out)

    with open(os.path.splitext(args.out)[0] + '.json', 'w', encoding='utf-8') as f:
        json.dump(dict(lead=args.lead, rows=rows), f, ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
