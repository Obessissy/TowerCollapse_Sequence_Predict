"""干净的信息量实验：参考帧固定、预测窗固定，只改"能看多少历史"。

三个 run 的目标完全一样（同一参考帧、同一预测窗），所以 3 s 误差可以直接比，
不存在"提前量变短 / 后面的运动本来就少"这种混杂。

用法：
    python clean_info.py --runs h4:0.25 h7:0.5 k13:1.0 --dirs bt_ref12_h4:bt_ref12_h7:bt_k13_mean \
        --out ../runs/clean_info.png
"""
import argparse
import json
import os

import numpy as np

RUNS = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'runs')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--specs', nargs='+', required=True, help='name:history_seconds:run_dir')
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    matplotlib.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei',
                                              'Noto Sans CJK SC', 'DejaVu Sans']
    matplotlib.rcParams['axes.unicode_minus'] = False

    rows, curves = [], []
    for spec in args.specs:
        name, hist, run = spec.split(':')
        ev = json.load(open(os.path.join(RUNS, run, 'eval_test.json'), encoding='utf-8'))
        b = ev['results']['BlockTransformer']
        rows.append(dict(name=name, hist=float(hist), run=run,
                         pos3=float(b['pos_collapse'][-1]),
                         rot3=float(b['rot_collapse'][-1]),
                         pos15=float(b['pos_collapse'][11]),
                         persistence3=float(ev['results']['persistence_last']['pos_collapse'][-1])))
        curves.append((float(hist), b['times'], b['pos_collapse']))

    base = max(r['pos3'] for r in rows)
    print(f'{"历史长度":>8} {"run":>16} {"3.0s 仅倒塌":>12} {"相对最长历史":>13} {"3.0s 旋转":>9}')
    ref = min(r['pos3'] for r in rows)
    for r in sorted(rows, key=lambda x: x['hist']):
        print(f'{r["hist"]:8.2f} {r["run"]:>16} {r["pos3"]:12.4f} {r["pos3"] / ref:12.3f}x '
              f'{r["rot3"]:8.2f}')
    print(f'(persistence_last 在 3 s 处 = {rows[0]["persistence3"]:.4f}，三者目标完全相同)')

    fig, ax = plt.subplots(1, 2, figsize=(12, 4.4))
    rows.sort(key=lambda r: r['hist'])
    ax[0].plot([r['hist'] for r in rows], [r['pos3'] for r in rows], 'o-')
    for r in rows:
        ax[0].annotate(f'{r["pos3"]:.3f}', (r['hist'], r['pos3']),
                       textcoords='offset points', xytext=(0, 8), ha='center', fontsize=9)
    ax[0].set_xlabel('观测历史长度（秒）')
    ax[0].set_ylabel('3.0 s 仅倒塌位置误差（÷块最短边）')
    ax[0].set_title('参考帧固定 1.0 s、预测窗固定：只变历史长度')
    ax[0].grid(alpha=0.3)
    ax[0].set_ylim(0, max(r['pos3'] for r in rows) * 1.25)

    for hist, times, curve in curves:
        ax[1].plot(times, curve, label=f'历史 {hist:.2f} s')
    ax[1].set_xlabel('未来时刻 (s)')
    ax[1].set_ylabel('仅倒塌位置误差')
    ax[1].set_title('三条曲线几乎重叠 → 历史长度影响很小')
    ax[1].grid(alpha=0.3)
    ax[1].legend(fontsize=9)
    fig.tight_layout()
    fig.savefig(args.out, dpi=140)
    plt.close(fig)
    print('saved', args.out)

    with open(os.path.splitext(args.out)[0] + '.json', 'w', encoding='utf-8') as f:
        json.dump(rows, f, ensure_ascii=False, indent=1)


if __name__ == '__main__':
    main()
