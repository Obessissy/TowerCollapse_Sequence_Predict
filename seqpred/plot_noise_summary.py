"""把 runs/noise/noise_sweep.json 画成报告用的一张总图（三格）：

  A. 各种噪声下"架构排序反转"：干净 vs σ=0.02 / 0.05 / 0.20 的柱子，带 persistence 参考线
  B. 机制拆解：位置噪声 vs（位置噪声 + 干净速度），后者几乎不掉 —— 伤害来自差分放大
  C. 时间相关性：白噪声 σ=0.05 和慢漂移 ρ=0.99 的对比 —— 幅度一样、伤害消失

用法：
    python plot_noise_summary.py --run ../runs/noise --out ../runs/noise/noise_summary.png
"""
import argparse
import json
import os

import numpy as np


def pick(series, x, key='pos_collapse_last'):
    return series[x][key], series[x].get(key + '_std', 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default='../runs/noise')
    ap.add_argument('--out', default='../runs/noise/noise_summary.png')
    args = ap.parse_args()

    with open(os.path.join(args.run, 'noise_sweep.json'), encoding='utf-8') as f:
        d = json.load(f)
    sw = d['sweeps']

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei',
                                       'Noto Sans CJK SC', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    pos = sw['pos']
    vals = pos['values']
    models = ['attn16', 'attn24', 'gnn24', 'indep16']
    colors = dict(attn16='#888888', attn24='#1f77b4', gnn24='#2ca02c',
                  indep16='#d62728')
    labels = dict(attn16='attn16（无先验）', attn24='attn24（+结构特征）',
                  gnn24='gnn24（+接触图）', indep16='indep16（块间独立）')

    fig, ax = plt.subplots(1, 3, figsize=(16.5, 4.6))

    # ---------------- A. 排序反转
    show = [i for i, v in enumerate(vals) if v in (0.0, 0.02, 0.05, 0.20)]
    width = 0.8 / len(models)
    for k, m in enumerate(models):
        xs, ys, es = [], [], []
        for j, i in enumerate(show):
            y, e = pick(pos['models'][m], i)
            xs.append(j + k * width - 0.4 + width / 2)
            ys.append(y)
            es.append(e)
        ax[0].bar(xs, ys, width, yerr=es, capsize=2, label=labels[m],
                  color=colors[m], alpha=0.9)
    ax[0].axhline(pick(pos['models']['persistence_last'], 0)[0], ls='--',
                  color='k', lw=1, label='persistence（冻结在 1.0 s）')
    ax[0].set_xticks(range(len(show)))
    ax[0].set_xticklabels([f'σ={vals[i]:g}' if vals[i] else '干净' for i in show])
    ax[0].set_ylabel('pos error @ 3.0 s（仅倒塌，÷块最短边）')
    ax[0].set_title('A. 位置噪声下架构排序反转\n（干净时 attn16 最好，噪声下 gnn/独立 反超）',
                    fontsize=10)
    ax[0].legend(fontsize=7.5)
    ax[0].grid(alpha=0.3, axis='y')

    # ---------------- B. 机制：差分放大
    for m in models:
        y1 = [pick(pos['models'][m], i)[0] for i in range(len(vals))]
        y2 = ([pick(sw['pos_oracle']['models'][m], i)[0]
               for i in range(len(vals))] if 'pos_oracle' in sw else None)
        ax[1].plot(vals, y1, marker='o', ms=4, color=colors[m],
                   label=f'{m}（真实管线：速度=差分）')
        if y2:
            ax[1].plot(vals, y2, marker='s', ms=3.5, ls=':', color=colors[m],
                       label=f'{m}（速度保持干净）')
    ax[1].axhline(pick(pos['models']['persistence_last'], 0)[0], ls='--', color='k', lw=1)
    ax[1].set_xlabel('位置噪声 σ（×块最短边）')
    ax[1].set_ylabel('pos error @ 3.0 s')
    ax[1].set_title('B. 伤害来自"白噪声被有限差分放大"\n（速度干净时退化 7.0× → 1.7×）',
                    fontsize=10)
    ax[1].grid(alpha=0.3)
    ax[1].legend(fontsize=6.5, ncol=1)

    # ---------------- C. 时间相关性
    if 'drift' in sw:
        dr = sw['drift']
        rho = dr['values']
        for k, m in enumerate(models):
            w = 0.8 / len(models)
            xs, ys = [], []
            for j, i in enumerate(range(len(rho))):
                y, _ = pick(dr['models'][m], i)
                xs.append(j + k * w - 0.4 + w / 2)
                ys.append(y)
            ax[2].bar(xs, ys, w, label=labels[m], color=colors[m], alpha=0.9)
        ax[2].set_xticks(range(len(rho)))
        ax[2].set_xticklabels([f'ρ={r:g}' for r in rho])
        ax[2].set_ylabel('pos error @ 3.0 s')
        ax[2].set_title('C. 位置噪声 σ=0.05，只改时间相关性\n'
                        '（ρ=0.99 幅度不变，伤害基本消失）', fontsize=10)
        ax[2].legend(fontsize=7.5)
        ax[2].grid(alpha=0.3, axis='y')

    fig.suptitle('感知噪声实验总览：几何先验在状态估不准时"看起来"变有用，'
                 '但机制是补速度通道，而滤波比先验更有效', fontsize=11.5)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f'saved {os.path.abspath(args.out)}')


if __name__ == '__main__':
    main()
