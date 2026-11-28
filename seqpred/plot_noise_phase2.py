"""Phase 2 图：把"干净数据训练"和"σ=0.05 噪声下重训"的模型画在一起。

三格：
  A. 位置噪声扫描，干净训练（实线）vs 噪声下重训（虚线）—— 重训后曲线是平的
  B. σ=0.05 处 2×2 因子设计（attn/gnn × 16/24 维结构特征）+ 块间独立
  C. 朝向噪声扫描 —— 只做过位置增强的模型**没有**获得抗旋转噪声能力（无免费午餐）

用法：
    python plot_noise_phase2.py --json ../runs/noise_phase2/noise_sweep.json
"""
import argparse
import json
import os


COLORS = dict(a16='#7f7f7f', a24='#1f77b4', g16='#17becf', g24='#2ca02c',
              i16='#d62728')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--json', default='../runs/noise_phase2/noise_sweep.json')
    ap.add_argument('--out', default='../runs/noise_phase2/noise_phase2.png')
    args = ap.parse_args()

    with open(args.json, encoding='utf-8') as f:
        d = json.load(f)
    sw = d['sweeps']
    pos, oro, rot = sw['pos'], sw['pos_oracle'], sw['rot']

    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei',
                                       'Noto Sans CJK SC', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    fig, ax = plt.subplots(1, 3, figsize=(16.5, 4.7))
    x = pos['values']

    # ---------------- A
    pairs = [(('attn16', 'nz_a16'), 'attn / 无结构特征', COLORS['a16']),
             (('attn24', 'nz_a24'), 'attn / +结构特征', COLORS['a24']),
             (('gnn24', 'nz_g24'), 'gnn / +结构特征', COLORS['g24']),
             (('indep16', 'nz_i16'), '块间独立', COLORS['i16'])]
    for (c, n), lab, col in pairs:
        ax[0].plot(x, [s['pos_collapse_last'] for s in pos['models'][c]],
                   marker='o', ms=4, color=col, label=f'{lab}（干净训练）')
        ax[0].plot(x, [s['pos_collapse_last'] for s in pos['models'][n]],
                   marker='s', ms=4, ls='--', color=col,
                   label=f'{lab}（噪声下重训）')
    ax[0].axhline(pos['models']['persistence_last'][0]['pos_collapse_last'],
                  ls=':', color='k', lw=1, label='persistence')
    ax[0].set_xlabel('位置噪声 σ（×块最短边）')
    ax[0].set_ylabel('pos error @ 3.0 s（仅倒塌）')
    ax[0].set_title('A. 同样的噪声下重训，曲线几乎是平的\n'
                    '（σ=0.2 退化：4.9–7.0× → 1.3–1.4×）', fontsize=10)
    ax[0].grid(alpha=0.3)
    ax[0].legend(fontsize=6.4, ncol=1)

    # ---------------- B：2×2 + 独立
    j = pos['values'].index(0.05)
    groups = [('干净训练', ['attn16', 'attn24', 'gnn24', 'indep16'],
               ['#7f7f7f', '#1f77b4', '#2ca02c', '#d62728']),
              ('σ=0.05 噪声下重训', ['nz_a16', 'nz_a24', 'nz_g16',
                                     'nz_g24', 'nz_i16'],
               ['#7f7f7f', '#1f77b4', '#17becf', '#2ca02c', '#d62728'])]
    ticks, ticklab = [], []
    k = 0
    for gname, names, cols in groups:
        for nm, col in zip(names, cols):
            y = pos['models'][nm][j]['pos_collapse_last']
            e = pos['models'][nm][j]['pos_collapse_last_std']
            ax[1].bar(k, y, 0.75, yerr=e, capsize=2, color=col, alpha=0.9)
            ax[1].text(k, y + 0.012, f'{y:.3f}', ha='center', fontsize=7.5)
            ticks.append(k)
            ticklab.append(nm)
            k += 1
        k += 0.6
    ax[1].axhline(pos['models']['persistence_last'][j]['pos_collapse_last'],
                  ls=':', color='k', lw=1)
    ax[1].set_xticks(ticks)
    ax[1].set_xticklabels(ticklab, rotation=30, ha='right', fontsize=8)
    ax[1].set_ylabel('pos error @ 3.0 s（σ=0.05，仅倒塌）')
    ax[1].set_title('B. 噪声下重训后，2×2 因子设计的差距只剩 ±3%\n'
                    '（重训本身带来 −41%~−55%，远超架构差别）', fontsize=10)
    ax[1].grid(alpha=0.3, axis='y')

    # ---------------- C
    t = rot['values']
    for c, n, lab, col in [('attn16', 'nz_a16', 'attn16（干净训练 / 噪声重训）', COLORS['a16']),
                           ('attn24', 'nz_a24', 'attn24（干净训练 / 噪声重训）', COLORS['a24']),
                           ('gnn24', 'nz_g24', 'gnn24（干净训练 / 噪声重训）', COLORS['g24'])]:
        ax[2].plot(t, [s['pos_collapse_last'] for s in rot['models'][c]],
                   marker='o', ms=4, color=col, label=lab)
        ax[2].plot(t, [s['pos_collapse_last'] for s in rot['models'][n]],
                   marker='s', ms=4, ls='--', color=col)
    ax[2].set_xlabel('朝向噪声 σ（度）')
    ax[2].set_ylabel('pos error @ 3.0 s')
    ax[2].set_title('C. 只做过位置增强的模型不获得抗旋转噪声能力\n'
                    '（实线=干净训练，虚线=σ=0.05 位置噪声下重训，两条几乎重合）', fontsize=10)
    ax[2].grid(alpha=0.3)
    ax[2].legend(fontsize=7.5)

    fig.suptitle('Phase 2：把训练分布也弄脏之后，"几何先验在噪声下变必需"消失了——'
                 '抗噪来自训练增强，不来自架构', fontsize=11.5)
    fig.tight_layout()
    fig.savefig(args.out, dpi=150)
    print(f'saved {os.path.abspath(args.out)}')


if __name__ == '__main__':
    main()
