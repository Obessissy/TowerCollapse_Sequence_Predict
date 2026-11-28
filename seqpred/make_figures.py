"""make_figures.py -- 生成报告用的六张关键图（PNG，150 dpi，中文标注）。

每张图的数据来源都写在函数注释里；数字与 `STATUS_小组讨论_20261124.md` 一致。
输出到 ../figs/。

    python make_figures.py
"""
import json
import pathlib

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = pathlib.Path(__file__).resolve().parent.parent      # work/
RUNS = ROOT / 'runs'
OUT = ROOT / 'figs'
OUT.mkdir(exist_ok=True)

# 中文字体：Windows 上 SimHei / 微软雅黑 至少有一个
for cand in ('Microsoft YaHei', 'SimHei', 'SimSun', 'DejaVu Sans'):
    if any(cand.lower() in f.name.lower() for f in font_manager.fontManager.ttflist):
        plt.rcParams['font.sans-serif'] = [cand]
        break
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 11
plt.rcParams['figure.dpi'] = 150


def _ev(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def fig1_ladder():
    """主线阶梯：从真值到纯视觉，误差逐步上升。数字见 STATUS §2/§3。"""
    labels = ['真实状态\n(上界)', 'oracle 掩模\n+ 外观头', '检测+外观头\n+ 针对性重训',
              '检测+外观头\n(旧模型)', '检测+纯 yaw\n几何', 'persistence']
    vals = [0.1183, 0.1434, 0.1517, 0.1702, 0.2700, 0.4575]
    colors = ['#2f6f4f', '#4a8f6a', '#c8862a', '#d9a44a', '#b45f5f', '#8a8a8a']
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    bars = ax.bar(range(len(vals)), vals, color=colors)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f'{v:.4f}',
                ha='center', fontsize=9)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel('3 秒位移误差（除以块最短边）')
    ax.set_ylim(0, 0.52)
    ax.grid(axis='y', alpha=0.3)
    ax.set_title('端到端误差阶梯：去掉掩模 oracle 只增加 28%', fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / 'fig1_ladder.png')
    plt.close(fig)


def fig2_curve():
    """误差随预测时间增长：真值输入与视觉输入，以及 6 秒模型。"""
    gt = _ev(RUNS / 'perc_mix_s0' / 'best_eval.json')['test']['err_pos_curve']
    per = _ev(RUNS / 'p7emp_s0' / 'best_eval.json')['test']['err_pos_curve']
    t = 1.08 + 0.08 * np.arange(len(gt))
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.plot(t, gt, '-o', ms=3, label='真实状态输入')
    ax.plot(t, per[:len(t)], '-s', ms=3, label='纯视觉输入')
    ax.set_xlabel('预测时刻（秒）')
    ax.set_ylabel('位移误差（除以块最短边）')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=9)
    ax.set_title('误差在 2 秒后趋于饱和，视觉输入只抬高约 30%', fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / 'fig2_curve.png')
    plt.close(fig)


def fig3_blocks():
    """误差 vs 块数，按稳定/倒塌拆开（3 种子均值）。
    数据：runs/eval_nb_tall3_s{0,1,2}.json，由 merge_nb.py 汇总。"""
    runs = [_ev(RUNS / f'eval_nb_tall3_s{i}.json') for i in (0, 1, 2)]
    buckets = {}
    for r in runs:
        for nb, d in r['by_nblocks'].items():
            b = buckets.setdefault(int(nb), {'stable': [], 'collapse': [], 'n': []})
            b['n'].append(d['n'])
            for k, kk in (('err_stable', 'stable'), ('err_collapse', 'collapse')):
                v = d.get(k)
                if v is not None and v == v:
                    b[kk].append(v)
    nbs = [k for k in sorted(buckets) if np.mean(buckets[k]['n']) >= 6]
    st = [np.mean(buckets[k]['stable']) if buckets[k]['stable'] else np.nan for k in nbs]
    co = [np.mean(buckets[k]['collapse']) if buckets[k]['collapse'] else np.nan for k in nbs]
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    ax.plot(nbs, st, '-o', ms=4, label='稳定塔')
    ax.plot(nbs, co, '-s', ms=4, label='倒塌塔')
    # 样本量很小的档位必须标出来，否则稳定塔在 17 块的跳起会被误读成趋势
    small = [k for k in nbs if np.mean(buckets[k]['n']) < 12]
    for k in small:
        i = nbs.index(k)
        if st[i] == st[i]:
            ax.annotate(f'n≈{int(np.mean(buckets[k]["n"]))}',
                        (k, st[i]), textcoords='offset points', xytext=(0, 8),
                        fontsize=7, ha='center', color='#b45f5f')
    ax.set_yscale('log')
    ax.set_xlabel('块数')
    ax.set_ylabel('位移误差（对数刻度）')
    ax.grid(alpha=0.3, which='both')
    ax.legend(fontsize=9)
    ax.set_title('稳定塔误差与块数无关，倒塌塔误差随规模上升', fontsize=11)
    ax.text(0.02, 0.03, '红色标注为样本量不足十二的档位，其点位不稳定',
            transform=ax.transAxes, fontsize=7, color='#b45f5f')
    fig.tight_layout()
    fig.savefig(OUT / 'fig3_blocks.png')
    plt.close(fig)


def fig4_scaling():
    """数据幂律。三点：5944/10920/20839 → 0.4672/0.4421/0.4141。"""
    N = np.array([5944, 10920, 20839], float)
    E = np.array([0.4672, 0.4421, 0.4141])
    a, b = np.polyfit(np.log(N), np.log(E), 1)
    xs = np.logspace(np.log10(5000), np.log10(3e5), 50)
    fig, ax = plt.subplots(figsize=(6.2, 3.6))
    ax.plot(N, E, 'o', ms=6, label='实测')
    ax.plot(xs, np.exp(b) * xs ** a, '--', lw=1,
            label=f'拟合：误差 ∝ N^({a:.3f})')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('训练样本数')
    ax.set_ylabel('位移误差')
    ax.grid(alpha=0.3, which='both')
    ax.legend(fontsize=9)
    ax.set_title('误差服从 N 的 −0.096 次幂：数据有效但收益缓慢', fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / 'fig4_scaling.png')
    plt.close(fig)


def fig5_sensitivity():
    """观测窗结束后扰动顶层块 1 mm，未来的发散度随时间增长。"""
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    for tag, name, ls in (('sens_short_top1mm', '短塔（3–6 层）', '-'),
                          ('sens_tall_top1mm', '高塔（7–28 块）', '--')):
        p = RUNS / f'{tag}.json'
        if not p.exists():
            continue
        d = json.load(open(p, encoding='utf-8'))
        c = np.array(d['curve'])
        t = np.arange(len(c)) / 12.0
        ax.plot(t, c, ls, label=name)
    ax.axvspan(1.08, 3.0, color='0.85', alpha=0.6, label='我们的预测窗')
    ax.set_xlabel('时间（秒）')
    ax.set_ylabel('两个未来的发散度（除以块最短边）')
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    ax.set_title('内禀不确定性：短塔 0.005，高塔 0.16', fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / 'fig5_sensitivity.png')
    plt.close(fig)


def fig6_mechanisms():
    """七条改进机制相对基线的变化（负值 = 更好）。"""
    names = ['数据 3.5×', '低维倒塌模式', '接触图监督', '容量 5.8×(正则)',
             '目标函数重加权', '结构损失+终态锚点', '容量 5.8×(无正则)']
    rel = [-11.0, 0.0, 1.4, 1.8, 2.1, 3.9, 4.3]
    colors = ['#2f6f4f' if v < -0.5 else ('#8a8a8a' if abs(v) < 0.5 else '#b45f5f')
              for v in rel]
    fig, ax = plt.subplots(figsize=(7.2, 3.4))
    bars = ax.barh(range(len(rel)), rel, color=colors)
    for b, v in zip(bars, rel):
        ax.text(v + (0.3 if v >= 0 else -0.3), b.get_y() + b.get_height() / 2,
                f'{v:+.1f}%', va='center',
                ha='left' if v >= 0 else 'right', fontsize=9)
    ax.axvline(0, color='k', lw=0.8)
    ax.set_yticks(range(len(rel)))
    ax.set_yticklabels(names, fontsize=9)
    ax.set_xlim(-14, 7)
    ax.set_xlabel('相对基线的误差变化（负值表示改善）')
    ax.grid(axis='x', alpha=0.3)
    ax.set_title('七条改进机制：仅数据有效，其余持平或退化', fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / 'fig6_mechanisms.png')
    plt.close(fig)


def main():
    for f in (fig1_ladder, fig2_curve, fig3_blocks, fig4_scaling,
              fig5_sensitivity, fig6_mechanisms):
        try:
            f()
            print(f'[ok] {f.__name__} -> {OUT / (f.__name__.replace("fig", "fig").split("_")[0] + ".png")}')
        except Exception as e:
            print(f'[fail] {f.__name__}: {type(e).__name__}: {e}')
    print('\n生成的文件:')
    for p in sorted(OUT.glob('*.png')):
        print(f'  {p.name}  {p.stat().st_size / 1024:.0f} KB')


if __name__ == '__main__':
    main()
