"""make_paper_figures.py -- 报告用图（无内嵌标题，供 LaTeX caption 说明）。

与 seqpred/make_figures.py 用同一批数据源，只是去掉图内标题、放大字号、统一风格，
输出到 report/figures/。数据源：
  fig1  STATUS 手工数字（与正文表一致）
  fig2  runs/perc_mix_s0/best_eval.json + runs/p7emp_s0/best_eval.json
  fig3  runs/eval_nb_tall3_s{0,1,2}.json
  fig4  三个数据点 5944/10920/20839
  fig5  runs/sens_short_top1mm.json + runs/sens_tall_top1mm.json
  fig6  七条机制的相对变化（与正文表一致）

    python make_paper_figures.py
"""
import json
import pathlib

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = pathlib.Path(__file__).resolve().parent          # work/report/
ROOT = HERE.parent                                      # work/
RUNS = ROOT / 'runs'
OUT = HERE / 'figures'
OUT.mkdir(exist_ok=True)

for cand in ('Microsoft YaHei', 'SimHei', 'SimSun', 'DejaVu Sans'):
    if any(cand.lower() in f.name.lower() for f in font_manager.fontManager.ttflist):
        plt.rcParams['font.sans-serif'] = [cand]
        break
plt.rcParams['axes.unicode_minus'] = False
plt.rcParams['font.size'] = 12
plt.rcParams['figure.dpi'] = 200
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.3


def _ev(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def fig1_ladder():
    labels = ['真实状态\n(上界)', 'oracle 掩模\n+ 外观头', '检测+外观头\n+ 重训',
              '检测+外观头\n(旧模型)', '检测+纯 yaw\n几何', 'persistence']
    vals = [0.1183, 0.1434, 0.1517, 0.1702, 0.2700, 0.4575]
    colors = ['#2f6f4f', '#4a8f6a', '#c8862a', '#d9a44a', '#b45f5f', '#8a8a8a']
    fig, ax = plt.subplots(figsize=(7.0, 3.3))
    bars = ax.bar(range(len(vals)), vals, color=colors)
    for b, v in zip(bars, vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f'{v:.4f}',
                ha='center', fontsize=10)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel('3 秒位移误差（除以块最短边）')
    ax.set_ylim(0, 0.52)
    ax.grid(axis='x', visible=False)
    fig.tight_layout()
    fig.savefig(OUT / 'fig1_ladder.png')
    plt.close(fig)


def fig2_curve():
    gt = _ev(RUNS / 'perc_mix_s0' / 'best_eval.json')['test']['err_pos_curve']
    per = _ev(RUNS / 'p7emp_s0' / 'best_eval.json')['test']['err_pos_curve']
    t = 1.08 + 0.08 * np.arange(len(gt))
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    ax.plot(t, gt, '-o', ms=3.5, label='真实状态输入（perc_mix_s0）')
    ax.plot(t, per[:len(t)], '-s', ms=3.5, label='纯视觉输入（p7emp_s0）')
    ax.set_xlabel('预测时刻（秒）')
    ax.set_ylabel('位移误差（除以块最短边）')
    ax.legend(fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / 'fig2_curve.png')
    plt.close(fig)


def fig3_blocks():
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
    fig, ax = plt.subplots(figsize=(6.4, 3.4))
    ax.plot(nbs, st, '-o', ms=4.5, label='稳定塔')
    ax.plot(nbs, co, '-s', ms=4.5, label='倒塌塔')
    for k in nbs:
        n_mean = np.mean(buckets[k]['n'])
        if n_mean < 12:
            i = nbs.index(k)
            y = co[i] if co[i] == co[i] else st[i]
            if y == y:
                ax.annotate(f'n≈{int(n_mean)}', (k, y), textcoords='offset points',
                            xytext=(0, 10), fontsize=9, ha='center', color='#b45f5f')
    ax.set_yscale('log')
    ax.set_ylim(1.2e-3, 2.6)
    ax.set_xlabel('块数')
    ax.set_ylabel('位移误差（对数刻度）')
    ax.legend(fontsize=10, loc='center left')
    ax.text(0.44, 0.06, '红色标注为样本量不足十二的档位', transform=ax.transAxes,
            fontsize=9, color='#b45f5f')
    fig.tight_layout()
    fig.savefig(OUT / 'fig3_blocks.png')
    plt.close(fig)


def fig4_scaling():
    N = np.array([5944, 10920, 20839], float)
    E = np.array([0.4672, 0.4421, 0.4141])
    a, b = np.polyfit(np.log(N), np.log(E), 1)
    xs = np.logspace(np.log10(5000), np.log10(3e5), 50)
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    ax.plot(N, E, 'o', ms=7, label='实测')
    ax.plot(xs, np.exp(b) * xs ** a, '--', lw=1.2, label=f'拟合：误差 $\\propto N^{{{a:.3f}}}$')
    ax.set_xscale('log')
    ax.set_yscale('log')
    ax.set_xlabel('训练样本数')
    ax.set_ylabel('位移误差')
    ax.legend(fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / 'fig4_scaling.png')
    plt.close(fig)


def fig5_sensitivity():
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    for tag, name, ls in (('sens_short_top1mm', '短塔（3–6 层）', '-'),
                          ('sens_tall_top1mm', '高塔（7–28 块）', '--')):
        p = RUNS / f'{tag}.json'
        if not p.exists():
            print(f'[skip] {p}')
            continue
        d = json.load(open(p, encoding='utf-8'))
        c = np.array(d['curve'])
        t = np.arange(len(c)) / 12.0
        ax.plot(t, c, ls, label=name)
    ax.axvspan(1.08, 3.0, color='0.85', alpha=0.6, label='预测窗')
    ax.set_xlabel('时间（秒）')
    ax.set_ylabel('两个未来的发散度（除以块最短边）')
    ax.legend(fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / 'fig5_sensitivity.png')
    plt.close(fig)


def fig6_mechanisms():
    names = ['数据 3.5×', '低维倒塌模式', '接触图监督', '容量 5.8×(正则)',
             '目标函数重加权', '结构损失+终态锚点', '容量 5.8×(无正则)']
    rel = [-11.0, 0.0, 1.4, 1.8, 2.1, 3.9, 4.3]
    colors = ['#2f6f4f' if v < -0.5 else ('#8a8a8a' if abs(v) < 0.5 else '#b45f5f')
              for v in rel]
    fig, ax = plt.subplots(figsize=(7.0, 3.2))
    bars = ax.barh(range(len(rel)), rel, color=colors)
    for b, v in zip(bars, rel):
        ax.text(v + (0.3 if v >= 0 else -0.3), b.get_y() + b.get_height() / 2,
                f'{v:+.1f}%', va='center',
                ha='left' if v >= 0 else 'right', fontsize=10)
    ax.axvline(0, color='k', lw=0.8)
    ax.set_yticks(range(len(rel)))
    ax.set_yticklabels(names, fontsize=10)
    ax.set_xlim(-14, 7)
    ax.set_xlabel('相对基线的误差变化（负值表示改善）')
    ax.grid(axis='y', visible=False)
    fig.tight_layout()
    fig.savefig(OUT / 'fig6_mechanisms.png')
    plt.close(fig)


def fig7_sixsec():
    """六秒模型（k73）在部署口径下的误差曲线：真值输入与真实视觉输入，附持久性基线。"""
    d = _ev(RUNS / 'eval_k73_perc7.json')
    t = np.asarray(d['gt']['times'])
    fig, ax = plt.subplots(figsize=(6.2, 3.2))
    ax.plot(t, d['gt']['pos_all'], '-', lw=1.4, label='真值状态输入')
    ax.plot(t, d['perc']['pos_all'], '-', lw=1.4, label='真实视觉输入（perc7）')
    ax.axhline(0.3348, ls='--', color='#8a8a8a', lw=1.1, label='持久性基线（0.3348）')
    ax.axvspan(3.0, 6.0, color='0.88', alpha=0.6, label='误差走平区')
    ax.set_xlabel('预测时刻（秒）')
    ax.set_ylabel('位移误差（除以块最短边）')
    ax.legend(fontsize=9, loc='center right')
    fig.tight_layout()
    fig.savefig(OUT / 'fig7_sixsec.png')
    plt.close(fig)


def main():
    for f in (fig1_ladder, fig2_curve, fig3_blocks, fig4_scaling,
              fig5_sensitivity, fig6_mechanisms, fig7_sixsec):
        f()
        print(f'[ok] {f.__name__}')
    print('\n生成的文件:')
    for p in sorted(OUT.glob('*.png')):
        print(f'  {p.name}  {p.stat().st_size / 1024:.0f} KB')


if __name__ == '__main__':
    main()
