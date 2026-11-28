"""感知噪声下的架构对比：干净 GT 上冗余的几何/接触先验，在噪声下是否重新变得必需？

协议
----
* 固定测试集：`splits_v3test.json` 的 test（395 例，217 例倒塌）。
* 只污染**观测窗**；未来真值 `y` 保持 GT。也就是说：状态估计变差，物理/标签不变。
* 静态特征（几何先验）默认保持干净——真实管线里几何来自 CAD/spec 或单帧重建，
  不随帧抖动；另外专门有一档 `struct` 去测"几何也估不准"。
* 同一个噪声条件对所有模型**用同一个种子**，保证比的是架构不是运气；
  再对多个噪声实现取均值±标准差，避免把一次抽样的抖动当结论。

六条扫描线（每条只改一个变量）
------------------------------
    pos         位置噪声 σ（×块最短边），速度/角速度由被污染的状态**重算**（真实管线）
    pos_oracle  同上，但速度/角速度保持干净 → 分离"位置噪声"与"差分放大"两种伤害
    rot         朝向噪声 σ（度），角速度重算
    drop        丢帧比例，丢的帧沿用上一帧
    drift       位置噪声 σ=0.05 但时间相关 ρ（0=白噪声，→1=缓慢漂移）
    struct      位置噪声 σ=0.05，再给结构特征加噪（几何本身也估不准）

预注册要看的两件事
------------------
H1（排序反转）  噪声下 `gnn`/`struct` 应当反超 `attn16`（干净时 0.2005 < 0.2060 < 0.2136）
H2（基线崩掉）  `linear_last` 直接用最后一帧速度外推，噪声下应显著变差——
                否则说明噪声根本没进到速度通道，实验无效
H3（机制）      若 `pos_oracle`（速度干净）几乎没有退化，说明伤害主要来自
                "差分放大"而不是"位置本身不准"，这解释了为什么几何先验能补回来

重要限制（写在报告里）
----------------------
这些都是**干净数据训练**出来的模型，所以它们的抗噪差异混进了"训练预算不同"
（各自的早停轮次 36–170 不一样）。真正的判据是 Phase 2：同样的噪声下重新训练。
本脚本先把"反转存在"这件事测出来，并给出机制证据。

用法
----
    python eval_noise.py --out ../runs/noise
    python eval_noise.py --out ../runs/noise --sweeps pos drop --seeds 0 1 2 3 4
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import noise
from block_transformer import load_checkpoint, quat_angle_deg
from seqdata import load_cache

# 干净的 k13 参考配置（RESULTS_model.md 的标准口径）
DEFAULT_CACHE = '../data/cache/v3v4_k13_h24_g.npz'
DEFAULT_SPLITS = '../data/cache/splits_v3test.json'

# name=ckpt。命名规则：<块间混合><n_static>，n_static=16 表示没有几何/结构先验
DEFAULT_MODELS = [
    ('attn16', '../runs/bt_k13_mean/best.pt'),        # attn 混合，无结构特征
    ('attn24', '../runs/bt_k13_struct/best.pt'),      # attn 混合 + 8 维结构特征
    ('gnn24', '../runs/bt_k13_gnn/best.pt'),          # 图消息传递（接触图）+ 结构特征
    ('indep16', '../runs/bt_k13_abl_none/best.pt'),   # 无结构特征、块间完全独立
    ('ode24', '../runs/bt_k13_ode2/best.pt'),         # 物理积分解码（速度是初值）
]

SWEEPS = dict(
    pos=dict(key='pos', values=[0.0, 0.01, 0.02, 0.05, 0.10, 0.20], base={},
             xlabel='position noise σ (× block min edge)',
             title='位置噪声（速度由被污染的位置重算）'),
    pos_oracle=dict(key='pos', values=[0.0, 0.01, 0.02, 0.05, 0.10, 0.20],
                    base=dict(recompute=False),
                    xlabel='position noise σ (× block min edge)',
                    title='位置噪声，但速度保持干净（oracle 导数）'),
    rot=dict(key='rot_deg', values=[0.0, 2.0, 5.0, 10.0, 20.0], base={},
             xlabel='orientation noise σ (deg)',
             title='朝向噪声（角速度重算）'),
    drop=dict(key='drop', values=[0.0, 0.1, 0.25, 0.4], base={},
              xlabel='frame drop rate',
              title='丢帧（沿用上一帧）'),
    drift=dict(key='ar1', values=[0.0, 0.5, 0.9, 0.99], base=dict(pos=0.05),
               xlabel='temporal correlation ρ of the noise',
               title='位置噪声 σ=0.05 的时间相关性'),
    struct=dict(key='static_sigma', values=[0.0, 0.02, 0.05, 0.10],
                base=dict(pos=0.05),
                xlabel='structure-feature noise σ',
                title='位置噪声 σ=0.05 + 几何先验本身有噪声'),
    smooth=dict(key='vel_smooth', values=[0, 1, 2, 3, 5], base=dict(pos=0.05),
                xlabel='causal velocity filter width (frames)',
                title='位置噪声 σ=0.05 + 因果速度平滑（廉价对手）'),
)


# ------------------------------------------------------------------ 数据
def load_split(cache, splits_file, split='test'):
    data = load_cache(cache)
    meta = data['meta']
    with open(splits_file, encoding='utf-8') as f:
        id_split = json.load(f)
    id2idx = {sid: i for i, sid in enumerate(data['sample_id'])}
    idx = np.array([id2idx[s] for s in id_split[split]], dtype=int)
    return data, meta, idx


def to_tensors(data, idx, device):
    """取出指定子集并搬到设备；y 转成 [N,n,H,6] 以对齐模型输出。"""
    def g(k):
        return torch.from_numpy(np.ascontiguousarray(data[k][idx]))
    T = dict(static=g('static').float().to(device),
             obs=g('obs').float().to(device),
             mask=g('mask').bool().to(device),
             y=g('y').permute(0, 2, 1, 3).contiguous().float().to(device),
             label=torch.from_numpy(data['label'][idx]).float().to(device))
    for k in ('adj', 'edge_feat'):
        if k in data:
            v = g(k)
            T[k] = v.bool().to(device) if k == 'adj' else v.float().to(device)
    return T


# ------------------------------------------------------------------ 评估
def metrics(pred_pos, pred_rot, y, mask):
    """每样本每时刻的 (位置误差, 旋转误差)，与训练 / eval_model.py 完全同口径。"""
    m = mask.unsqueeze(-1).float()
    nb = m.sum(dim=1).clamp(min=1.0)
    ep = (torch.linalg.norm(pred_pos - y[..., :3], dim=-1) * m).sum(dim=1) / nb
    er = (quat_angle_deg(pred_rot, y[..., 3:]) * m).sum(dim=1) / nb
    return ep.cpu().numpy(), er.cpu().numpy()


@torch.no_grad()
def run_model(model, T, batch=128, n_frames=None):
    pos, rot = [], []
    N = T['obs'].shape[0]
    adj, efeat = T.get('adj'), T.get('edge_feat')
    for s in range(0, N, batch):
        sl = slice(s, min(s + batch, N))
        out = model(T['static'][sl], T['obs'][sl], T['mask'][sl],
                    None if adj is None else adj[sl],
                    None if efeat is None else efeat[sl],
                    n_frames=n_frames)
        pos.append(out['pos'])
        rot.append(out['rot'])
    return torch.cat(pos), torch.cat(rot)


def baseline(kind, T):
    """同窗基线；都用同一个（被污染的）观测窗。"""
    obs, K = T['obs'], T['obs'].shape[1]
    B, _, n, _ = obs.shape
    H = T['y'].shape[2]
    step = torch.arange(1, H + 1, device=obs.device).view(1, 1, H, 1).float()
    zeros = torch.zeros(B, n, H, 3, device=obs.device)
    if kind == 'persistence_last':
        return zeros, zeros.clone()
    v, w = obs[:, K - 1, :, 3:6], obs[:, K - 1, :, 12:15]
    return v.unsqueeze(2) * step, w.unsqueeze(2) * step


def summarize(ep, er, label, h_last, h_mid):
    coll = label == 1
    return dict(
        pos_collapse_last=float(ep[coll, h_last].mean()),
        pos_collapse_mid=float(ep[coll, h_mid].mean()),
        rot_collapse_last=float(er[coll, h_last].mean()),
        pos_all_last=float(ep[:, h_last].mean()),
        pos_stable_last=float(ep[~coll, h_last].mean()) if (~coll).any() else None,
        curve_pos_collapse=ep[coll].mean(0).tolist(),
        curve_rot_collapse=er[coll].mean(0).tolist(),
    )


SCALARS = ('pos_collapse_last', 'pos_collapse_mid', 'rot_collapse_last',
           'pos_all_last')


def aggregate(runs):
    """把多个噪声实现的 summarize 结果合成 均值±标准差。"""
    agg = {}
    for k in SCALARS:
        vals = np.array([r[k] for r in runs], dtype=float)
        agg[k] = float(vals.mean())
        agg[k + '_std'] = float(vals.std(ddof=1)) if len(vals) > 1 else 0.0
    for k in ('curve_pos_collapse', 'curve_rot_collapse'):
        agg[k] = np.mean([r[k] for r in runs], axis=0).tolist()
    agg['n_noise_seeds'] = len(runs)
    return agg


def evaluate_condition(T, meta, models, cfg, seed):
    """在同一个噪声实现上跑所有模型 + 基线，返回 {name: summarize(...)}。"""
    obs_n, static_n = noise.corrupt_obs(T['obs'], T['mask'], cfg, seed=seed,
                                        static=T['static'])
    Tc = dict(T, obs=obs_n, static=static_n)
    label = T['label'].cpu().numpy()
    times = np.array([(meta['pred_start'] + h) / meta['image_fps']
                      for h in range(T['y'].shape[2])])
    h_last = len(times) - 1
    h_mid = int(np.argmin(np.abs(times - 1.5)))

    res = {}
    for name, (model, n_static) in models.items():
        # n_static=16 的模型本来就没有结构特征，切掉被污染的那 8 维
        res[name] = summarize(
            *metrics(*run_model(model, dict(Tc, static=Tc['static'][..., :n_static]),
                                n_frames=T['y'].shape[2]),
                     T['y'], T['mask']),
            label, h_last, h_mid)
    for kind in ('persistence_last', 'linear_last'):
        pp, pr = baseline(kind, Tc)
        res[kind] = summarize(*metrics(pp, pr, T['y'], T['mask']),
                              label, h_last, h_mid)
    return res


# ------------------------------------------------------------------ 画图
BASELINES = ('persistence_last', 'linear_last')


def ref_model(models):
    """图上那条黑色虚线参照：优先 attn16，否则取第一个非基线模型。"""
    if 'attn16' in models:
        return 'attn16'
    for k in models:
        if k not in BASELINES:
            return k
    return None


def plot(sweeps_out, out_dir):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams['font.sans-serif'] = ['Microsoft YaHei', 'SimHei',
                                       'Noto Sans CJK SC', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False

    names = list(sweeps_out)
    ncol = min(3, len(names))
    nrow = int(np.ceil(len(names) / ncol))
    for field, ylab, fname, title in (
            ('pos_collapse_last', 'pos error @ 3.0 s (collapse)', 'noise_pos_error.png',
             '位置误差（仅倒塌样本，3.0 s）随感知噪声的变化'),
            ('rot_collapse_last', 'rot error @ 3.0 s (deg)', 'noise_rot_error.png',
             '旋转误差（仅倒塌样本，3.0 s）随感知噪声的变化')):
        fig, axes = plt.subplots(nrow, ncol, figsize=(5.3 * ncol, 4.2 * nrow),
                                 squeeze=False)
        for ax, sw in zip(axes.ravel(), names):
            r = sweeps_out[sw]
            x = r['values']
            ref = ref_model(r['models'])
            for mname, series in r['models'].items():
                if mname in BASELINES or mname == ref:
                    continue                      # 只保留一条参照，避免图太乱
                ax.errorbar(x, [s[field] for s in series],
                            yerr=[s[field + '_std'] for s in series],
                            marker='o', ms=4, capsize=2, label=mname)
            if ref is not None:
                ax.errorbar(x, [s[field] for s in r['models'][ref]],
                            yerr=[s[field + '_std'] for s in r['models'][ref]],
                            marker='s', ms=4, capsize=2, ls='--', color='k',
                            label=f'{ref}（参照）')
            ax.set_xlabel(SWEEPS[sw]['xlabel'])
            ax.set_ylabel(ylab)
            ax.set_title(SWEEPS[sw]['title'], fontsize=10)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        for ax in axes.ravel()[len(names):]:
            ax.axis('off')
        fig.suptitle(title, fontsize=12)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, fname), dpi=140)
        plt.close(fig)


def markdown(sweeps_out, n_test, n_collapse, n_seeds):
    order = ['attn16', 'attn24', 'gnn24', 'indep16', 'ode24',
             'linear_last', 'persistence_last']
    key = ['attn16', 'attn24', 'gnn24']
    L = [f'# 感知噪声下的架构对比（test {n_test} 例，倒塌 {n_collapse} 例）', '',
         '只污染观测窗；未来真值仍是 GT。指标 = 3.0 s 末帧位置误差（÷块最短边），'
         f'仅倒塌样本；噪声实现 {n_seeds} 个取均值。',
         '',
         '> 注意：这些都是**干净数据训练**的模型，抗噪差异里混着训练预算不同，'
         '不能直接当成"架构在噪声下更好"。判据见 Phase 2（噪声下重训）。', '']

    for sw, r in sweeps_out.items():
        L += [f'## {SWEEPS[sw]["title"]}', '',
              f'扫描量 `{SWEEPS[sw]["key"]}`，单位同上。', '',
              '| 方法 | ' + ' | '.join(f'{v:g}' for v in r['values']) + ' |',
              '|---' * (len(r['values']) + 1) + '|']
        for name in order:
            if name not in r['models']:
                continue
            cells = []
            for s in r['models'][name]:
                cells.append(f"{s['pos_collapse_last']:.4f}"
                             f" ±{s['pos_collapse_last_std']:.4f}"
                             if n_seeds > 1 else
                             f"{s['pos_collapse_last']:.4f}")
            L.append(f'| {name} | ' + ' | '.join(cells) + ' |')
        L.append('')
        if all(k in r['models'] for k in key):
            f0 = {k: r['models'][k][0]['pos_collapse_last'] for k in key}
            fl = {k: r['models'][k][-1]['pos_collapse_last'] for k in key}
            deg = {k: r['models'][k][-1]['pos_collapse_last']
                      / max(1e-9, r['models'][k][0]['pos_collapse_last'])
                   for k in key}
            L.append('- 干净时：' + ' < '.join(k for k in sorted(f0, key=f0.get)))
            L.append('- 最强噪声时：' + ' < '.join(k for k in sorted(fl, key=fl.get)))
            L.append('- 相对退化倍数（最强噪声 / 干净）：'
                     + '，'.join(f'{k} {deg[k]:.1f}×' for k in key))
            L.append('')
    return '\n'.join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', default=DEFAULT_CACHE)
    ap.add_argument('--splits', default=DEFAULT_SPLITS)
    ap.add_argument('--split', default='test', choices=('test', 'val'))
    ap.add_argument('--out', default='../runs/noise')
    ap.add_argument('--sweeps', nargs='*', default=None,
                    help=f'默认全跑：{list(SWEEPS)}')
    ap.add_argument('--models', nargs='*', default=None,
                    help='name=ckpt，默认用 DEFAULT_MODELS')
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2, 3, 4],
                    help='噪声实现的随机种子（多个 → 报均值±标准差）')
    ap.add_argument('--merge', action='store_true',
                    help='把结果并进已存在的 noise_sweep.json，而不是覆盖（分几次跑扫描线时用）')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    data, meta, idx = load_split(args.cache, args.splits, args.split)
    T = to_tensors(data, idx, args.device)
    label = T['label'].cpu().numpy()
    print(f'{args.split}: {len(idx)} 例（倒塌 {int(label.sum())}），'
          f'设备 {args.device}，噪声种子 {args.seeds}')

    specs = args.models or [f'{n}={p}' for n, p in DEFAULT_MODELS]
    models = {}
    for spec in specs:
        name, path = spec.split('=', 1)
        model, cfg, extra = load_checkpoint(path, map_location=args.device)
        model.to(args.device).eval()
        models[name] = (model, cfg.n_static)
        print(f'载入 {name:10s} <- {path}  (n_static={cfg.n_static}, '
              f'block_mix={cfg.block_mix}, decoder={cfg.decoder}, '
              f'epoch {extra.get("epoch")})')

    sweeps = args.sweeps or list(SWEEPS)
    out = {}
    for sw in sweeps:
        d = SWEEPS[sw]
        vals = d['values']
        print(f'\n=== {d["title"]} ===')
        print(f'  {d["xlabel"]}   （噪声实现 {len(args.seeds)} 个，报均值±标准差）')
        series = {k: [] for k in list(models) + ['persistence_last', 'linear_last']}
        tail = [k for k in series if k not in ('persistence_last', 'ode24')][:4]
        for v in vals:
            cfg = noise.NoiseCfg(**{**d['base'], d['key']: float(v)})
            per_seed = [evaluate_condition(T, meta, models, cfg, s) for s in args.seeds]
            for k in series:
                series[k].append(aggregate([r[k] for r in per_seed]))
            print(f'  {d["key"]}={v:<6g} ' + '  '.join(
                f'{k}={series[k][-1]["pos_collapse_last"]:.4f}'
                f'±{series[k][-1]["pos_collapse_last_std"]:.4f}' for k in tail),
                flush=True)
        out[sw] = dict(values=[float(v) for v in vals], key=d['key'],
                       base=d['base'], models=series)

    payload = dict(cache=os.path.abspath(args.cache),
                   splits=os.path.abspath(args.splits), split=args.split,
                   n_test=int(len(idx)), n_collapse=int(label.sum()),
                   noise_seeds=args.seeds,
                   metrics_note='pos_collapse_last = 3.0 s 末帧位置误差，仅倒塌样本，'
                                '单位=块最短边',
                   sweeps=out)
    json_path = os.path.join(args.out, 'noise_sweep.json')
    if args.merge and os.path.exists(json_path):
        with open(json_path, encoding='utf-8') as f:
            old = json.load(f)
        # 保持原有扫描线顺序，新跑的按 SWEEPS 顺序追加
        merged = dict(old.get('sweeps', {}))
        merged.update(out)
        payload['sweeps'] = {k: merged[k] for k in SWEEPS if k in merged}
        print(f'[merge] 合并进已有的 {json_path}')
    out_all = payload['sweeps']
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump(payload, f, ensure_ascii=False, indent=1)
    plot(out_all, args.out)
    md = markdown(out_all, len(idx), int(label.sum()), len(args.seeds))
    with open(os.path.join(args.out, 'noise_sweep.md'), 'w', encoding='utf-8') as f:
        f.write(md + '\n')
    print('\n' + md)
    print(f'\n产物：{os.path.abspath(args.out)}')


if __name__ == '__main__':
    main()
