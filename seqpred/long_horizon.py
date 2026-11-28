"""long_horizon.py —— 比较 3 秒模型与 6 秒一次性模型的逐时程误差，并给出持久性基线。

为什么不能直接比 `err_pos`：它是对**全部未来帧**的平均，3 秒模型平均 24 帧、6 秒模型平均 60 帧，
长时程本来就难，平均值不可比。必须看逐时程曲线（`err_pos_curve`），
并在同一批测试样本上算一条 persistence 基线作参照。
"""
import json
import sys

import numpy as np

CACHE = 'data/cache/v3v4_k73_g2.npz'
SPLITS = 'data/cache/splits_v3test.json'


def curve_of(path):
    with open(path, encoding='utf-8') as f:
        j = json.load(f)
    return j['test']['err_pos_curve'], j['test']['err_pos']


def persistence_curve(n_future=60, frames_per_step=2):
    """持久性基线：假设未来一切不变 → 预测位移恒为 0，误差就是目标位移本身。"""
    z = np.load(CACHE, allow_pickle=True)
    with open(SPLITS, encoding='utf-8') as f:
        sp = json.load(f)
    names = sp['test'] if isinstance(sp, dict) else sp
    sids = [str(s) for s in z['sample_id']]
    idx = [i for i, s in enumerate(sids) if s in set(names)]
    y = z['y'][idx]                      # [N,H,10,6]
    m = z['mask'][idx].astype(bool)      # [N,10]
    out = []
    for h in range(y.shape[1]):
        d = np.linalg.norm(y[:, h, :, 0:3], axis=-1)     # [N,10]
        out.append(float(d[m].mean()))
    return out


def main():
    c24, e24 = curve_of('runs/perc_mix_s0/best_eval.json')
    c60, e60 = curve_of('runs/k73_g2_s0/best_eval.json')
    try:
        cp = persistence_curve()
        cp = cp[:len(c60)]
    except Exception as ex:                 # 字段名不同就跳过持久性基线
        print(f'[warn] 持久性基线算不出来：{ex}')
        cp = None

    print(f'3 秒模型 (24 帧) 平均 err_pos = {e24:.4f}')
    print(f'6 秒模型 (60 帧) 平均 err_pos = {e60:.4f}  <- 平均 60 帧，与上面不可直接比\n')
    print('未来帧  时间(s)   3秒模型   6秒模型   持久性基线')
    shown = [0, 5, 11, 17, 23, 29, 35, 41, 47, 53, 59]
    for h in shown:
        if h >= len(c60):
            continue
        t = h * 0.08 + 1.08                 # 第 h 个未来帧对应的时间
        a = f'{c24[h]:.4f}' if h < len(c24) else '   -  '
        b = f'{c60[h]:.4f}'
        p = f'{cp[h]:.4f}' if cp and h < len(cp) else '   -  '
        print(f'{h:>5}   {t:>6.2f}   {a:>8}   {b:>8}   {p:>9}')

    if cp:
        print(f'\n6 秒处（帧 59）：模型 {c60[59]:.4f} vs 持久性 {cp[59]:.4f} '
              f'→ 相对基线降低 {(1 - c60[59] / max(cp[59], 1e-9)) * 100:.1f}%')
    if len(c24) <= len(c60):
        r = np.mean(c60[:len(c24)]) / max(np.mean(c24), 1e-9)
        print(f'前 {len(c24)} 帧（1.08–3.00 s）平均：6 秒模型 {np.mean(c60[:len(c24)]):.4f} '
              f'vs 3 秒模型 {np.mean(c24):.4f} → {r:.3f}×')


if __name__ == '__main__':
    main()
