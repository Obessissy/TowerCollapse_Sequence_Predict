"""persistence_floor.py -- how good is "nothing moves"? And how much of our error
could be irreducible?

1) persistence baseline: predicting zero displacement for every block. Its error is
   just the magnitude of the true future displacement, so it can be read straight
   off the cache. If our err_pos is only ~2x better than this, the model is doing
   little; if it is 3-4x better, it is doing real work.

2) aleatoric floor via k-NN: for each test sample find its K nearest training
   samples in static-feature space, and look at how DISPERSED their futures are.
   For a deterministic L1 regressor the best achievable error at a given input is
   E|Y - median(Y|X)|, so the neighbour spread is a direct estimate of the floor.
   If that floor is close to our error, the remaining error is mostly irreducible
   (the collapse outcome is genuinely uncertain from a 1 s observation).

    python persistence_floor.py --cache ..\\data\\cache\\v5tall6_k13_h24_g2.npz \\
        --splits ..\\data\\cache\\splits_v5tall6_grown.json --k 10
"""
import argparse
import json

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True)
    ap.add_argument('--splits', required=True)
    ap.add_argument('--split', default='test')
    ap.add_argument('--k', type=int, default=10)
    ap.add_argument('--train-subsample', type=int, default=4000)
    a = ap.parse_args()

    from seqdata import load_cache
    r = load_cache(a.cache)
    cache = r[0] if isinstance(r, tuple) else r
    ids = [str(s) for s in cache['sample_id']]
    st, y, mask = cache['static'], cache['y'], cache['mask'].astype(bool)
    with open(a.splits, encoding='utf-8') as f:
        sp = json.load(f)
    pos = {s: i for i, s in enumerate(ids)}
    te = np.array([pos[s] for s in sp[a.split] if s in pos], int)
    tr = np.array([pos[s] for s in sp['train'] if s in pos], int)

    # ---------- 1) persistence ----------
    disp = np.linalg.norm(y, axis=-1)                     # [N,H,n]
    def stat(idx):
        d = np.moveaxis(disp[idx], 1, 2)                  # [n,H]
        m = mask[idx]
        out = []
        for i in range(len(idx)):
            v = d[i][m[i]]
            out.append(v.mean())
        return np.array(out)
    p_te, p_tr = stat(te), stat(tr)
    print(f'测试集 {len(te)} 个样本')
    print(f'  persistence（预测什么都不动）误差 = {p_te.mean():.4f} ×edge')
    print(f'  我们在同一测试集上的误差       = 0.4141 ×edge')
    print(f'  → 模型比"什么都不动"好 {p_te.mean() / 0.4141:.2f}×')

    # ---------- 2) kNN 不可约下限 ----------
    # 特征：静态特征展平（含几何、支撑裕度、材质、层号等），标准化后算距离
    X = st.reshape(len(st), -1)
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    Xn = (X - mu) / sd
    if a.train_subsample and len(tr) > a.train_subsample:
        rng = np.random.default_rng(0)
        tr_s = rng.choice(tr, a.train_subsample, replace=False)
    else:
        tr_s = tr
    Xt, Xtr = Xn[te], Xn[tr_s]
    Yt = np.moveaxis(y[te], 1, 2)        # [B,n,H,3]  -> y is [N,H,n,6]
    Ytr = np.moveaxis(y[tr_s], 1, 2)
    Mt, Mtr = mask[te], mask[tr_s]

    floors = []
    for i in range(len(te)):
        d = ((Xtr - Xt[i]) ** 2).sum(1)
        nb = np.argsort(d)[:a.k]
        # 邻居的未来位移与它们中位数的平均 L1 距离 = 该输入处的不可约误差估计
        Yi = Ytr[nb][..., :3]                       # [K,n,H,3]
        med = np.median(Yi, axis=0)                 # [n,H,3]
        diff = np.linalg.norm(Yi - med[None], axis=-1)   # [K,n,H]
        mm = Mtr[nb][..., None] & Mt[i][..., None].T.reshape(1, -1, 1)
        w = Mtr[nb][..., None].astype(float)        # [K,n,1]
        floors.append(float((diff * w).sum() / max(w.sum() * diff.shape[2], 1)))
    floors = np.array(floors)
    print(f'\nk={a.k} 近邻的"未来离散度"（不可约误差的经验估计）')
    print(f'  中位 {np.median(floors):.4f}  均值 {floors.mean():.4f} ×edge')
    print(f'  我们的误差 0.4141 / 该下限 = {0.4141 / max(floors.mean(), 1e-9):.2f}×')
    print('\n解读：若这个比值接近 1，说明剩余误差主要来自"该输入下未来本就不确定"，'
          '\n      而不是模型没学好；比值 >> 1 才说明还有可学的空间。')


if __name__ == '__main__':
    main()
