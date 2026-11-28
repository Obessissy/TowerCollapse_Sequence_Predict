"""perc_errpool.py —— 从**真实感知残差**里建一个误差池（第 2 步的域随机化用）。

不发明误差模型，直接量：把 `perceive_solve` 在 395 个 test 样本上的输出和 GT 对齐，
逐块记录
    bias     感知位置的**恒定偏置**（米，除以该块最短边 → 无量纲）
    jitter   去掉偏置后的**逐帧抖动** RMS（同上）
    dims_rel 尺寸乘性误差
    yaw_bias / yaw_jitter   朝向偏置与逐帧伪转动
并额外记录 `n_views`（可见视角数），因为遮挡越严重误差越大。

之后 `make_perc_cache.py` 就从这里**有放回地重采样**这些残差，加到训练样本上。
这样得到的增强和真实管线同分布，而不是我凭感觉设的高斯噪声。

产出：`<out>.npz`，字段见文件末尾。用法：
    python perc_errpool.py --perc ..\\data\\perc5_v3 --data ..\\data\\v3_scale3 `
        --out ..\\data\\cache\\perc_errpool.npz
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import perc_geom as G


def wrap(a):
    """角度差折到 (-pi, pi]。"""
    return np.angle(np.exp(1j * np.asarray(a, dtype=np.float64)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--perc', required=True)
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--perc-name', default='perc.npz',
                    help='读哪份逐帧结果：perc4.npz = P-1（含三维朝向）')
    ap.add_argument('--frame0-only', action='store_true',
                    help='只用 frame0 的残差（不看追踪部分的伪转动）')
    args = ap.parse_args()

    perc = os.path.abspath(args.perc)
    with open(os.path.join(perc, 'manifest.json'), encoding='utf-8') as f:
        man = json.load(f)

    bias, jitter, dims_rel, yaw_bias, yaw_jit = [], [], [], [], []
    rot_bias, rot_jit = [], []
    pos_res_pool, rot_res_pool = [], []
    for sid in man['sample_ids']:
        p = np.load(os.path.join(perc, 'samples', sid, args.perc_name))
        pos, dims, yaw, ids = p['pos'], p['dims'], p['yaw'], p['ids']
        rotvec = p['rotvec'] if 'rotvec' in p.files else None
        T = pos.shape[0]
        if yaw.ndim == 1:
            yaw = np.repeat(yaw[None], T, axis=0)
        gt = json.load(open(os.path.join(args.data, 'samples', sid, 'spec.json'),
                            encoding='utf-8'))
        with np.load(os.path.join(args.data, 'samples', sid, 'trajectory.npz')) as z:
            q = z['qpos_primary'].astype(np.float64)[::5][:T]
        for k, bid in enumerate(ids):
            gi = int(bid) - 1
            gd = np.array(gt['blocks'][gi]['dimensions_m'], dtype=np.float64)
            edge = gd.min()
            gp = q[:, gi, :3]
            resid = (pos[:, k] - gp) / edge                     # [T,3] 无量纲
            b = resid.mean(axis=0)
            j = np.sqrt(((resid - b) ** 2).mean(axis=0))
            bias.append(b)
            jitter.append(j)
            dims_rel.append(dims[k] / gd - 1.0)
            # GT 的逐帧 yaw（只取绕 z 分量）
            gq = q[:, gi, 3:7]
            gy = np.arctan2(2 * (gq[:, 0] * gq[:, 3] + gq[:, 1] * gq[:, 2]),
                            1 - 2 * (gq[:, 2] ** 2 + gq[:, 3] ** 2))
            dy = wrap(yaw[:, k] - gy)
            yaw_bias.append(float(dy.mean()))
            yaw_jit.append(float(np.sqrt(((dy - dy.mean()) ** 2).mean())))
            if rotvec is not None:
                # 三维朝向误差：逐帧旋转向量之差（小误差下近似成立）
                grv = np.stack([G.mat_to_rotvec(G.quat_to_mat(gq[t])) for t in range(T)])
                d = rotvec[:, k] - grv
                rot_bias.append(d.mean(axis=0))
                rot_jit.append(np.sqrt(((d - d.mean(axis=0)) ** 2).mean(axis=0)))
                # **重尾池**：逐块逐帧的残差原样留下（去掉该块的恒定偏置），
                # 采样时直接用实测样本，不再用高斯拟合——P-1 的朝向误差 p99 有 85°，
                # 高斯会把这条尾巴抹掉（`p1_mix_s0` 实测因此变差）
                rot_res_pool.append(d - d.mean(axis=0))
                pos_res_pool.append(resid - b[None])
        del sid

    out = dict(
        bias=np.array(bias, np.float32),
        jitter=np.array(jitter, np.float32),
        dims_rel=np.array(dims_rel, np.float32),
        yaw_bias=np.array(yaw_bias, np.float32),
        yaw_jitter=np.array(yaw_jit, np.float32),
    )
    if rot_bias:
        out['rot_bias'] = np.array(rot_bias, np.float32)
        out['rot_jitter'] = np.array(rot_jit, np.float32)
        out['rot_resid_pool'] = np.concatenate(rot_res_pool).astype(np.float32)
        out['pos_resid_pool'] = np.concatenate(pos_res_pool).astype(np.float32)
    # ---- 稳健化：追踪在"底面接近正方形"的块上会整块翻 90°，这些是**失败的跟踪**，
    # 不是"感知误差的尾"。把极端值剔掉，否则增强会把 90° 乱转灌进训练集。
    keep = ((np.abs(out['bias']).max(1) <= 1.0)
            & (out['jitter'].max(1) <= 0.5)
            & (np.abs(out['dims_rel']).max(1) <= 0.5)
            & (np.abs(out['yaw_bias']) <= 0.52)
            & (out['yaw_jitter'] <= 0.30))
    n_all = len(keep)
    pools = {k: out.pop(k) for k in ('rot_resid_pool', 'pos_resid_pool') if k in out}
    out = {k: v[keep] for k, v in out.items()}
    for k, a in pools.items():
        # 只剪掉最极端的 0.5%（失败的跟踪），**保留重尾**
        lim = np.percentile(np.abs(a), 99.5, axis=0, keepdims=True)
        out[k] = np.clip(a, -lim, lim).astype(np.float32)
    hist = dict(
        n=len(out['bias']), n_raw=int(n_all), n_dropped=int((~keep).sum()),
        bias_mean=out['bias'].mean(0).round(4).tolist(),
        bias_abs=np.abs(out['bias']).mean(0).round(4).tolist(),
        jitter_mean=out['jitter'].mean(0).round(4).tolist(),
        dims_abs=np.abs(out['dims_rel']).mean(0).round(4).tolist(),
        yaw_bias_abs=float(np.abs(out['yaw_bias']).mean()),
        yaw_jitter_mean=float(out['yaw_jitter'].mean()),
        rot_pool=(None if 'rot_resid_pool' not in out else dict(
            n=int(len(out['rot_resid_pool'])),
            abs_mean=float(np.abs(out['rot_resid_pool']).mean()),
            p90_deg=float(np.degrees(np.percentile(
                np.abs(out['rot_resid_pool']).max(1), 90))),
            p99_deg=float(np.degrees(np.percentile(
                np.abs(out['rot_resid_pool']).max(1), 99))))),
    )
    out['stats'] = np.array(json.dumps(hist, ensure_ascii=False))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez_compressed(args.out, **out)
    print(f'[perc_errpool] {len(bias)} 块 → {args.out}')
    print(json.dumps(hist, ensure_ascii=False, indent=1))


if __name__ == '__main__':
    main()
