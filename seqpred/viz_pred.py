"""定性对比图：把"预测出来的状态"喂回 MuJoCo 渲染，与实际状态并排。

上排 = 真值（GT），下排 = Block-Transformer 预测。取测试集里的倒塌样本。

用法：
    python viz_pred.py --cache ../data/cache/v3_k7_h30.npz --ckpt ../runs/bt_v3_a/best.pt \
        --data ../data/v3_scale3 --out ../runs/bt_v3_a
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from block_transformer import load_checkpoint
from eval_model import model_predict, to_device
from render import spec_from_initial_gt
from seqdata import FRAMES_PER_IMAGE, load_cache
from tower_sim import build_model, image_frame_indices

PICK_COLORS = {1: 'collapsed', 0: 'stable'}


def quat_from_rotvec(rv):
    ang = np.linalg.norm(rv, axis=-1, keepdims=True)
    half = ang / 2.0
    small = ang < 1e-8
    s = np.where(small, 0.5, np.sin(half) / np.maximum(ang, 1e-12))
    return np.concatenate([np.cos(half), rv * s], axis=-1)


def quat_mul(a, b):
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack([
        aw * bw - ax * bx - ay * by - az * bz,
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw], axis=-1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cache', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--data', required=True, help='数据集目录（要读 spec.json 建模型）')
    ap.add_argument('--out', required=True)
    ap.add_argument('--n-collapse', type=int, default=2)
    ap.add_argument('--n-stable', type=int, default=1)
    ap.add_argument('--cols', type=int, default=6)
    ap.add_argument('--res', type=int, default=224)
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    import mujoco
    from PIL import Image, ImageDraw

    data = load_cache(args.cache)
    meta = data['meta']
    T = to_device(data, args.device)
    splits = json.load(open(os.path.join(os.path.dirname(os.path.abspath(args.ckpt)),
                                         'splits.json'), encoding='utf-8'))
    id2idx = {sid: i for i, sid in enumerate(data['sample_id'])}
    test_idx = np.array([id2idx[s] for s in splits['test']], dtype=int)
    labels = data['label']

    picked = []
    for lab, cnt in ((1, args.n_collapse), (0, args.n_stable)):
        pool = test_idx[labels[test_idx] == lab]
        if len(pool):
            picked.extend(pool[:cnt])
    print(f'选了 {len(picked)} 个样本：{[(data["sample_id"][i], PICK_COLORS[int(labels[i])]) for i in picked]}')

    model, cfg, extra = load_checkpoint(args.ckpt, map_location=args.device)
    model.to(args.device)
    pred_pos, pred_rot, _ = model_predict(model, T, picked)
    K = meta['obs_steps']
    idx_states = image_frame_indices()

    for j, si in enumerate(picked):
        sid = str(data['sample_id'][si])
        folder = os.path.join(args.data, 'samples', sid)
        with open(os.path.join(folder, 'spec.json'), encoding='utf-8') as f:
            gt = json.load(f)
        with np.load(os.path.join(folder, 'trajectory.npz')) as z:
            qpos_true = z['qpos_primary'].astype(np.float64)[::FRAMES_PER_IMAGE]   # 73 帧
        spec = spec_from_initial_gt(gt, None)
        edge = np.array([min(b['dimensions_m']) for b in gt['blocks']])
        n = len(gt['blocks'])

        # 由预测量重建未来状态：p = p_last + Δp·e，q = q_last ⊗ exp(Δr)
        last = K - 1
        p_last = qpos_true[last, :, :3]
        q_last = qpos_true[last, :, 3:7]
        H = len(meta['pred_times'])
        qpos_pred = qpos_true.copy()
        for h in range(H):
            f = K + h
            qpos_pred[f, :n, :3] = p_last + pred_pos[j, :n, h].numpy() * edge[:, None]
            qpos_pred[f, :n, 3:7] = quat_mul(q_last[None],
                                             quat_from_rotvec(pred_rot[j, :n, h].numpy()))

        # 相机：按真值整段轨迹取景（和 render.py 同一套规则）
        allpos = qpos_true[:, :, :3]
        cxy = allpos[0, :, :2].mean(axis=0)
        dims = np.array([b['dimensions_m'] for b in gt['blocks']])
        half = 0.5 * np.hypot(dims[:, 0], dims[:, 1])
        radius = float((np.linalg.norm(allpos[:37, :, :2] - cxy, axis=-1) + half).max())
        height = float(max(b['position_m'][2] + b['dimensions_m'][2] / 2 for b in gt['blocks']))
        mj, mdata, _ = build_model(spec, substeps=8, off=max(1024, args.res))
        renderer = mujoco.Renderer(mj, height=args.res, width=args.res)
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(mj, cam)
        cam.lookat[:] = [cxy[0], cxy[1], height * 0.5]
        cam.distance = max(1.75 * height, min(3.02 * radius, 2.4 * height))
        cam.azimuth, cam.elevation = 135.0, -12.0

        frames = np.linspace(last, 36, args.cols).round().astype(int)
        tile = args.res
        canvas = Image.new('RGB', (tile * args.cols, tile * 2), 'white')
        for row, (src, tag) in enumerate(((qpos_true, 'GT'), (qpos_pred, 'pred'))):
            for c, f in enumerate(frames):
                mdata.qpos[:] = src[f].reshape(-1)
                mujoco.mj_forward(mj, mdata)
                renderer.update_scene(mdata, camera=cam)
                canvas.paste(Image.fromarray(renderer.render()), (c * tile, row * tile))
            d = ImageDraw.Draw(canvas)
            d.text((4, row * tile + 4), f'{tag}', fill=(255, 255, 0))
        renderer.close()
        out = os.path.join(args.out, f'viz_{sid}.png')
        canvas.save(out)
        print('saved', out, '  帧时刻:', [round(f / 12, 2) for f in frames], 's')


if __name__ == '__main__':
    main()
