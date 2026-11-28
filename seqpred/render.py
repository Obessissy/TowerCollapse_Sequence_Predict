"""把已保存的 qpos 轨迹重放成图像序列（12 fps，73 帧）。

不重新仿真：直接 set qpos -> mj_forward -> render，保证图像与轨迹严格对应。

用法：
    python render.py --data data/v1 --samples 200 --res 256
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import load_index
from tower_sim import build_model, image_frame_indices


def spec_from_initial_gt(gt, mass):
    prof = gt['physical_profile']
    return dict(
        material=prof['material'], density=prof['density_kg_m3'],
        friction=prof['block_friction'], ground_friction=prof['ground_friction'],
        gravity=gt['gravity_m_s2'], kick=[[0.0] * 6],
        blocks=[dict(id=b['id'], dims=list(b['dimensions_m']),
                     pos=list(b['position_m']), yaw=b['yaw_rad'])
                for b in gt['blocks']],
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--samples', type=int, default=200)
    ap.add_argument('--res', type=int, default=256)
    ap.add_argument('--stride', type=int, default=1, help='大于1时只保存每 stride 帧')
    ap.add_argument('--frames', type=int, default=0,
                    help='只渲染前 N 帧（0=全部 73 帧）。主窗口改成 0-3 s 时用 --frames 37')
    args = ap.parse_args()

    import mujoco

    root = os.path.abspath(args.data)
    rows = load_index(root)[:args.samples]
    idx = image_frame_indices()[::args.stride]
    if args.frames:
        idx = idx[:args.frames]
    t0 = time.perf_counter()

    for i, row in enumerate(rows):
        folder = os.path.join(root, 'samples', row['sample_id'])
        with open(os.path.join(folder, 'spec.json'), encoding='utf-8') as f:
            gt = json.load(f)
        with np.load(os.path.join(folder, 'trajectory.npz')) as z:
            qpos = z['qpos_primary']
        spec = spec_from_initial_gt(gt, None)
        model, data, _ = build_model(spec, substeps=8, off=max(1024, args.res))

        # 必须每个样本重建 Renderer：mjv_updateScene 用的是 Renderer 构造时绑定的
        # model，共用一个 renderer 会让所有样本都用第一个样本的几何和材质（曾经的 bug：
        # 200 个样例全渲染成木色、块形也是第一个样本的）。
        renderer = mujoco.Renderer(model, height=args.res, width=args.res)

        dims = np.array([b['dimensions_m'] for b in gt['blocks']], dtype=float)
        half_diag = 0.5 * np.hypot(dims[:, 0], dims[:, 1])
        pos6 = qpos[idx][:, :, :3]                       # [T, n, 3] 6 s 内所有位置
        cxy = pos6[0, :, :2].mean(axis=0)
        # 水平半径：整段时间里离塔中心最远的那块（含块自身半对角线）
        radius = float((np.linalg.norm(pos6[:, :, :2] - cxy[None, None], axis=-1)
                        + half_diag[None]).max())
        height = float(max(b['position_m'][2] + b['dimensions_m'][2] / 2 for b in gt['blocks']))
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultFreeCamera(model, cam)
        cam.lookat[:] = [cxy[0], cxy[1], height * 0.50]
        # tan(fovy/2)=tan(22.5°)=0.4142；纵向拟合 1.75·H 时塔占画面约 69%，横向 3.02·R
        # 给 25% 余量。塌塔按碎块范围自动拉远，但设上限 2.4·H（避免塔只剩一小块，
        # 画面尺度不统一本身就是个 nuisance）。
        cam.distance = max(1.75 * height, min(3.02 * radius, 2.4 * height))
        # 视角微抖：避免视觉分支把"唯一的机位"背下来（由样本序号决定，可复现）
        rng = np.random.default_rng(1234 + i)
        cam.azimuth = 135.0 + float(rng.uniform(-12, 12))
        cam.elevation = -12.0 + float(rng.uniform(-4, 4))

        out_dir = os.path.join(folder, 'frames')
        os.makedirs(out_dir, exist_ok=True)
        from PIL import Image
        for k, state_idx in enumerate(idx):
            data.qpos[:] = qpos[state_idx].reshape(-1)
            mujoco.mj_forward(model, data)
            renderer.update_scene(data, camera=cam)
            Image.fromarray(renderer.render()).save(
                os.path.join(out_dir, f'{k:05d}.png'), optimize=False, compress_level=1)
        renderer.close()
        if (i + 1) % 25 == 0:
            el = time.perf_counter() - t0
            print(f'[{i + 1}/{len(rows)}] {el:.0f}s eta={el / (i + 1) * (len(rows) - i - 1):.0f}s',
                  flush=True)

    print(f'done: {len(rows)} samples x {len(idx)} frames at {args.res}px '
          f'in {time.perf_counter() - t0:.0f}s')


if __name__ == '__main__':
    main()
