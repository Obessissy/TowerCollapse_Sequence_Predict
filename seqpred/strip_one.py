"""给报告用：把指定样本渲成一条"时间轴胶片"（一张图看完整倒塌过程）。

用法：
    python strip_one.py --data ../data/v4_big --sid tc_306153 \
        --times 0 0.5 1 2 4 6 --out ../runs/report/tower_complex_strip.png
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from render import spec_from_initial_gt
from tower_sim import build_model, STATE_FPS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--sid', required=True)
    ap.add_argument('--times', nargs='+', type=float,
                    default=[0, 0.5, 1, 2, 4, 6])
    ap.add_argument('--res', type=int, default=320)
    ap.add_argument('--out', default='../runs/report/tower_complex_strip.png')
    ap.add_argument('--title', default='')
    args = ap.parse_args()

    import mujoco
    from PIL import Image, ImageDraw

    folder = os.path.join(args.data, 'samples', args.sid)
    with open(os.path.join(folder, 'spec.json'), encoding='utf-8') as f:
        gt = json.load(f)
    with np.load(os.path.join(folder, 'trajectory.npz')) as z:
        qpos = z['qpos_primary']

    spec = spec_from_initial_gt(gt, None)
    model, data, _ = build_model(spec, substeps=8, off=max(1024, args.res))
    renderer = mujoco.Renderer(model, height=args.res, width=args.res)

    idx_all = [int(round(t * STATE_FPS)) for t in args.times]
    dims = np.array([b['dimensions_m'] for b in gt['blocks']], dtype=float)
    half_diag = 0.5 * np.hypot(dims[:, 0], dims[:, 1])
    pos = qpos[idx_all][:, :, :3]                       # [T, n, 3]
    cxy = pos[:, :, :2].reshape(-1, 2).mean(axis=0)     # 用全程像素质心，而不是只看 t=0
    radius = float((np.linalg.norm(pos[:, :, :2] - cxy[None, None], axis=-1)
                    + half_diag[None]).max())
    height = float(max(b['position_m'][2] + b['dimensions_m'][2] / 2
                       for b in gt['blocks']))
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, cam)
    # 视线中心压低到塔高 35%：塌完以后块都躺在地上，只看塔身会把地面切掉
    cam.lookat[:] = [cxy[0], cxy[1], height * 0.35]
    # 比单帧渲染再远 15%，给"块朝镜头方向飞"留余量
    cam.distance = 1.15 * max(1.9 * height, min(3.1 * radius, 2.4 * height))
    cam.azimuth, cam.elevation = 135.0, -12.0

    tiles = []
    for k, si in enumerate(idx_all):
        data.qpos[:] = qpos[si].reshape(-1)
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera=cam)
        img = Image.fromarray(renderer.render())
        d = ImageDraw.Draw(img)
        d.rectangle([0, 0, 86, 22], fill=(0, 0, 0))
        d.text((6, 5), f't={args.times[k]:g}s', fill=(255, 255, 255))
        tiles.append(img)
    renderer.close()

    w, h = tiles[0].size
    pad = 6
    head = 30 if args.title else 0
    sheet = Image.new('RGB', (len(tiles) * w + (len(tiles) - 1) * pad, h + head),
                      (255, 255, 255))
    if args.title:
        ImageDraw.Draw(sheet).text((8, 8), args.title.encode('utf-8').decode('utf-8'),
                                   fill=(0, 0, 0))
    for k, t in enumerate(tiles):
        sheet.paste(t, (k * (w + pad), head))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    sheet.save(args.out)
    print(f'saved {os.path.abspath(args.out)}  ({sheet.size[0]}x{sheet.size[1]})')


if __name__ == '__main__':
    main()
