"""render_wan_side.py —— 侧视 + 地板 + 站立帧，给 WAN 的条件图。

针对两个实测问题（见对话记录）：
  1. 原来的条件图仰角 25°、塔已塌平，画面几乎全是**顶面**的大片平板，
     看不出立体结构；
  2. 地板只露出一小块灰，模型没有"地面在哪"的锚点，于是把块当成悬浮物往下掉；
  3. 用的是第 12 帧，塔那时已经塌完，喂给模型的是残局而不是"一座塔"。

改法：
  * 仰角默认 8°（近乎平视）→ 露出侧立面；
  * 收紧取景并直接渲染成 704x1280 竖版，让地板占下方约 1/3；
  * 条件帧默认 0（塔仍站立）。

用单独的相机（名字 wan），**不动感知机位**——那 5 个相机的参数是刻意冻结的。

用法：
    python render_wan_side.py --n 4 --frame 0 --el 8 --out ..\\data\\wan_side
"""
import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent / 'data'
W, H = 704, 1280          # ti2v-5B 只接受 704*1280 / 1280*704


def patch_xml(xml, cam_pos, cam_xy, fovy, el):
    """加地面 + 一个自定义相机。地面用深一点的灰，和块拉开对比。

    地面放在 **z = -0.003**：build_model 自己的地面也在 z=0，两块共面会 z-fighting，
    实测就是画面上大片水平条纹的来源。
    """
    root = ET.fromstring(xml)
    world = root.find('worldbody')
    ET.SubElement(world, 'geom', name='wan_floor', type='plane',
                  size='6 6 0.05', pos='0 0 -0.003', rgba='0.68 0.68 0.70 1',
                  contype='0', conaffinity='0')
    ET.SubElement(world, 'camera', name='wan',
                  pos=' '.join(f'{v:.6f}' for v in cam_pos),
                  xyaxes=' '.join(f'{v:.6f}' for v in cam_xy),
                  fovy=f'{fovy:.6f}')
    return ET.tostring(root, encoding='unicode')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=str(ROOT / 'v3_scale3'))
    ap.add_argument('--out', default=str(ROOT / 'wan_side'))
    ap.add_argument('--n', type=int, default=4)
    ap.add_argument('--frame', type=int, default=0)
    ap.add_argument('--el', type=float, default=8.0, help='相机仰角（度），越小越接近平视')
    ap.add_argument('--dist', type=float, default=1.9)
    ap.add_argument('--lookat-z', type=float, default=0.42)
    ap.add_argument('--fovy', type=float, default=45.0)
    a = ap.parse_args()

    import mujoco
    from PIL import Image
    import perceive5 as P
    from tower_sim import build_model

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    root = Path(a.data)
    with open(root / 'index.jsonl', encoding='utf-8') as f:
        idx = [json.loads(l) for l in f if l.strip()]
    idx = [r for r in idx if r.get('status') == 'ok']
    idx.sort(key=lambda r: r.get('seed', 0))
    idx = idx[:a.n]

    pos_c, xy_c = P.cam_pose(0.0, a.el, lookat=(0.0, 0.0, a.lookat_z), dist=a.dist)
    print(f'[side] el={a.el} dist={a.dist} lookat_z={a.lookat_z} frame={a.frame} '
          f'res={W}x{H}')

    man = []
    for i, row in enumerate(idx):
        sid = row['sample_id']
        folder = root / 'samples' / sid
        with open(folder / 'spec.json', encoding='utf-8') as f:
            gt = json.load(f)
        qpos = np.load(folder / 'trajectory.npz')['qpos_primary']
        spec = P.spec_from_initial_gt(gt, None)

        model, _d, xml = build_model(spec, substeps=8, off=max(W, H))
        xml = patch_xml(xml, pos_c, xy_c, a.fovy, a.el)
        model = mujoco.MjModel.from_xml_string(xml)
        # 阴影贴图分辨率调高（数值越小越细），压掉掠射角下的阴影走样条纹
        try:
            model.vis.map.shadow = 0.03
        except Exception:
            pass
        data = mujoco.MjData(model)
        mujoco.mj_forward(model, data)

        frames = qpos[::5]
        fi = min(a.frame, frames.shape[0] - 1)
        data.qpos[:] = np.asarray(frames[fi]).reshape(-1)
        mujoco.mj_forward(model, data)

        renderer = mujoco.Renderer(model, height=H, width=W)
        try:
            renderer.update_scene(data, camera='wan')
            img = renderer.render().copy()
        finally:
            renderer.close()

        Image.fromarray(np.ascontiguousarray(img)).save(out / f'{sid}_side.png')
        # 顺便记录该帧塔的位移，方便判断这个样本是"还没动"还是"已经塌了"
        e = float(np.min(gt['edge'] if 'edge' in gt else
                         [min(b['dimensions_m']) for b in gt['blocks']]))
        disp = float(np.linalg.norm(frames[fi][:, :3] - frames[0][:, :3],
                                    axis=-1).max() / e)
        man.append(dict(sid=sid, frame=int(fi), n_blocks=len(gt['blocks']),
                        disp_at_cond=round(disp, 3)))
        print(f'  {sid} 块数={len(gt["blocks"])} 该帧位移={disp:.3f} edge')

    (out / 'manifest_side.json').write_text(json.dumps(dict(
        el=a.el, dist=a.dist, lookat_z=a.lookat_z, fovy=a.fovy,
        w=W, h=H, frame=a.frame, samples=man), ensure_ascii=False, indent=2),
        encoding='utf-8')
    print(f'[side] {len(man)} 张 → {out}\\<sid>_side.png')


if __name__ == '__main__':
    main()
