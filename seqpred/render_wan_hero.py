"""render_wan_hero.py —— WAN 探针的变体 B：**开阴影 + 加地面**，给模型可用的深度线索。

变体 A（`make_wan_cond2.py`）是忠实版：无阴影、白底、全同色。看着像"叠在一起的有色纸片"，
几乎没有 3D 线索。变体 B 保留同样的几何与机位，只加物理世界本来就有的东西：
  * 地面（视觉上的承托与阴影接收面）
  * 阴影（唯一的深度/接触线索）

这不是作弊：我们测的是"视频模型能不能学会这个域"，输入怎么渲染本来就是自由选择。
A 失败而 B 成功 → 结论是"视觉线索不足"，不是"WAN 不行"，且 B 可以继续推进。

裁框沿用变体 A 算好的（同一套几何、同一机位，框完全一致），保证 A/B 只差光照。
"""
import argparse
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent / 'data'


def add_floor(xml, rgba='0.62 0.62 0.64 1'):
    root = ET.fromstring(xml)
    world = root.find('worldbody')
    ET.SubElement(world, 'geom', name='wan_floor', type='plane',
                  size='4 4 0.05', pos='0 0 0', rgba=rgba,
                  contype='0', conaffinity='0')   # 只做视觉，不参与碰撞
    return ET.tostring(root, encoding='unicode')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--perc', default=str(ROOT / 'perc640_probe'))
    ap.add_argument('--out', default=str(ROOT / 'wan_probe'))
    ap.add_argument('--data', default=str(ROOT / 'v3_scale3'))
    ap.add_argument('--size', type=int, default=512)
    ap.add_argument('--res', type=int, default=640)
    ap.add_argument('--view', type=int, default=0)
    ap.add_argument('--frame', type=int, default=12)
    a = ap.parse_args()

    import mujoco
    from PIL import Image
    import perceive5 as P
    from tower_sim import build_model

    man = json.loads((Path(a.out) / 'manifest_hero.json').read_text(encoding='utf-8'))
    crops = {m['sid']: m['crop'] for m in man['samples']}
    perc = Path(a.perc)
    sids = sorted(crops)
    out = Path(a.out)
    print(f'[heroB] {len(sids)} 个样本，res={a.res}，阴影开、加地面')

    for sid in sids:
        d = perc / 'samples' / sid
        spec_path = Path(a.data) / 'samples' / sid / 'spec.json'
        with open(spec_path, encoding='utf-8') as f:
            gt = json.load(f)
        spec = P.spec_from_initial_gt(gt, None)     # 数据集 spec → 仿真 spec（同 perceive5）
        qpos = np.load(Path(a.data) / 'samples' / sid / 'trajectory.npz')['qpos_primary']
        frames = qpos[::5]                      # 73 帧（12 fps）

        model, _data, xml = build_model(spec, substeps=8, off=a.res)
        xml = add_floor(P.add_cameras(xml))
        model = mujoco.MjModel.from_xml_string(xml)
        # **不**清零 light_castshadow —— 这正是变体 B 与 A 的唯一差别之一
        data = mujoco.MjData(model)
        P._CUR_MODEL[0] = model
        renderer = mujoco.Renderer(model, height=a.res, width=a.res)
        try:
            imgs = P.render_views(renderer, data, frames[a.frame])
        finally:
            renderer.close()

        x0, y0, x1, y1 = crops[sid]
        arr = np.asarray(imgs[a.view], dtype=np.uint8)
        while arr.ndim > 3:                 # render_views 有时会带多余的前导维
            arr = arr[0]
        im = Image.fromarray(np.ascontiguousarray(arr))
        im = im.crop((x0, y0, x1, y1)).resize((a.size, a.size), Image.LANCZOS)
        im.save(out / f'{sid}_heroB512.png')
        print(f'  {sid} ok  shape={arr.shape}  ')
    shutil_end = None

    print(f'[heroB] 完成 → {out}\\<sid>_heroB512.png')


if __name__ == '__main__':
    main()
