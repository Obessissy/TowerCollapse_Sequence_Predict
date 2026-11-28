"""make_wan_lora_data.py —— 导出 Wan LoRA 微调用的「图像→视频」数据（变体 B 光照）。

**先想清楚任务形状**：我们的任务是"看 13 帧，预测后面 60 帧"。Wan 的 I2V 只吃**一张**
条件图，所以只能这样映射：
  * 条件图 = 观测窗口的最后一帧（第 12 帧，0.92 s）
  * 目标视频 = 紧接其后的 49 帧（13..61 帧 = 1.08–5.0 s）
这样训练出来的模型语义上就是"给定当前画面，续写未来 5 秒"，和我们的任务对齐。

帧数取 **49**（Wan 要求 4k+1）。分辨率 512²，光照同变体 B（阴影 + 地面），
因为变体 A（无阴影、纯白底）几乎没有深度线索，我们已经在探针里验证过这一点。

输出（框架无关，适配 diffusers / finetrainers / musubi 等主流 Wan 训练器）：
    <out>/clips/<sid>/frame_000.png ...  目标视频逐帧（RGB，res×res）
    <out>/cond/<sid>.png                 条件图（第 12 帧，同尺寸）
    <out>/metadata.csv                   file_name,cond_file,prompt,n_frames,fps,res
    <out>/dataset_info.json              fps/帧数/分辨率/提示词，便于脚本读取

**体积预警**：49 帧 PNG 每条约 1–3 MB，300 个样本约 0.5–1 GB。要在远端训练，
建议先 `--n 300` 试水，或加 `--mp4`（需 imageio-ffmpeg）。

用法：
    python make_wan_lora_data.py --n 300 --frames 49 --start 13 --res 512
"""
import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent / 'data'
PROMPT = ('a tower of tan wooden blocks standing on a light grey floor, '
          'fixed camera, the blocks topple and collapse, simple flat shading')


def union_bbox(rig, view, qpos_frames, spec, pad=1.6, res=640):
    """用 GT 位姿把全部帧的块角点投影到该视角，取并集包围盒（比逐帧分割省得多）。

    裁框必须**在时间上固定**：否则相机跟着塔动，视频里就会出现"镜头平移"的伪运动，
    而我们的真实机位是死的。
    """
    import perc_geom as G
    xs, ys = [], []
    blocks = spec['blocks']
    # blocks 的位姿来自 qpos：每块 7 个数（3 位置 + 4 四元数）
    for qf in qpos_frames:
        for i in range(len(blocks)):
            p = qf[i][:3]
            uv, z = G.project(np.asarray(p)[None, :], rig, view)
            if z[0] > 0:
                xs.append(uv[0, 0]); ys.append(uv[0, 1])
    if not xs:
        return 0, 0, res, res
    cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
    half = max(max(xs) - min(xs), max(ys) - min(ys)) * pad / 2
    half = max(half, 24)
    x0 = int(max(0, round(cx - half))); x1 = int(min(res, round(cx + half)))
    y0 = int(max(0, round(cy - half))); y1 = int(min(res, round(cy + half)))
    # 保证正方形，避免后续 resize 变形
    s = min(x1 - x0, y1 - y0)
    return x0, y0, x0 + s, y0 + s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', nargs='+', default=[str(ROOT / 'v3_scale3')])
    ap.add_argument('--out', default=str(ROOT / 'wan_lora'))
    ap.add_argument('--n', type=int, default=300)
    ap.add_argument('--start', type=int, default=13, help='目标视频起始帧（默认紧接观测窗口）')
    ap.add_argument('--frames', type=int, default=49, help='目标帧数，须为 4k+1')
    ap.add_argument('--res', type=int, default=512)
    ap.add_argument('--render-res', type=int, default=640)
    ap.add_argument('--view', type=int, default=0)
    ap.add_argument('--fps', type=float, default=12.0)
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()

    if (a.frames - 1) % 4 != 0:
        raise SystemExit(f'--frames 必须是 4k+1（Wan 要求），当前 {a.frames}')

    import mujoco
    from PIL import Image
    import perceive5 as P
    from tower_sim import build_model
    from render_wan_hero import add_floor

    out = Path(a.out)
    (out / 'clips').mkdir(parents=True, exist_ok=True)
    (out / 'cond').mkdir(parents=True, exist_ok=True)

    rows_all = []
    for root in a.data:
        root = Path(root)
        with open(root / 'index.jsonl', encoding='utf-8') as f:
            idx = [json.loads(l) for l in f if l.strip()]
        idx = [r for r in idx if r.get('status') == 'ok']
        idx.sort(key=lambda r: r.get('seed', 0))
        rows_all += [(root, r) for r in idx]
    rows_all = rows_all[:a.n]
    print(f'[lora] {len(rows_all)} 个样本，目标 {a.frames} 帧 @ {a.res}px，'
          f'条件=第 {a.start - 1} 帧，目标={a.start}..{a.start + a.frames - 1}')

    meta, t0, skipped = [], time.perf_counter(), 0
    for k, (root, row) in enumerate(rows_all):
        sid = row['sample_id']
        folder = root / 'samples' / sid
        try:
            with open(folder / 'spec.json', encoding='utf-8') as f:
                gt = json.load(f)
            qpos = np.load(folder / 'trajectory.npz')['qpos_primary']
        except Exception:
            skipped += 1
            continue
        frames_all = qpos[::5]                       # 73 帧 @12fps
        need = a.start + a.frames
        if frames_all.shape[0] < need:
            skipped += 1
            continue

        spec = P.spec_from_initial_gt(gt, None)
        model, _d, xml = build_model(spec, substeps=8, off=a.render_res)
        xml = add_floor(P.add_cameras(xml))
        model = mujoco.MjModel.from_xml_string(xml)
        data = mujoco.MjData(model)
        P._CUR_MODEL[0] = model
        rig = P.rig_arrays(model)

        x0, y0, x1, y1 = union_bbox(rig, a.view, frames_all[::3], spec,
                                    pad=1.6, res=a.render_res)
        renderer = mujoco.Renderer(model, height=a.render_res, width=a.render_res)
        try:
            def render(fi):
                imgs = P.render_views(renderer, data, frames_all[fi])
                arr = np.asarray(imgs[a.view], dtype=np.uint8)
                while arr.ndim > 3:
                    arr = arr[0]
                im = Image.fromarray(np.ascontiguousarray(arr))
                return im.crop((x0, y0, x1, y1)).resize((a.res, a.res), Image.LANCZOS)

            render(a.start - 1).save(out / 'cond' / f'{sid}.png')
            cd = out / 'clips' / sid
            cd.mkdir(parents=True, exist_ok=True)
            for j in range(a.frames):
                render(a.start + j).save(cd / f'frame_{j:03d}.png')
        finally:
            renderer.close()

        meta.append(dict(file_name=f'clips/{sid}', cond_file=f'cond/{sid}.png',
                         prompt=PROMPT, n_frames=a.frames, fps=a.fps, res=a.res))
        if (k + 1) % 20 == 0:
            el = time.perf_counter() - t0
            print(f'  {k + 1}/{len(rows_all)}  {el:.0f}s  '
                  f'eta={el / (k + 1) * (len(rows_all) - k - 1):.0f}s', flush=True)

    with open(out / 'metadata.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=list(meta[0]))
        w.writeheader()
        w.writerows(meta)
    (out / 'dataset_info.json').write_text(json.dumps(dict(
        n_clip=len(meta), frames=a.frames, fps=a.fps, res=a.res,
        cond_offset=-1, target_start=a.start, view=a.view,
        lighting='variant B (shadows + floor)', prompt=PROMPT,
        skipped=skipped), ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'[lora] {len(meta)} 条 clip → {out}（跳过 {skipped}），'
          f'耗时 {time.perf_counter() - t0:.0f}s')


if __name__ == '__main__':
    main()
