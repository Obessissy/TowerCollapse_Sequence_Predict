r"""perceive5.py —— perceived 支线的第一层：5 视角拍照 + 背景板 + 分割自检。
这一层只做"传感器"，不做动力学。它必须能被一个**只拿到图像**的程序复现，
所以：

  * 机位固定（顶视 + 四周 4 个侧视，写死的常量），真实系统的机位是装好并标定的；
  * 机位参数（fovy / pos / xyaxes）交给下游是可以的，那是**标定**不是作弊；
    但机位里不能掺任何与这座塔有关的东西——lookat 和 distance 都写死常量。
    否则 distance ∝ 塔高 就等于直接把"层数"漏给了感知器（这一条最容易写错：
    `render.py` 里 distance 是按每座塔自动算的，那种机位不能拿来做 perceived）；
  * 场景里不放阴影（`light_castshadow=0`）：真实系统会有阴影，但这一版先把
    "测量误差"和"光照歧义"分开，阴影留作后续 nuisance；
  * 背景板 = 同一机位下的空场景渲染一次（全数据集共用 5 张），分割用差分。

为什么是这 5 个视角（不是随便凑的）
------------------------------------
一个轴对齐长方体 + 近似 yaw 有 7 个自由度 (x, y, z, w, d, h, yaw)。
  * 顶视：给最上面那块砖的 footprint → (x, y, w, d, yaw) 的 4 个面内量；
  * 4 个侧视（az = 0/90/180/270）：给**高度带**（层边界）与每层的投影宽度；
  * 地面在画面里可见 → z 是绝对可测的（不需要知道塔高）。
4 个方向的投影宽度对 (w, d, yaw) 是超定的，所以单个错误视角不会毁掉解。

输出（`<out>/`）
----------------
  rig.npz                 机位（pos[5,3] / mat[5,3,3] / fovy[5] / res），全库共用
  bg.npz                  5 张背景板
  manifest.json           sample_id 顺序 + 帧号 + 形状
  samples/<id>/views.npz  img uint8 [T, 5, H, W]
  samples/<id>/seg.json   分割自检（每帧每视角连通域个数/面积），不是感知结果

用法
----
  python perceive5.py --data ..\data\v3_scale3 --out ..\data\perc5_v3 --samples 50
  python perceive5.py --data ..\data\v3_scale3 --out ..\data\perc5_v3 --samples 50 --stats
"""
import argparse
import json
import math
import os
import sys
import time
import xml.etree.ElementTree as ET

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dataset import load_index
from render import spec_from_initial_gt
from tower_sim import build_model, image_frame_indices

# ------------------------------------------------------------------ 固定机位
# (名字, 方位角 az, 仰角 el)。**本模块的 el 是几何仰角：正数 = 机位在目标上方**。
# 注意不要照抄 `render.py` 里 MjvCamera 的 elevation（那个是浏览器视角约定，
# 负数才表示俯视）。这里相机是写进 MJCF 的显式 pos/xyaxes，几何意义必须自己对。
VIEWS = (
    ('top', 0.0, 89.0),
    ('s000', 0.0, 25.0),
    ('s090', 90.0, 25.0),
    ('s180', 180.0, 25.0),
    ('s270', 270.0, 25.0),
)
VIEW_NAMES = tuple(v[0] for v in VIEWS)

LOOKAT = (0.0, 0.0, 0.60)     # 写死：塔的几何一律不许进来
DISTANCE = 2.80               # 写死
FOVY = 45.0
RES = 320
N_VIEW = len(VIEWS)
OBS_FRAMES = 13               # 观测窗 0..1.0 s（12 fps）
N_BLOCKS_MAX = 12             # 缓存 n_max；超过就报错，别静默截断


def cam_pose(az_deg, el_deg, lookat=LOOKAT, dist=DISTANCE):
    """返回 (pos[3], xyaxes[6])。xyaxes = 相机 x 轴 + y 轴（世界系，单位向量）。

    相机看向自身 -z，+y 是像面向上方向。el<0 → 机位在上方，符合 MuJoCo 约定。
    """
    az, el = math.radians(az_deg), math.radians(el_deg)
    h = np.array([math.cos(az), math.sin(az), 0.0])
    zc = math.cos(el) * h + math.sin(el) * np.array([0.0, 0.0, 1.0])
    zc = zc / np.linalg.norm(zc)
    yc = np.array([0.0, 0.0, 1.0]) - zc[2] * zc
    yc = yc / np.linalg.norm(yc)
    xc = np.cross(yc, zc)
    pos = np.asarray(lookat, float) + dist * zc
    return pos, np.concatenate([xc, yc])


def add_cameras(xml):
    """把 5 个固定相机写进 MJCF，之后用名字渲染、用 data.cam_* 拿真外参。

    用 XML 里的 `<camera>` 而不是 MjvCamera(azimuth/elevation)：MjvCamera 的
    lookat/distance 由我们给，符号约定还得再猜一次；写进模型后 `data.cam_xpos` /
    `data.cam_xmat` 就是渲染器真正用的那套矩阵，感知器拿到的和渲染器用的是同一个。
    """
    root = ET.fromstring(xml)
    world = root.find('worldbody')
    for name, az, el in VIEWS:
        pos, xy = cam_pose(az, el)
        ET.SubElement(world, 'camera', name=name,
                      pos=' '.join(f'{v:.6f}' for v in pos),
                      xyaxes=' '.join(f'{v:.6f}' for v in xy),
                      fovy=f'{FOVY:.6f}')
    return ET.tostring(root, encoding='unicode')


def build_perc_model(spec, res=RES):
    """构建带 5 相机的模型。阴影关掉（见文件头）。"""
    import mujoco

    model, data, xml = build_model(spec, substeps=8, off=res)
    model = mujoco.MjModel.from_xml_string(add_cameras(xml))
    model.light_castshadow[:] = 0
    data = mujoco.MjData(model)
    return model, data


def rig_arrays(model):
    """从编译好的模型里取机位真值（感知器唯一被允许知道的相机信息）。"""
    import mujoco

    pos, mat = [], []
    # 相机挂在 worldbody 上，位姿与 qpos 无关，取一次 mj_forward 即可
    d = mujoco.MjData(model)
    mujoco.mj_forward(model, d)
    for cid in range(model.ncam):
        pos.append(d.cam_xpos[cid].copy())
        mat.append(d.cam_xmat[cid].reshape(3, 3).copy())
    return dict(name=np.array(VIEW_NAMES), pos=np.array(pos),
                mat=np.array(mat), fovy=model.cam_fovy.copy(),
                res=np.array([RES, RES], np.int32), lookat=np.array(LOOKAT),
                distance=np.array([DISTANCE]))


def render_views(renderer, data, qpos_frame, seg_map=None):
    """一帧 → [5, H, W, 3] uint8（seg_map 不为 None 时同时返回 [5,H,W] int16 块编号）。

    `seg_map`：geom_id → 块编号（1 起，0 = 背景）。MuJoCo 的分割渲染给 **[H,W,2]**：
    `[...,0]`=objid、`[...,1]`=objtype（5=mjOBJ_GEOM）。这是 P-0 用的"完美检测"
    （oracle 消融），**不是**我们的感知器做出来的。
    """
    import mujoco

    data.qpos[:] = np.asarray(qpos_frame).reshape(-1)
    mujoco.mj_forward(_CUR_MODEL[0], data)
    out, seg = [], []
    for name in VIEW_NAMES:
        renderer.update_scene(data, camera=name)
        out.append(renderer.render())
        if seg_map is not None:
            renderer.enable_segmentation_rendering()
            s = renderer.render()
            renderer.disable_segmentation_rendering()
            gid = s[..., 0].copy()
            is_geom = s[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
            lab = np.zeros(gid.shape, np.int16)
            m = is_geom & (gid > 0) & (gid < len(seg_map))
            lab[m] = seg_map[gid[m]]
            seg.append(lab)
    return (np.stack(out), np.stack(seg) if seg_map is not None else None)


def geom_to_block(model):
    """geom_id → 块编号（1 起）。地面属于 world body，映射成 0（背景）。"""
    out = np.zeros(model.ngeom, np.int16)
    for g in range(model.ngeom):
        b = int(model.geom_bodyid[g])
        if b > 0:
            out[g] = b           # body 0 = world；块 body 的 id 恰好是 1..n
    return out


_CUR_MODEL = [None]        # render_views 需要 model 来 mj_forward，用模块级槽位省参数


def make_bg(out_dir, res=RES):
    """空场景（0 块）在固定机位下的 5 张背景板。全库共用。"""
    import mujoco
    from PIL import Image

    spec = dict(material='wood', density=600., friction=0.5, ground_friction=0.5,
                gravity=9.81, kick=[[0.0] * 6], blocks=[])
    model, data = build_perc_model(spec, res)
    renderer = mujoco.Renderer(model, height=res, width=res)
    mujoco.mj_forward(model, data)
    bg = []
    for name in VIEW_NAMES:
        renderer.update_scene(data, camera=name)
        bg.append(renderer.render().copy())
    renderer.close()
    bg = np.stack(bg)
    np.savez_compressed(os.path.join(out_dir, 'bg.npz'), bg=bg)
    for k, name in enumerate(VIEW_NAMES):
        Image.fromarray(bg[k]).save(os.path.join(out_dir, f'bg_{name}.png'))
    return bg


# ------------------------------------------------------------------ 分割自检
def segment(img, bg, thr=14):
    """背景差分 → 前景 mask。img [5,H,W,3] uint8。返回 [5,H,W] bool。"""
    d = np.abs(img.astype(np.int16) - bg.astype(np.int16)).sum(axis=-1)
    return d > thr


def seg_stats(mask):
    """每视角的连通域统计（cv2 在就快，不在就退化成不统计）。"""
    try:
        import cv2
    except Exception:
        return None
    out = []
    for m in mask:
        n, lab, stats, _ = cv2.connectedComponentsWithStats(
            m.astype(np.uint8), connectivity=8)
        # 丢掉面积过小的（< 30 px，属于抗锯齿边缘）
        areas = [int(a) for a in stats[1:, cv2.CC_STAT_AREA] if a >= 30]
        out.append(dict(n=int(len(areas)), areas=sorted(areas, reverse=True)[:8],
                        total_px=int(m.sum())))
    return out


# ------------------------------------------------------------------ 主流程
def main():
    global RES
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True, help='源数据集目录（含 index.jsonl/samples）')
    ap.add_argument('--out', required=True, help='感知图像输出目录')
    ap.add_argument('--samples', type=int, default=50)
    ap.add_argument('--frames', type=int, default=OBS_FRAMES,
                    help='渲染前 N 个 12fps 帧（默认 13 = 观测窗 0..1.0 s）')
    ap.add_argument('--res', type=int, default=RES)
    ap.add_argument('--stats', action='store_true', help='顺便算分割自检并打印')
    ap.add_argument('--seg', action='store_true',
                    help='同时存每块实例 mask（P-0 的 oracle 检测，报告里必须标注）')
    ap.add_argument('--seed', type=int, default=0, help='挑哪些样本（按 seed 排序后取前 N）')
    ap.add_argument('--id-file', default=None,
                    help='只渲染这个 json 里列出的 sample_id（比如 splits 的 test 列表）')
    args = ap.parse_args()

    import mujoco

    root = os.path.abspath(args.data)
    RES = args.res
    out_root = os.path.abspath(args.out)
    os.makedirs(os.path.join(out_root, 'samples'), exist_ok=True)

    rows = load_index(root)
    if args.id_file:
        with open(args.id_file, encoding='utf-8') as f:
            want = json.load(f)
        if isinstance(want, dict):
            want = want.get('test') or want.get('val') or next(iter(want.values()))
        want = set(str(s) for s in want)
        rows = [r for r in rows if r['sample_id'] in want]
        print(f'[perceive5] id-file 命中 {len(rows)} 个样本')
    if args.seed:
        rows = rows[args.seed:]
    rows = rows[:args.samples]
    for r in rows:
        if int(r.get('n_blocks') or 0) > N_BLOCKS_MAX:
            raise SystemExit(f'{r["sample_id"]} 有 {r["n_blocks"]} 块 > n_max={N_BLOCKS_MAX}')

    t0 = time.perf_counter()
    if not os.path.exists(os.path.join(out_root, 'bg.npz')):
        bg = make_bg(out_root, args.res)
        print(f'[perceive5] 背景板已写入 {out_root}/bg.npz')
    else:
        bg = np.load(os.path.join(out_root, 'bg.npz'))['bg']

    idx = image_frame_indices()[:args.frames]
    all_stats = {}
    for i, row in enumerate(rows):
        sid = row['sample_id']
        folder = os.path.join(root, 'samples', sid)
        with open(os.path.join(folder, 'spec.json'), encoding='utf-8') as f:
            gt = json.load(f)
        with np.load(os.path.join(folder, 'trajectory.npz')) as z:
            qpos = z['qpos_primary'].astype(np.float64)

        spec = spec_from_initial_gt(gt, None)
        model, data = build_perc_model(spec, args.res)
        if i == 0:
            np.savez_compressed(os.path.join(out_root, 'rig.npz'), **rig_arrays(model))
        _CUR_MODEL[0] = model
        renderer = mujoco.Renderer(model, height=args.res, width=args.res)

        g2b = geom_to_block(model) if args.seg else None
        imgs = np.zeros((len(idx), N_VIEW, args.res, args.res, 3), np.uint8)
        segs = np.zeros((len(idx), N_VIEW, args.res, args.res), np.int16) if args.seg else None
        st = []
        for t, s in enumerate(idx):
            imgs[t], seg_t = render_views(renderer, data, qpos[s], g2b)
            if args.seg:
                segs[t] = seg_t
            if args.stats:
                st.append(seg_stats(segment(imgs[t], bg)))
        renderer.close()

        d = os.path.join(out_root, 'samples', sid)
        os.makedirs(d, exist_ok=True)
        np.savez_compressed(os.path.join(d, 'views.npz'), img=imgs)
        if args.seg:
            np.savez_compressed(os.path.join(d, 'seg.npz'), obj=segs)
        if args.stats:
            all_stats[sid] = dict(n_blocks=int(row['n_blocks']), frames=st)
            with open(os.path.join(d, 'segstats.json'), 'w', encoding='utf-8') as f:
                json.dump(all_stats[sid], f, ensure_ascii=False)

        if (i + 1) % 5 == 0 or i == 0:
            el = time.perf_counter() - t0
            print(f'[{i + 1}/{len(rows)}] {el:.1f}s  '
                  f'eta={el / (i + 1) * (len(rows) - i - 1):.0f}s', flush=True)

    manifest = dict(data=root, n_samples=len(rows), frames=int(args.frames),
                    frame_idx=[int(v) for v in idx], views=list(VIEW_NAMES),
                    res=int(args.res), n_blocks_max=N_BLOCKS_MAX,
                    sample_ids=[r['sample_id'] for r in rows])
    with open(os.path.join(out_root, 'manifest.json'), 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=1)

    print(f'[perceive5] done: {len(rows)} 样本 × {len(idx)} 帧 × {N_VIEW} 视角 '
          f'@ {args.res}px in {time.perf_counter() - t0:.0f}s')

    if args.stats and all_stats:
        # 只看第 0 帧：顶视应该 1 个连通域（塔本体）/ 侧视 1-3 个（staircase 可能断开）
        print('\n[分割自检] frame0  每视角连通域个数（顶视 / 4 个侧视）')
        bad = 0
        for sid, v in list(all_stats.items())[:40]:
            ns = [s['n'] for s in v['frames'][0]]
            flag = '' if 1 <= ns[0] <= 3 else '  <- 顶视异常'
            bad += bool(flag)
            print(f'  {sid}  n_blocks={v["n_blocks"]:2d}  {ns}{flag}')
        print(f'[分割自检] 顶视连通域不在 [1,3] 的样本数 = {bad}/{min(40, len(all_stats))}')


if __name__ == '__main__':
    main()
