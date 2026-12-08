r"""viz_v9_compare_gif.py -- 生成 v9 13 家族测试集上「微调前 vs 方案 A vs 方案 B」多栏对照 GIF 与 6 格拼图。

特性：
- 支持完整 3D 四元数（quat_wxyz），适配全部 13 个 v9 家族；
- 特征提取直接复用 seqdata.py（与 eval_v9_mujoco.py 逐位一致）；
- 支持 --auto-pick 自动从封存测试集挑选最具代表性的 3 个案例：
    1) 留出家族大转角倒塌（corbel_arch / inverted_pedestal / mobile_balance）
    2) space_truss 360° 环形立柱（检验纯全局对齐救不了的局部旋转等变）
    3) 多柱稳定塔（展示微调前稳定漂移 vs 微调后纹丝不动）
- 输出到 work/viz/v9_compare_*.gif 与 work/viz/sheet_v9_compare_*.png。

用法：
    python viz_v9_compare_gif.py --auto-pick \
        --ckpts Base=runs/v5tall6_base/best.pt \
                A_SO2=runs/v5tall6_so2/best.pt \
                B_SO2_v9=runs/v5tall6_so2_v9seen/best.pt
"""
import argparse
import json
import math
import os
import sys

import mujoco
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import binary_dilation, binary_erosion
from scipy.spatial.transform import Rotation

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SEQ = HERE
sys.path.insert(0, SEQ)

from block_transformer import load_checkpoint
from generate_v9_mujoco import build_mjcf
from seqdata import (
    FRAMES_PER_IMAGE,
    IMAGE_FPS,
    observation_features,
    quat_mul,
    static_features,
    structure_features,
)

OUT_DIR = os.path.join(ROOT, 'viz')
RES = 320
BLUE = np.array([62, 118, 200], float)
PANEL_COLORS = [
    np.array([218, 68, 55], float),    # Base: 红
    np.array([230, 145, 35], float),   # Plan A: 橙
    np.array([38, 168, 86], float),    # Plan B: 绿
    np.array([148, 86, 198], float),   # 备用: 紫
]


def load_font(size=15):
    for name in ('msyh.ttc', 'simhei.ttf', 'simsun.ttc'):
        p = os.path.join('C:/Windows/Fonts', name)
        if os.path.exists(p):
            return ImageFont.truetype(p, size)
    return ImageFont.load_default()


def quat_from_rotvec_wxyz(rv):
    """[n,3] 旋转向量 -> [n,4] 四元数 (w,x,y,z)。"""
    q_xyzw = Rotation.from_rotvec(np.asarray(rv, dtype=np.float64)).as_quat()
    return np.column_stack([q_xyzw[:, 3], q_xyzw[:, 0], q_xyzw[:, 1], q_xyzw[:, 2]])


def overlay_mask(base, mask, edge_rgb, fill=0.20, edge_w=2):
    out = base.astype(float).copy()
    out[mask] = (1.0 - fill) * out[mask] + fill * edge_rgb[None]
    edge = mask & ~binary_erosion(mask)
    for _ in range(edge_w):
        edge = binary_dilation(edge)
    out[edge] = edge_rgb[None]
    return np.clip(out, 0, 255).astype(np.uint8)


def tint_blocks(model, colour):
    for g in range(model.ngeom):
        if int(model.geom_bodyid[g]) > 0:
            model.geom_rgba[g] = [colour[0] / 255.0, colour[1] / 255.0, colour[2] / 255.0, 1.0]


def camera_for_tower(model, xyz_seq, zoom=1.08):
    """xyz_seq: [T, n, 3]。按整段 0–3s 包络自动取景，确保塔倒塌后仍在视野内。"""
    pts0 = xyz_seq[0]
    pts_all = xyz_seq.reshape(-1, 3)
    cxy = pts0[:, :2].mean(axis=0)
    h0 = max(float(pts0[:, 2].max()) + 0.15, 0.5)
    rad = float(np.linalg.norm(pts_all[:, :2] - cxy[None], axis=-1).max()) + 0.18
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, cam)
    cam.lookat[:] = [cxy[0], cxy[1], h0 * 0.45]
    cam.distance = zoom * max(2.0 * h0, min(3.1 * rad, 3.4 * h0))
    cam.azimuth = 135.0
    cam.elevation = -16.0
    return cam


def render_frame(model, data, renderer, qpos_frame, cam):
    data.qpos[:] = np.asarray(qpos_frame, dtype=np.float64).reshape(-1)
    mujoco.mj_forward(model, data)
    renderer.update_scene(data, camera=cam)
    img = renderer.render().copy()

    renderer.enable_segmentation_rendering()
    renderer.update_scene(data, camera=cam)
    seg = renderer.render().copy()
    renderer.disable_segmentation_rendering()
    gid, otype = seg[..., 0], seg[..., 1]
    is_geom = otype == int(mujoco.mjtObj.mjOBJ_GEOM)
    mask = np.zeros(gid.shape, dtype=bool)
    valid = is_geom & (gid >= 0) & (gid < model.ngeom)
    if valid.any():
        mask[valid] = model.geom_bodyid[gid[valid]] > 0
    return img, mask


def predict_sample(model, cfg, spec, qpos12, device):
    """从单样本 spec + qpos12[0..36] 推理，返回预测轨迹 qpos_pred[37,n,7] 及逐帧误差 err[37]。"""
    blocks = spec['blocks']
    n = len(blocks)
    edge = np.array([min(b['dimensions_m']) for b in blocks], dtype=np.float64)
    st = static_features(spec)[:, :cfg.n_static]
    _, adj, efeat = structure_features(spec)
    obs = observation_features(qpos12[:13], edge)

    st_t = torch.from_numpy(st[None]).float().to(device)
    obs_t = torch.from_numpy(obs[None]).float().to(device)
    mask_t = torch.ones((1, n), dtype=torch.bool, device=device)
    adj_t = torch.from_numpy(adj[None]).bool().to(device)
    ef_t = torch.from_numpy(efeat[None]).float().to(device)

    model.eval()
    with torch.no_grad():
        out = model(st_t, obs_t, mask_t, adj_t, ef_t)
    dp = out['pos'][0].cpu().numpy().transpose(1, 0, 2)    # [24, n, 3]
    dr = out['rot'][0].cpu().numpy().transpose(1, 0, 2)    # [24, n, 3]
    prob = float(torch.sigmoid(out['logits'][0]).item()) if 'logits' in out else None

    qpos_pred = qpos12[:37].copy()
    p12 = qpos12[12, :, :3]
    q12 = qpos12[12, :, 3:7]
    for h in range(24):
        qpos_pred[13 + h, :, :3] = p12 + dp[h] * edge[:, None]
        qpos_pred[13 + h, :, 3:7] = quat_mul(q12, quat_from_rotvec_wxyz(dr[h]))

    err = np.linalg.norm(qpos_pred[:, :, :3] - qpos12[:37, :, :3], axis=-1) / edge[None, :]
    err_per_frame = err.mean(axis=1)                       # [37]
    return qpos_pred, err_per_frame, prob


def add_header(img_arr, text, fnt, bg=(248, 249, 252), fg=(20, 20, 20)):
    im = Image.fromarray(img_arr).convert('RGB')
    out = Image.new('RGB', (im.width, im.height + 28), bg)
    out.paste(im, (0, 28))
    d = ImageDraw.Draw(out)
    d.text((6, 5), text, fill=fg, font=fnt)
    return out


def render_comparison(data_root, sid, models_info, out_stem, device):
    folder = os.path.join(data_root, 'samples', sid)
    with open(os.path.join(folder, 'spec.json'), encoding='utf-8') as f:
        spec = json.load(f)
    with open(os.path.join(folder, 'labels.json'), encoding='utf-8') as f:
        lab = json.load(f)
    with np.load(os.path.join(folder, 'trajectory.npz')) as z:
        qpos12 = z['qpos_primary'].astype(np.float64)[::FRAMES_PER_IMAGE]   # [73, n, 7]

    # 构造 MuJoCo 渲染模型（支持任意 3D 四元数）
    mj_blocks = [dict(
        pos=b['position_m'], dims=b['dimensions_m'],
        quat=b.get('quat_wxyz', [math.cos(b['yaw_rad'] / 2), 0.0, 0.0, math.sin(b['yaw_rad'] / 2)]),
    ) for b in spec['blocks']]
    model, data = build_mjcf(
        mj_blocks, substeps=8,
        density=spec['physical_profile']['density_kg_m3'],
        friction=spec['physical_profile']['block_friction'],
        ground_friction=spec['physical_profile']['ground_friction'],
        gravity=spec['gravity_m_s2'],
        material=spec['physical_profile']['material'],
        off=RES,
    )
    tint_blocks(model, BLUE)
    renderer = mujoco.Renderer(model, height=RES, width=RES)

    # 所有模型推理
    preds = []
    for name, mdl, cfg, col in models_info:
        qp, ep, prob = predict_sample(mdl, cfg, spec, qpos12, device)
        preds.append((name, qp, ep, prob, col))

    # 取景只看真值 0–3s（避免微调前乱飞的预测把镜头拉到十万八千里）
    cam = camera_for_tower(model, qpos12[:37, :, :3], zoom=1.10)
    fnt = load_font(14)
    fnt_title = load_font(16)

    frames = []
    gt_status = '倒塌' if lab['collapse_by_6s'] else '稳定'
    fam = spec.get('family', 'unknown')
    nb = spec['n_blocks']
    banner_h = 32
    panel_w = RES
    total_w = panel_w * (1 + len(preds))

    for t in range(37):
        t_s = t / IMAGE_FPS
        phase = '观测窗' if t <= 12 else '预测窗'
        gt_img, _ = render_frame(model, data, renderer, qpos12[t], cam)

        panels = [add_header(gt_img, f'物理真值 GT ({gt_status})', fnt)]
        for name, qp, ep, prob, col in preds:
            if t <= 12:
                ov = gt_img
                hdr = f'{name} | 观测输入'
            else:
                _, pmask = render_frame(model, data, renderer, qp[t], cam)
                ov = overlay_mask(gt_img, pmask, col, fill=0.22, edge_w=2)
                hdr = f'{name} | err={ep[t]:.2f} (p={prob:.2f})'
            panels.append(add_header(ov, hdr, fnt))

        canvas = Image.new('RGB', (total_w, RES + 28 + banner_h), (255, 255, 255))
        draw = ImageDraw.Draw(canvas)
        banner_bg = (232, 240, 254) if t <= 12 else (255, 243, 224)
        draw.rectangle([0, 0, total_w, banner_h], fill=banner_bg)
        draw.text(
            (10, 6),
            f'家族: {fam} ({spec.get("v9_split","")}) | {nb} 块 | 真值: {gt_status} | '
            f't = {t_s:.2f} s [{phase}]   (蓝=真值, 彩色描边=模型预测)',
            fill=(20, 20, 20), font=fnt_title,
        )
        for j, p_im in enumerate(panels):
            canvas.paste(p_im, (j * panel_w, banner_h))
        frames.append(canvas)

    renderer.close()

    os.makedirs(OUT_DIR, exist_ok=True)
    gif_path = os.path.join(OUT_DIR, f'{out_stem}.gif')
    # 末尾停顿几帧方便看清 3.0s 终态
    durations = [85] * 36 + [1200]
    frames[0].save(
        gif_path, save_all=True, append_images=frames[1:],
        duration=durations, loop=0, optimize=True,
    )

    # 另存 4 关键帧拼图（0.0s / 1.0s / 2.0s / 3.0s）方便放静态 PPT
    pick_ts = [0, 12, 24, 36]
    sheet = Image.new('RGB', (total_w, len(pick_ts) * frames[0].height), (255, 255, 255))
    for r_i, ti in enumerate(pick_ts):
        sheet.paste(frames[ti], (0, r_i * frames[0].height))
    sheet_path = os.path.join(OUT_DIR, f'sheet_{out_stem}.png')
    sheet.save(sheet_path)

    err_summary = {name: round(float(ep[36]), 4) for name, _, ep, _, _ in preds}
    print(f'[viz] 已生成 {gif_path} & {sheet_path} | 3.0s 误差: {err_summary}', flush=True)
    return gif_path, sheet_path, err_summary


def auto_pick_cases(data_root, models_info, device):
    """从测试集自动挑选 3 个视觉清晰（<=24 块）且微调前后反差最鲜明的代表样本。"""
    index_path = os.path.join(data_root, 'index.jsonl')
    rows = [json.loads(l) for l in open(index_path, encoding='utf-8') if l.strip()]

    # 只挑 <=24 块（渲染清晰），跑一次 Base 和最后一个模型（Plan B）算 3.0s 改善幅度
    base_name, base_m, base_cfg, _ = models_info[0]
    best_name, best_m, best_cfg, _ = models_info[-1]

    scored = []
    for r in rows:
        if r['n_blocks'] > 24:
            continue
        sid = r['sample_id']
        folder = os.path.join(data_root, 'samples', sid)
        with open(os.path.join(folder, 'spec.json'), encoding='utf-8') as f:
            spec = json.load(f)
        with np.load(os.path.join(folder, 'trajectory.npz')) as z:
            qpos12 = z['qpos_primary'].astype(np.float64)[::FRAMES_PER_IMAGE]
        _, eb, pb = predict_sample(base_m, base_cfg, spec, qpos12, device)
        _, ea, pa = predict_sample(best_m, best_cfg, spec, qpos12, device)
        e_base, e_best = float(eb[36]), float(ea[36])
        yaw0 = abs(float(spec['blocks'][0]['yaw_rad']))
        # 过滤微弱倒塌（确保倒塌视觉明显）
        disp_after_1s = float(np.linalg.norm(qpos12[36, :, :3] - qpos12[12, :, :3], axis=-1).mean())
        scored.append(dict(
            sid=sid, family=r['family'], v9_split=r['v9_split'],
            y=r['collapse_by_6s'], n=r['n_blocks'], yaw0=yaw0,
            e_base=e_base, e_best=e_best, gain=e_base - e_best,
            disp_after_1s=disp_after_1s, p_base=pb, p_best=pa,
        ))

    picks = []

    # 案例 1：留出族（corbel_arch / inverted_pedestal / mobile_balance）大转角倒塌
    c1 = [s for s in scored if s['v9_split'] == 'unseen' and s['family'] != 'leaning_planks'
          and s['y'] == 1 and s['disp_after_1s'] > 0.12 and s['e_best'] < s['e_base']]
    c1.sort(key=lambda s: s['gain'] / max(s['e_best'], 0.15), reverse=True)
    if c1:
        picks.append(('v9_compare_1_unseen_collapse', c1[0]))

    # 案例 2：space_truss（360° 环形立柱倒塌，全局对齐救不了的族）
    c2 = [s for s in scored if s['family'] == 'space_truss' and s['y'] == 1 and s['disp_after_1s'] > 0.08]
    c2.sort(key=lambda s: s['gain'], reverse=True)
    if c2:
        picks.append(('v9_compare_2_spacetruss', c2[0]))

    # 案例 3：多柱稳定塔（微调前漂移严重，微调后纹丝不动）
    c3 = [s for s in scored if s['y'] == 0 and s['family'] in ('corbel_arch', 'bay_frame', 'crane_counterweight', 'jenga_lattice')]
    c3.sort(key=lambda s: s['gain'] / max(s['e_best'], 0.02), reverse=True)
    if c3:
        picks.append(('v9_compare_3_stable_drift_fix', c3[0]))

    # 案例 4（附加）：seen 族剧烈倒塌（crane_counterweight / bay_frame / tree_fork）
    c4 = [s for s in scored if s['v9_split'] == 'seen' and s['family'] in ('crane_counterweight', 'bay_frame', 'composite')
          and s['y'] == 1 and s['disp_after_1s'] > 0.15 and s['e_best'] < s['e_base']]
    c4.sort(key=lambda s: s['gain'] / max(s['e_best'], 0.15), reverse=True)
    if c4:
        picks.append(('v9_compare_4_seen_collapse', c4[0]))

    return picks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=os.path.join(ROOT, 'data', 'v9_mj_test'))
    ap.add_argument('--ckpts', nargs='+', required=True, help='Name=path 列表，如 Base=weights/v5tall6_base.pt ...')
    ap.add_argument('--sids', nargs='*', default=None, help='手动指定 sample_id 列表')
    ap.add_argument('--auto-pick', action='store_true', help='自动挑选 3-4 个高反差代表样本')
    ap.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = ap.parse_args()

    models_info = []
    for j, item in enumerate(args.ckpts):
        name, rel = item.split('=', 1)
        path = rel if os.path.isabs(rel) else (rel if os.path.exists(rel) else os.path.join(ROOT, rel))
        mdl, cfg, _ = load_checkpoint(path, map_location=args.device)
        mdl.to(args.device)
        models_info.append((name, mdl, cfg, PANEL_COLORS[j % len(PANEL_COLORS)]))

    manifest = []
    if args.sids:
        for k, sid in enumerate(args.sids, 1):
            gif_p, sh_p, errs = render_comparison(args.data, sid, models_info, f'v9_compare_{k}_{sid}', args.device)
            manifest.append(dict(stem=f'v9_compare_{k}_{sid}', sample_id=sid, gif=gif_p, sheet=sh_p, err_3s=errs))
    else:
        picks = auto_pick_cases(args.data, models_info, args.device)
        for stem, info in picks:
            print(f"[auto-pick] {stem}: {info['sid']} ({info['family']}, n={info['n']}, y={info['y']}, "
                  f"base={info['e_base']:.3f} -> best={info['e_best']:.3f})", flush=True)
            gif_p, sh_p, errs = render_comparison(args.data, info['sid'], models_info, stem, args.device)
            manifest.append(dict(stem=stem, info=info, gif=gif_p, sheet=sh_p, err_3s=errs))

    with open(os.path.join(OUT_DIR, 'v9_compare_manifest.json'), 'w', encoding='utf-8') as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
    print(f'[viz] 全部完成！清单见 {os.path.join(OUT_DIR, "v9_compare_manifest.json")}')


if __name__ == '__main__':
    main()
