"""make_tower_figures.py -- 报告用的渲染图（塔的样子、五视角与实例掩模）。

三张图，全部由本地 MuJoCo 渲染或从已渲染的数据里取：
  fig8_towers.png  短塔（v3）：木 4 块稳定 / 石 6 块倒塌 / 金属 4 块倒塌，四时刻
  fig9_tall.png    高塔（v5_tall*）：11 块稳定 / 18 块倒塌 / 24 块倒塌，四时刻
  fig10_views.png  固定五机位的一帧 + 对应实例掩模（取自 data/perc5_v3）
输出到 report/figures/。

    python make_tower_figures.py
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)                      # work/
SEQ = os.path.join(WORK, 'seqpred')
OUT = os.path.join(HERE, 'figures')
sys.path.insert(0, SEQ)

for cand in ('Microsoft YaHei', 'SimHei', 'SimSun', 'DejaVu Sans'):
    if any(cand.lower() in f.name.lower() for f in font_manager.fontManager.ttflist):
        plt.rcParams['font.sans-serif'] = [cand]
        break
plt.rcParams['axes.unicode_minus'] = False

TIMES = (0.0, 1.0, 2.0, 3.0)     # 秒；帧 k = 状态 5k，60 Hz
RES = 320


def load_sample(data_dir, sid):
    folder = os.path.join(WORK, 'data', data_dir, 'samples', sid)
    gt = json.load(open(os.path.join(folder, 'spec.json'), encoding='utf-8'))
    qpos = np.load(os.path.join(folder, 'trajectory.npz'))['qpos_primary']
    return gt, qpos


def render_row(data_dir, sid, times=TIMES, res=RES):
    """渲染一个样本在若干时刻的图，返回 list[uint8 HxWx3]。相机由整段轨迹自动取景。"""
    import mujoco
    from render import spec_from_initial_gt
    from tower_sim import build_model

    gt, qpos = load_sample(data_dir, sid)
    spec = spec_from_initial_gt(gt, None)
    model, data, _ = build_model(spec, substeps=8, off=max(1024, res))
    renderer = mujoco.Renderer(model, height=res, width=res)

    dims = np.array([b['dimensions_m'] for b in gt['blocks']], dtype=float)
    half_diag = 0.5 * np.hypot(dims[:, 0], dims[:, 1])
    pos = qpos[:, :, :3]
    cxy = pos[0, :, :2].mean(axis=0)
    radius = float((np.linalg.norm(pos[:, :, :2] - cxy[None, None], axis=-1) + half_diag[None]).max())
    height = float(max(b['position_m'][2] + b['dimensions_m'][2] / 2 for b in gt['blocks']))

    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultFreeCamera(model, cam)
    cam.lookat[:] = [cxy[0], cxy[1], height * 0.50]
    cam.distance = max(1.75 * height, min(3.02 * radius, 2.4 * height))
    cam.azimuth = 135.0
    cam.elevation = -12.0

    imgs = []
    for t in times:
        idx = int(round(t * 60.0))
        data.qpos[:] = qpos[min(idx, len(qpos) - 1)].reshape(-1)
        mujoco.mj_forward(model, data)
        renderer.update_scene(data, camera=cam)
        imgs.append(renderer.render().copy())
    renderer.close()
    return imgs


def compose(rows, fname, ncol=len(TIMES), titles=None):
    n = len(rows)
    fig, axes = plt.subplots(n, ncol, figsize=(2.6 * ncol, 2.75 * n + 0.5))
    axes = np.atleast_2d(axes)
    for i, (label, imgs) in enumerate(rows):
        for j in range(ncol):
            ax = axes[i, j]
            ax.imshow(imgs[j])
            ax.set_xticks([])
            ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            if i == 0 and titles:
                ax.set_title(titles[j], fontsize=17, pad=6)
            if j == 0:
                # 行标签放在第一格的左上角（横向、带白底），比旋转的 ylabel 可读
                ax.text(0.03, 0.96, label.replace('\n', ' '), transform=ax.transAxes,
                        fontsize=20, va='top', ha='left', color='#1a1a1a',
                        bbox=dict(facecolor='white', alpha=0.80, edgecolor='none',
                                  pad=2.0))
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(OUT, fname), dpi=190)
    plt.close(fig)
    print('[ok]', fname)


def fig8_towers():
    rows = []
    for data_dir, sid, label in (
            ('v3_scale3', 'tc_200002', '木\n4 块\n稳定'),
            ('v3_scale3', 'tc_200004', '石\n6 块\n倒塌'),
            ('v3_scale3', 'tc_200007', '金属\n4 块\n倒塌')):
        rows.append((label, render_row(data_dir, sid)))
    compose(rows, 'fig8_towers.png',
            titles=['0 s（观测起点）', '1 s（观测窗结束）', '2 s', '3 s（预测窗结束）'])


def fig9_tall():
    rows = []
    for data_dir, sid, label in (
            ('v5_tall', 'tc_950047', '石\n11 块\n稳定'),
            ('v5_tall3', 'tc_990004', '木\n18 块\n倒塌'),
            ('v5_tall4', 'tc_995514', '石\n24 块\n倒塌')):
        rows.append((label, render_row(data_dir, sid)))
    compose(rows, 'fig9_tall.png', titles=['0 s', '1 s', '2 s', '3 s'])


def fig10_views():
    """固定五机位的一帧与它的实例掩模（数据已在 data/perc5_v3 里）。

    五个视角共用同一个固定机位（LOOKAT/DISTANCE 是常量），所以塔在画面里很小——
    这里按前景的联合包围盒裁一次，只为了看清；裁剪不影响任何几何关系。
    """
    sid = 'tc_200002'
    folder = os.path.join(WORK, 'data', 'perc5_v3', 'samples', sid)
    img = np.load(os.path.join(folder, 'views.npz'))['img'][0]          # [5,320,320,3]
    obj = np.load(os.path.join(folder, 'seg.npz'))['obj'][0]            # [5,320,320]

    ys, xs = np.nonzero((obj > 0).any(axis=0))
    y0, y1 = ys.min(), ys.max()
    x0, x1 = xs.min(), xs.max()
    pad_y = int(0.12 * (y1 - y0)) + 4
    pad_x = int(0.12 * (x1 - x0)) + 4
    y0, y1 = max(0, y0 - pad_y), min(obj.shape[1], y1 + pad_y + 1)
    x0, x1 = max(0, x0 - pad_x), min(obj.shape[2], x1 + pad_x + 1)
    img = img[:, y0:y1, x0:x1]
    obj = obj[:, y0:y1, x0:x1]

    palette = np.array([
        [0, 0, 0], [230, 90, 60], [70, 140, 220], [90, 180, 90],
        [235, 180, 60], [180, 110, 200], [80, 200, 200], [240, 140, 190],
        [150, 150, 70], [120, 120, 120], [200, 200, 200], [40, 90, 160],
    ], dtype=np.uint8)
    names = ['顶视', '侧视 0°', '侧视 90°', '侧视 180°', '侧视 270°']

    fig, axes = plt.subplots(2, 5, figsize=(11.6, 4.9))
    for v in range(5):
        ax = axes[0, v]
        ax.imshow(img[v])
        ax.set_title(names[v], fontsize=16, pad=4)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)

        ax = axes[1, v]
        rgb = palette[np.clip(obj[v], 0, len(palette) - 1)]
        ax.imshow(rgb)
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
        if v == 0:
            ax.set_ylabel('实例掩模', fontsize=15, labelpad=10)
    axes[0, 0].set_ylabel('RGB', fontsize=15, labelpad=10)
    fig.tight_layout(pad=0.25)
    fig.savefig(os.path.join(OUT, 'fig10_views.png'), dpi=190)
    plt.close(fig)
    print('[ok] fig10_views.png')


def main():
    fig8_towers()
    fig9_tall()
    fig10_views()


if __name__ == '__main__':
    main()
