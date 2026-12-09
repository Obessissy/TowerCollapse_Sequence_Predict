"""infer_api_v2.py —— Planner Scorer v2 推理接口（纯放前静态预测 + 独立 Noisy IPE 打分）。

与 v1（infer_api.py）的本质区别：
  - v1 需要先跑 1 秒 MuJoCo 轨迹再预测；
  - v2 **完全不需要 MuJoCo**，只需传入“已有块真实位姿 + 候选新块拟放位姿”的 spec，
    一次前向（~1-2 ms）即可同时给出：
      1. 放上去会不会塌（collapse 概率）
      2. 放上去后 0.083 - 3.0 s（含首秒滑动/倾斜）每块的预测轨迹与最大位移
  - 另外提供独立的 Noisy IPE 接口 `predict_noisy()`：
    对候选放置位置施加高斯执行/感知扰动，一次 GPU batch 前向算出期望风险与容错敏感度。

用法：
    from infer_api_v2 import PredictorV2
    p = PredictorV2('../runs/v2_distill/best.pt')
    out = p.predict(spec)                      # 干净放前打分（0 仿真）
    noisy = p.predict_noisy(spec, n_samples=24, sigma_xy_frac=0.04)  # Noisy IPE 容错打分
"""
import copy
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from block_transformer import load_checkpoint
from seqdata import IMAGE_FPS, N_EDGE, N_STATE
from seqdata_v2 import N_STATIC_V2, obs_from_spec_t0, static_features_v2


def normalize_spec(spec):
    """兼容两种 spec 键名：
      - 数据集格式: blocks[i].{dimensions_m, position_m, yaw_rad, layer} + block_mass_kg + physical_profile
      - decision_bench/tower_sim 格式: blocks[i].{dims, pos, yaw, layer} + density/friction/gravity/material
    统一转换成 seqdata_v2 使用的标准格式（不修改原始 dict）。
    """
    if 'physical_profile' in spec and 'block_mass_kg' in spec:
        blocks = []
        for b in spec['blocks']:
            nb = dict(b)
            if 'dimensions_m' not in nb and 'dims' in nb:
                nb['dimensions_m'] = list(nb['dims'])
            if 'position_m' not in nb and 'pos' in nb:
                nb['position_m'] = list(nb['pos'])
            if 'yaw_rad' not in nb:
                nb['yaw_rad'] = float(nb.get('yaw', 0.0))
            blocks.append(nb)
        out = dict(spec)
        out['blocks'] = blocks
        return out

    blocks = []
    rho = float(spec.get('density', 600.0))
    masses = []
    for b in spec['blocks']:
        dims = list(b['dimensions_m'] if 'dimensions_m' in b else b['dims'])
        pos = list(b['position_m'] if 'position_m' in b else b['pos'])
        yaw = float(b.get('yaw_rad', b.get('yaw', 0.0)))
        nb = dict(
            id=b.get('id'),
            dimensions_m=dims,
            position_m=pos,
            yaw_rad=yaw,
            layer=int(b.get('layer', 0)),
        )
        if 'quat_wxyz' in b:
            nb['quat_wxyz'] = list(b['quat_wxyz'])
        blocks.append(nb)
        masses.append(rho * float(np.prod(dims)))

    return dict(
        blocks=blocks,
        block_mass_kg=masses,
        physical_profile=dict(
            density_kg_m3=rho,
            block_friction=float(spec.get('friction', 0.5)),
            ground_friction=float(spec.get('ground_friction', 0.5)),
            material=spec.get('material', 'wood'),
        ),
        gravity_m_s2=float(spec.get('gravity', 9.81)),
        layers=int(spec.get('layers', max(b['layer'] for b in blocks) + 1)),
        stress_design_param=0.0,
    )


def perturb_spec(spec_std, rng, sigma_xy_frac=0.04, sigma_yaw=0.03,
                 perturb_mode='candidate', candidate_idx=None):
    """生成带高斯执行/感知噪声的扰动塔副本（用于 Noisy IPE 打分）。

    sigma_xy_frac: 水平位置噪声标准差占“被扰动块最短边”的比例（如 0.04 ≈ 3-4 mm）。
    sigma_yaw:     水平朝向 yaw 噪声标准差（rad，如 0.03 ≈ 1.7°）。
    perturb_mode:
      - 'candidate': 只扰动拟放置的候选块（默认顶层最后一个块），模拟机械臂/人手放置误差；
      - 'all':       扰动所有非底层块，模拟对整座塔状态的感知噪声。
    """
    sp = copy.deepcopy(spec_std)
    blocks = sp['blocks']
    n = len(blocks)
    if n == 0:
        return sp

    if perturb_mode == 'candidate':
        idx_list = [n - 1 if candidate_idx is None else int(candidate_idx)]
    elif perturb_mode == 'all':
        idx_list = [i for i, b in enumerate(blocks) if int(b.get('layer', 0)) > 0]
        if not idx_list:
            idx_list = [n - 1]
    else:
        raise ValueError(f'Unknown perturb_mode={perturb_mode}')

    for i in idx_list:
        b = blocks[i]
        edge = float(min(b['dimensions_m']))
        dxy = rng.normal(0.0, sigma_xy_frac * edge, size=2)
        dyaw = float(rng.normal(0.0, sigma_yaw))
        b['position_m'] = [
            float(b['position_m'][0] + dxy[0]),
            float(b['position_m'][1] + dxy[1]),
            float(b['position_m'][2]),
        ]
        b['yaw_rad'] = float(b.get('yaw_rad', 0.0) + dyaw)
        if 'quat_wxyz' in b:
            b.pop('quat_wxyz')
    return sp


class PredictorV2:
    """Planner Scorer v2：零仿真放前预测器 + 独立 Noisy IPE 容错打分器。"""

    def __init__(self, ckpt, device=None, n_max=None):
        import torch
        self.torch = torch
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = device
        self.model, self.cfg, self.extra = load_checkpoint(ckpt, map_location='cpu')
        self.model.to(device).eval()
        self.n_max = int(n_max or self.extra.get('meta', {}).get('n_max', 10))
        self.t_pred = (self.cfg.pred_start + np.arange(self.cfg.n_future)) / float(self.cfg.image_fps)

    def _pack_specs(self, specs_std):
        B = len(specs_std)
        n_max = max(self.n_max, max(len(s['blocks']) for s in specs_std))
        st = np.zeros((B, n_max, N_STATIC_V2), dtype=np.float32)
        ob = np.zeros((B, 1, n_max, N_STATE), dtype=np.float32)
        ad = np.zeros((B, n_max, n_max), dtype=bool)
        ef = np.zeros((B, n_max, n_max, N_EDGE), dtype=np.float32)
        mk = np.zeros((B, n_max), dtype=bool)
        meta_list = []

        for i, sp in enumerate(specs_std):
            n = len(sp['blocks'])
            s_i, a_i, e_i, cum_min = static_features_v2(sp)
            o_i = obs_from_spec_t0(sp)
            st[i, :n] = s_i
            ob[i, :, :n] = o_i
            ad[i, :n, :n] = a_i
            ef[i, :n, :n] = e_i
            mk[i, :n] = True
            dims = np.array([b['dimensions_m'] for b in sp['blocks']], dtype=np.float64)
            pos0 = np.array([b['position_m'] for b in sp['blocks']], dtype=np.float64)
            edge = dims.min(axis=1)
            meta_list.append((n, pos0, edge, float(cum_min)))
        return dict(static=st, obs=ob, adj=ad, edge_feat=ef, mask=mk), meta_list

    def predict_batch(self, specs):
        """对一批候选塔做零仿真放前预测，返回与 specs 等长的结果字典列表。"""
        torch = self.torch
        specs_std = [normalize_spec(s) for s in specs]
        fields, meta_list = self._pack_specs(specs_std)
        T = {
            k: torch.from_numpy(np.ascontiguousarray(v)).to(self.device)
            for k, v in fields.items()
        }
        with torch.no_grad():
            out = self.model(T['static'], T['obs'], T['mask'], T['adj'], T['edge_feat'])

        pos_rel = out['pos'].cpu().numpy()            # [B, n_max, H, 3]
        rot_rel = out['rot'].cpu().numpy()            # [B, n_max, H, 3]
        logits = out['logits'].cpu().numpy()          # [B]
        probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))

        i1s = min(11, pos_rel.shape[2] - 1)           # 1.0 s 帧下标
        results = []
        for i, (n, pos0, edge, cum_min) in enumerate(meta_list):
            dp = pos_rel[i, :n].transpose(1, 0, 2)    # [H, n, 3] (按各块最短边归一化)
            dr = rot_rel[i, :n].transpose(1, 0, 2)    # [H, n, 3] (rad)
            pos_world = dp * edge[None, :, None] + pos0[None]
            disp_blk = np.linalg.norm(dp, axis=-1)    # [H, n]
            # 统一口径（除以全塔最短边，对齐 planner/risk.py）
            tower_edge = float(edge.min())
            disp_tower = np.linalg.norm(pos_world - pos0[None], axis=-1) / max(tower_edge, 1e-9)
            results.append(dict(
                collapse=float(probs[i]),
                collapse_logit=float(logits[i]),
                pos=pos_world,
                rotvec=dr,
                disp=disp_tower,
                disp_per_block=disp_blk,
                max_disp_1s=float(disp_tower[:i1s + 1].max()),
                max_disp_3s=float(disp_tower.max()),
                mean_disp_3s=float(disp_tower.mean()),
                block_max_disp_1s=disp_blk[:i1s + 1].max(axis=0),
                block_max_disp_3s=disp_blk.max(axis=0),
                cum_min_margin=cum_min,
                t=self.t_pred.copy(),
            ))
        return results

    def predict(self, spec):
        return self.predict_batch([spec])[0]

    def predict_noisy(self, spec, n_samples=24, sigma_xy_frac=0.04, sigma_yaw=0.03,
                      perturb_mode='candidate', candidate_idx=None, seed=0):
        """独立 Noisy IPE 容错打分：在名义位姿周围采 M 个执行/感知微扰，单次批前向。

        返回：
          p_nominal : 零噪声名义倒塌概率
          p_mean    : Noisy IPE 期望倒塌概率（核心指标）
          p_std     : 噪声敏感度（标准差）
          p_q90     : 90 分位保守风险（防“刀尖解”）
          fragility : p_q90 - p_nominal（越大说明越不耐手抖）
          robust_risk: 综合保守风险分
        """
        sp_std = normalize_spec(spec)
        rng = np.random.default_rng(seed)
        batch_specs = [sp_std] + [
            perturb_spec(sp_std, rng, sigma_xy_frac=sigma_xy_frac, sigma_yaw=sigma_yaw,
                         perturb_mode=perturb_mode, candidate_idx=candidate_idx)
            for _ in range(int(n_samples))
        ]
        outs = self.predict_batch(batch_specs)
        nom = outs[0]
        mc = outs[1:]
        ps = np.array([o['collapse'] for o in mc], dtype=np.float64)
        d1 = np.array([o['max_disp_1s'] for o in mc], dtype=np.float64)
        d3 = np.array([o['max_disp_3s'] for o in mc], dtype=np.float64)

        p_mean = float(ps.mean())
        p_std = float(ps.std())
        p_q90 = float(np.quantile(ps, 0.90))
        d3_mean = float(d3.mean())
        d3_q90 = float(np.quantile(d3, 0.90))

        return dict(
            p_nominal=nom['collapse'],
            p_mean=p_mean,
            p_std=p_std,
            p_q90=p_q90,
            p_max=float(ps.max()),
            fragility=float(p_q90 - nom['collapse']),
            disp1s_nominal=nom['max_disp_1s'],
            disp1s_mean=float(d1.mean()),
            disp3s_nominal=nom['max_disp_3s'],
            disp3s_mean=d3_mean,
            disp3s_q90=d3_q90,
            # 综合保守风险：期望倒塌概率为主 + 尾部敏感度 + 预期位移
            robust_risk=float(0.65 * p_mean + 0.20 * p_q90 + 0.15 * min(d3_mean / 2.0, 1.0)),
            cum_min_margin=nom['cum_min_margin'],
            n_samples=int(n_samples),
            sigma_xy_frac=float(sigma_xy_frac),
            sigma_yaw=float(sigma_yaw),
            perturb_mode=perturb_mode,
        )
