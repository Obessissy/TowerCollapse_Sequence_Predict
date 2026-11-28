"""infer_api.py —— 给任务三（规划）用的稳定推理接口。

任务三的规划器手里是 **MuJoCo 的精确状态**，所以走这条「状态 → 未来」的路径，
完全不需要经过视觉管线（那条是给我们自己评估感知代价用的）。

用法（作为库）：

    from infer_api import Predictor
    p = Predictor(r'..\\runs\\p7emp_s0\\best.pt')          # 3 秒；换 k73_* 得 6 秒
    out = p.predict(spec, qpos_primary)
    out['pos']       # [H, n, 3]  各块在未来每帧的世界坐标中心
    out['rotvec']    # [H, n, 3]  旋转向量（rad）
    out['collapse']  # float      整塔会塌的概率（辅助头）
    out['t']         # [H]        每帧对应的时间（秒）

**契约**：与训练/评估完全同一套特征（`seqdata` 里的 `static_features` /
`observation_features` / `structure_features`），并且自带 `--selftest` 逐位核对
——它会把同一批特征和磁盘上的训练缓存对拍，确保接口喂的东西和模型训练时一致。
这条自检是必须的：接口一旦和训练口径错开，规划器拿到的预测会静默地错。
"""
import argparse
import json
import os

import numpy as np

import perc_geom as G
from block_transformer import load_checkpoint
from eval_model import model_predict
from seqdata import (FRAMES_PER_IMAGE, N_EDGE, N_STATE, observation_features,
                     static_features, structure_features)


class Predictor:
    """封装权重加载、特征组装、设备选择与输出解码。

    `n_max` 默认 10（训练时用的）。块数少于它时用 mask 标出有效块，
    **不要自己裁剪成 n**——模型是按 n_max 训练/推理的。
    """

    def __init__(self, ckpt, device=None, n_max=10):
        import torch
        self.torch = torch
        if device is None:
            device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.device = device
        self.model, self.cfg, _ = load_checkpoint(ckpt, map_location='cpu')
        self.model.to(device).eval()
        self.n_max = n_max
        self.meta = dict(ckpt=ckpt, n_max=n_max, device=device)

    # ---------------------------------------------------------------- 特征
    def build_fields(self, spec, qpos_primary, obs_steps=13, obs_start=0):
        """spec + qpos_primary(60 Hz 完整轨迹) -> 单样本特征字典（cache 布局）。"""
        n = len(spec['blocks'])
        if n > self.n_max:
            raise ValueError(f'塔有 {n} 块，超过 n_max={self.n_max}')
        for b in spec['blocks']:
            if 'dimensions_m' not in b:
                raise KeyError('spec 的 blocks[i] 缺 dimensions_m（训练时就是从这里取 edge 的）')
        edge = np.array([min(b['dimensions_m']) for b in spec['blocks']])
        _, adj, efeat = structure_features(spec)
        q = np.asarray(qpos_primary, dtype=np.float64)[::FRAMES_PER_IMAGE]   # 73 帧

        st_full = static_features(spec)
        st = np.zeros((self.n_max, st_full.shape[-1]), np.float32)
        ob = np.zeros((obs_steps, self.n_max, N_STATE), np.float32)
        ad = np.zeros((self.n_max, self.n_max), bool)
        ef = np.zeros((self.n_max, self.n_max, N_EDGE), np.float32)
        mk = np.zeros((self.n_max,), bool)

        st[:n] = st_full
        ob[:, :n] = observation_features(q[obs_start:obs_start + obs_steps], edge)
        ad[:n, :n] = adj
        ef[:n, :n] = efeat
        mk[:n] = True
        return dict(static=st, obs=ob, adj=ad, edge_feat=ef, mask=mk), edge, q

    # ---------------------------------------------------------------- 推理
    def predict(self, spec, qpos_primary, pred_frames=24, obs_steps=13):
        """返回未来 `pred_frames` 帧的逐块位置/朝向（世界系）+ 倒塌概率。"""
        torch = self.torch
        fields, edge, q = self.build_fields(spec, qpos_primary, obs_steps=obs_steps)
        T = {k: torch.from_numpy(np.ascontiguousarray(v)[None]).to(self.device)
             for k, v in fields.items()}
        with torch.no_grad():
            pp, pr, aux = model_predict(self.model, T, np.arange(1))

        pp = pp[0]
        pr = pr[0]
        pp = pp.cpu().numpy() if hasattr(pp, 'cpu') else np.asarray(pp)
        pr = pr.cpu().numpy() if hasattr(pr, 'cpu') else np.asarray(pr)
        # 模型输出是 [n_max, H, C]；若不是则尝试转置，仍不对就报错（不要静默算错）
        if pp.shape[0] != self.n_max:
            if pp.shape[1] == self.n_max:
                pp, pr = pp.transpose(1, 0, 2), pr.transpose(1, 0, 2)
            else:
                raise RuntimeError(f'位置输出形状 {pp.shape} 不是预期的 [n_max,H,3]')

        n = len(spec['blocks'])
        H = min(pred_frames, pp.shape[1])
        last = np.asarray(q[obs_steps - 1])[:n, :3]
        # y 的语义：相对**最后一个观测帧**的位移，按 edge 归一化
        pos = pp[:n, :H].transpose(1, 0, 2) * edge[None, :, None] + last[None]

        # 朝向：模型给的是四元数 [n,H,4]，统一转成旋转向量再对外
        rq = pr[:n, :H].transpose(1, 0, 2)
        if rq.shape[-1] == 4:
            rv = np.empty((H, n, 3), np.float64)
            for j in range(H):
                for i in range(n):
                    rv[j, i] = G.mat_to_rotvec(G.quat_to_mat(rq[i, j]))
        elif rq.shape[-1] == 3:
            rv = rq
        else:
            raise RuntimeError(f'旋转输出维度 {rq.shape[-1]} 既不是四元数也不是旋转向量')

        prob = None
        logit = None
        if aux is not None:
            a0 = aux[0] if np.ndim(aux) > 0 else aux
            logit = float(a0.cpu().numpy() if hasattr(a0, 'cpu') else a0)
            prob = float(1.0 / (1.0 + np.exp(-logit)))      # 模型输出的是 logit，要过 sigmoid
        return dict(pos=pos, rotvec=rv,
                    t=(obs_steps + np.arange(H)) / 12.0,
                    collapse=prob, collapse_logit=logit, mask=fields['mask'][:n])

    # ---------------------------------------------------------------- 自检
    def selftest(self, root, cache_path, manifest='index.jsonl'):
        """把接口组装的特征与磁盘缓存逐位对拍，确认口径一致。"""
        with open(os.path.join(root, manifest), encoding='utf-8') as f:
            rows = [json.loads(l) for l in f if l.strip()]
        row = next(r for r in rows if r.get('status') == 'ok')
        sid = row['sample_id']
        folder = os.path.join(root, 'samples', sid)
        with open(os.path.join(folder, 'spec.json'), encoding='utf-8') as f:
            spec = json.load(f)
        qpos = np.load(os.path.join(folder, 'trajectory.npz'))['qpos_primary']

        fields, _, _ = self.build_fields(spec, qpos)
        z = np.load(cache_path, allow_pickle=True)
        ids = [str(s) for s in z['sample_id']]
        if sid not in ids:
            return dict(sid=sid, ok=False, detail={'reason': '缓存里没有这个样本'})
        i = ids.index(sid)
        n = len(spec['blocks'])
        chk = {
            'static': (fields['static'][:n], z['static'][i][:n]),
            'obs': (fields['obs'][:, :n], z['obs'][i][:, :n]),
            'adj': (fields['adj'][:n, :n], z['adj'][i][:n, :n].astype(bool)),
            'edge_feat': (fields['edge_feat'][:n, :n], z['edge_feat'][i][:n, :n]),
        }
        rep = dict(sid=sid, ok=True, detail={})
        for k, (a, b) in chk.items():
            d = float(np.abs(np.asarray(a, float) - np.asarray(b, float)).max())
            rep['detail'][k] = d
            if d > 1e-4:
                rep['ok'] = False
        return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--root', default='..\\data\\v3_scale3')
    ap.add_argument('--cache', default='..\\data\\cache\\v3v4_k13_h24_g2.npz')
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--demo', action='store_true')
    a = ap.parse_args()

    p = Predictor(a.ckpt)
    print(f'[api] ckpt={a.ckpt} device={p.device} n_max={p.n_max}')
    if a.selftest:
        rep = p.selftest(a.root, a.cache)
        print(f"[api] 自检样本 {rep['sid']}：{'通过' if rep['ok'] else '失败'}")
        for k, v in rep['detail'].items():
            print(f'  {k:10s} 最大绝对差 {v}')
        if not rep['ok']:
            raise SystemExit('接口口径与训练缓存不一致，先修再交付')
    if a.demo:
        with open(os.path.join(a.root, 'index.jsonl'), encoding='utf-8') as f:
            rows = [json.loads(l) for l in f if l.strip()]
        row = next(r for r in rows if r.get('status') == 'ok')
        folder = os.path.join(a.root, 'samples', row['sample_id'])
        with open(os.path.join(folder, 'spec.json'), encoding='utf-8') as f:
            spec = json.load(f)
        qpos = np.load(os.path.join(folder, 'trajectory.npz'))['qpos_primary']
        out = p.predict(spec, qpos)
        print(f"[api] {row['sample_id']} 块数 {len(spec['blocks'])} "
              f"pos={out['pos'].shape} rotvec={out['rotvec'].shape} "
              f"时间 {out['t'][0]:.2f}-{out['t'][-1]:.2f}s collapse={out['collapse']}")
        print(f'  块0 首帧中心 {np.round(out["pos"][0, 0], 4)} '
              f'末帧中心 {np.round(out["pos"][-1, 0], 4)}')
        print(f'  块0 末帧旋转向量(rad) {np.round(out["rotvec"][-1, 0], 4)}')


if __name__ == '__main__':
    main()
