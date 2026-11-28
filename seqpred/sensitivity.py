"""sensitivity.py -- how predictable is the collapse AT ALL?

This is the honest way to judge whether our err_pos ~0.41 x edge is good or bad.
Instead of guessing a "floor", we measure the physical sensitivity: take a tower,
run MuJoCo from its exact stored initial state, then add a tiny perturbation to that
state and run again. The divergence of the two futures is the **irreducible
uncertainty** of the task: no predictor that only sees the first second can do
better than that, because the two futures are indistinguishable from the input.

Method detail: spec.json does not store the initial kick, so we do NOT rebuild from
the spec. We seed MuJoCo with the stored `qpos_primary[0]` / `qvel_primary[0]`,
which fully specifies the state, and step both runs with identical settings.

    python sensitivity.py --data ..\\data\\v3_scale3 --samples 100 --eps-m 0.001
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent / 'data'
SUBSTEPS = 8


def rollout_from_state(model, substeps, qpos0, qvel0, n_states=601,
                       perturb_at=None, eps_m=0.0, eps_qvel=0.0, block=0):
    """从给定状态步进 n_states 步。

    `perturb_at`：在**第几个 state** 上加扰动。**这是关键**：
    我们的模型看到的是前 1 秒（state 0..60），所以只有在 state >= 61 施加的扰动
    才是"模型看不见的不确定性"。如果在 state 0 扰动，两种跑法在前 1 秒就会分开，
    那测的是"两个可见地不同的未来"，会把下限**严重高估**。
    """
    import mujoco
    data = mujoco.MjData(model)
    data.qpos[:] = np.asarray(qpos0, float).reshape(-1)
    data.qvel[:] = np.asarray(qvel0, float).reshape(-1)
    mujoco.mj_forward(model, data)
    n = model.nq // 7                      # MjModel 没有 qpos，自由度个数在 nq
    out = np.zeros((n_states, n, 7))
    for t in range(n_states):
        if t:
            if perturb_at is not None and t == perturb_at:
                idx = block if block >= 0 else n + block     # -1 = 顶层块
                q = data.qpos.reshape(n, 7).copy()
                q[idx][0] += eps_m
                data.qpos[:] = q.reshape(-1)
                if eps_qvel:
                    v = data.qvel.reshape(n, 6).copy()
                    v[idx][0] += eps_qvel
                    data.qvel[:] = v.reshape(-1)
                mujoco.mj_forward(model, data)
            for _ in range(substeps):
                mujoco.mj_step(model, data)
        out[t] = data.qpos.reshape(n, 7)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=str(ROOT / 'v3_scale3'))
    ap.add_argument('--samples', type=int, default=100)
    ap.add_argument('--eps-m', type=float, default=0.001,
                    help='扰动量（米），加到第一块的水平位置上')
    ap.add_argument('--perturb-state', type=int, default=65,
                    help='在第几个 state 施加扰动。默认 65 = 观测窗（13 帧 × 5）结束处，'
                         '这是唯一"模型看不见"的地方；设成 0 就变成测前 1 秒的可见差异。')
    ap.add_argument('--perturb-block', type=int, default=-1,
                    help='扰动哪一块：-1=顶层块（最能驱动倒塌）、0=底层块（被压住，'
                         '1 mm 位移会被摩擦吃掉，别用）')
    ap.add_argument('--eps-qvel', type=float, default=0.0,
                    help='额外扰动初速度（m/s），默认 0，只用位置扰动')
    ap.add_argument('--out', default=str(ROOT.parent / 'runs' / 'sensitivity.json'))
    a = ap.parse_args()

    import mujoco
    from render import spec_from_initial_gt
    from tower_sim import build_model

    root = Path(a.data)
    with open(root / 'index.jsonl', encoding='utf-8') as f:
        rows = [json.loads(l) for l in f if l.strip()]
    rows = [r for r in rows if r.get('status') == 'ok'][:a.samples]

    curves = []
    for i, r in enumerate(rows):
        sid = r['sample_id']
        folder = root / 'samples' / sid
        with open(folder / 'spec.json', encoding='utf-8') as f:
            gt = json.load(f)
        with np.load(folder / 'trajectory.npz') as z:
            q0 = z['qpos_primary'][0].copy()
            v0 = z['qvel_primary'][0].copy()
        spec = spec_from_initial_gt(gt, None)
        model, _d, _x = build_model(spec, SUBSTEPS)
        edge = float(np.min([min(b['dimensions_m']) for b in gt['blocks']]))

        A = rollout_from_state(model, SUBSTEPS, q0, v0)
        # 在观测窗口结束处（第 13 个 image frame = state 65）施加扰动
        B = rollout_from_state(model, SUBSTEPS, q0, v0,
                               perturb_at=a.perturb_state,
                               eps_m=a.eps_m, eps_qvel=a.eps_qvel,
                               block=a.perturb_block)

        # 位移（相对各自在施加扰动那一刻的位置）之差，按 image frame（每 5 个 state）取
        t0 = a.perturb_state
        dA = A[::5][:, :, :3] - A[t0][:, :3]
        dB = B[::5][:, :, :3] - B[t0][:, :3]
        diff = np.linalg.norm(dB - dA, axis=-1) / edge     # [73, n]
        curves.append(diff.mean(axis=1))                   # 每帧一个数
        if (i + 1) % 20 == 0:
            print(f'  {i + 1}/{len(rows)}', flush=True)

    C = np.stack(curves)                                   # [S, 73]
    m = C.mean(axis=0)
    print(f'\n扰动 {a.eps_m * 1000:.2f} mm（位置）'
          + (f' + {a.eps_qvel:.4f} m/s（速度）' if a.eps_qvel else '')
          + f'，{len(rows)} 个塔')
    print(f'{"时间":>7}{"两个未来的发散度":>18}')
    for f in (0, 2, 6, 12, 18, 24, 36, 48, 60, 72):
        t = f / 12.0
        print(f'{t:>6.2f}s{m[f]:>18.4f}')
    win = m[13:37]                                          # 我们的预测窗口 1.08–3.0 s
    print(f'\n预测窗口（1.08–3.0 s）内的平均发散度 = **{win.mean():.4f} ×edge**')
    print(f'我们的模型误差                          = 0.4141 ×edge（v3 短塔上是 0.15 左右）')
    print('\n解读：发散度是"看同样的 1 秒、未来却不同"的程度。')
    print('  * 若它和我们模型的误差是同一量级 → 我们的误差主要来自任务的不可约不确定性；')
    print('  * 若它远小于我们的误差 → 还有很大可学空间，模型没学到该学的东西。')

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(dict(eps_m=a.eps_m, eps_qvel=a.eps_qvel, n=len(rows),
                   curve=[float(x) for x in m],
                   window_mean=float(win.mean()),
                   window_p90=float(np.percentile(win, 90))),
              open(out, 'w'), indent=2)
    print(f'[写] {out}')


if __name__ == '__main__':
    main()
