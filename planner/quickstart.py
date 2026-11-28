"""quickstart.py -- 最小可运行示例：从 spec + qpos 到「未来三秒每块在哪」。

    python planner/quickstart.py

只依赖 numpy / torch，权重与样例都在本仓库里，不需要 MuJoCo、不需要 388 MB 训练缓存。
"""
import json
import pathlib
import sys
import time

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "seqpred"))

from infer_api import Predictor  # noqa: E402

CASES = [
    # (样例目录, 权重, n_max, 说明)
    ("samples/tc_200002", "weights/p7emp_s0.pt", 10, "短塔 4 块 · 三秒模型"),
    ("samples/tc_990004_tall", "weights/v5tall6_base.pt", 28, "高塔 18 块 · 高塔权重（n_max=28）"),
]


def main():
    for sample, ckpt, n_max, note in CASES:
        folder = REPO / sample
        spec = json.loads((folder / "spec.json").read_text(encoding="utf-8"))
        qpos = np.load(folder / "trajectory.npz")["qpos_primary"]     # [601, 7n]
        n = len(spec["blocks"])

        predictor = Predictor(str(REPO / ckpt), device="cpu", n_max=n_max)
        predictor.predict(spec, qpos, pred_frames=24)        # 预热（torch 首次调用约 1 s）
        t0 = time.perf_counter()
        out = predictor.predict(spec, qpos, pred_frames=24)
        ms = (time.perf_counter() - t0) * 1000

        print(f"\n=== {note}  ({sample})")
        print(f"  块数 {n}   n_max {n_max}   耗时 {ms:.1f} ms（CPU，含特征组装）")
        print(f"  pos    {out['pos'].shape}   rotvec {out['rotvec'].shape}   t {out['t'][0]:.2f}–{out['t'][-1]:.2f} s")
        print(f"  6 秒内倒塌概率 {out['collapse']:.4f}")

        # 底层块几乎不动，看顶层块与「动得最多的那块」才有意义
        move = np.linalg.norm(out["pos"][-1] - out["pos"][0], axis=-1)     # [n]
        top, far = n - 1, int(np.argmax(move))
        for label, i in (("顶层块", top), ("动得最多", far)):
            print(f"  {label}（第 {i} 块）末帧中心 {np.round(out['pos'][-1, i], 4)}"
                  f"   三秒内位移 {move[i]:.4f} m")

    print("\n下一步：`python planner/check_api.py` 对拍参考输出；"
          "`python planner/run_bench.py` 复现「用模型给放置方案排序」的 AUC。")


if __name__ == "__main__":
    main()
