"""make_golden.py -- 重新生成 planner/golden/ 下的参考输出。

参考输出的作用：让规划同学在不下载 388 MB 训练缓存的前提下，也能验证
「接口 + 权重 + 样例」这一套是通的（`check_api.py` 就是拿它逐位对拍的）。

    python planner/make_golden.py

依赖：numpy、torch；权重与样例都在本仓库内。
"""
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "seqpred"))

from infer_api import Predictor  # noqa: E402

# (样例目录, 权重, n_max, 标签)
CASES = [
    ("samples/tc_200002", "weights/p7emp_s0.pt", 10, "short_4blocks"),
    ("samples/tc_990004_tall", "weights/v5tall6_base.pt", 28, "tall_18blocks"),
]


def load_sample(folder):
    folder = REPO / folder
    spec = json.loads((folder / "spec.json").read_text(encoding="utf-8"))
    qpos = np.load(folder / "trajectory.npz")["qpos_primary"]
    return spec, qpos


def main():
    out_dir = HERE / "golden"
    out_dir.mkdir(exist_ok=True)
    for sample, ckpt, n_max, name in CASES:
        spec, qpos = load_sample(sample)
        p = Predictor(str(REPO / ckpt), device="cpu", n_max=n_max)
        out = p.predict(spec, qpos, pred_frames=24)
        np.savez_compressed(
            out_dir / f"{name}.npz",
            pos=out["pos"], rotvec=out["rotvec"], t=out["t"],
            collapse=np.float64(out["collapse"]),
            collapse_logit=np.float64(out["collapse_logit"]),
            nblocks=np.int64(len(spec["blocks"])),
            n_max=np.int64(n_max),
            ckpt=np.str_(ckpt),
        )
        print(f"[golden] {name}: blocks={len(spec['blocks'])} pos={out['pos'].shape} "
              f"collapse={out['collapse']:.6f}")


if __name__ == "__main__":
    main()
