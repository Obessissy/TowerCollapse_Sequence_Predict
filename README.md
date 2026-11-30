# TowerCollapse · 塔的序列预测

给定一座积木塔最初一秒的观测，预测未来 3–6 秒内每一块的位置与朝向。
本仓库是课程项目 TowerCollapse 子任务二（塔的序列预测）的代码、权重、报告与演示，
并包含**给规划同学（任务三）的推理接口**。

---

## ⭐ 如果你是做规划（任务三）的，只看这一节

**一句话契约**：你给「初始几何 + 前 1 秒真值状态」，我们给「未来 3/6 秒逐块位置朝向 + 整塔倒塌概率」。

```python
import json, sys, numpy as np
sys.path.insert(0, "path/to/tower-seqpred/seqpred")
from infer_api import Predictor

p   = Predictor("weights/p7emp_s0.pt", device="cpu")          # 1.4M 参数，CPU 约 10 ms/次
spec = json.load(open("samples/tc_200002/spec.json", encoding="utf-8"))
qpos = np.load("samples/tc_200002/trajectory.npz")["qpos_primary"]   # [601, 7n]

out = p.predict(spec, qpos, pred_frames=24)
out["pos"], out["rotvec"], out["t"], out["collapse"]
```

| 你给 | 形状 |
|---|---|
| `spec` | 与数据集 `spec.json` 同格式，必须有 `blocks[i].dimensions_m` |
| `qpos_primary` | `[601, 7n]`，60 Hz × 10 s，列顺序与 `spec["blocks"]` 一致 |

| 你拿 | 形状 / 含义 |
|---|---|
| `pos` | `[24, n, 3]` 世界坐标中心（米） |
| `rotvec` | `[24, n, 3]` 旋转向量（rad） |
| `t` | `[24]`，1.08 … 3.00 秒 |
| `collapse` | float，整塔 6 秒内倒塌的概率（已 sigmoid） |

**成本**：完整 10 秒仿真约 0.24 s/候选；只跑 1 秒约 0.024 s，再加 10 ms 前向。
**排序质量**：360 个候选上 AUC **0.9938**，每塔推荐 **40/40**（`python planner/run_bench.py` 可复现）。

👉 **完整契约、权重选择、风险分与失效条件见 [`planner/README.md`](planner/README.md)**，
可运行示例见 `planner/quickstart.py`，自检见 `planner/check_api.py`。

---

## 仓库结构

```
tower-seqpred/
├── planner/                 ★ 给规划同学的接口与演示
│   ├── README.md            契约 / 权重选择 / 风险分 / 边界
│   ├── quickstart.py        两个样例：4 块稳定塔、18 块倒塌塔
│   ├── check_api.py         自检：与参考输出逐位对拍（不需要训练缓存）
│   ├── run_bench.py         复现「40 塔 × 9 候选」的排序质量
│   ├── risk.py              风险分与候选排序（只有 numpy）
│   ├── make_golden.py       重新生成参考输出
│   ├── golden/              参考输出（*.npz）
│   └── bench/               360 个候选的 1 秒观测窗缓存（1.4 MB，不需要 MuJoCo）
├── seqpred/                 研究代码（97 个脚本：数据生成、缓存、训练、评测、感知、消融）
├── weights/                 四个权重（各 5.4 MB）
├── samples/                 两个样例（spec.json + trajectory.npz + labels.json）
├── report/                  LaTeX 源码 + main.pdf（56 页）+ 十一张图 + 出图/出公式脚本
├── slides/                  讲解稿两版：35 页含公式版、51 页详解版（内容源 + pptx）
└── docs/                    数据口径、指标定义、打分器说明、历史结果总览
```

## 三条命令验证这套东西是通的

```bash
python planner/check_api.py     # 形状/确定性/逐位对拍 + n_max 报错
python planner/quickstart.py    # 看两个样例的预测
python planner/run_bench.py     # AUC 0.9938、40/40、同一 u 档内部 1.00/1.00/0.99
```

依赖只有 `numpy` + `torch`（`pip install -r requirements.txt`）。不需要 MuJoCo、不需要 GPU、不需要数据集。

## 主结果速览

指标：**逐块位移误差 ÷ 该块最短边**，先在块上平均再在帧上平均；主测试集 395 个样本（倒塌 217）。
主指标只报**倒塌子集**——稳定子集上任何方法都「很准」，那里的地板是真值自身的数值沉降 0.0008。

| 输入 / 方法 | 3 秒（倒塌子集） | 说明 |
|---|---|---|
| Block-Transformer（真值状态） | **0.2014** | 持久性基线 0.4575 的 2.3 分之一 |
| 完整视觉链路（从像素） | **0.1517**，倒塌 0.2596 | 感知代价 +11%，动力学模型未重训 |
| 6 秒（一次出全窗） | **0.1639** | 2.5 s 之后走平、不发散 |
| 高塔（7–28 块，743 例） | 0.4141 | 稳定子集 0.0017–0.0025 与块数无关 |

三条主要结论：**(1)** 九类架构/目标函数改动全部落在 ±10% 的种子噪声带内；
**(2)** 真正有效的杠杆是「训练分布匹配部署」（噪声重训 −41%–−55%）与「把感知前端做准」；
**(3)** 误差主要来自模型而非物理随机性（高塔误差是内禀不确定性的 2.6 倍），但该估计依赖单峰假设。

完整推导、全部表格与失败记录见 [`report/main.pdf`](report/main.pdf)。

## 复现完整实验

数据集（约 13.6 GB）与训练缓存（388 MB）不进仓库，生成方式与清洗口径见
[`docs/数据格式与指标.md`](docs/数据格式与指标.md)；重新编译报告与出图见
[`report/README.md`](report/README.md)。

```bash
# 数据（MuJoCo，本机渲染）
python seqpred/generate.py --out data/v3_scale3 --samples 4000 --workers 6 --scale 3.0 --seed0 200001
python seqpred/seqdata.py  --data data/v3_scale3 --out data/cache/v3v4_k13_h24_g2.npz \
       --obs-steps 13 --pred-start 13 --pred-end 37
# 训练（AdamW + 余弦退火 + 每轮验证 + best.pt + 早停）
python seqpred/train.py --cache data/cache/v3v4_k13_h24_g2.npz \
       --splits-file data/cache/splits_v3test.json --epochs 200 --patience 30 --batch 64 \
       --static-dims 28 --out runs/g2_s28
```

## 引用与致谢

- 数据由 MuJoCo 生成，与课程组 V7（Blender/Bullet）协议不共享分布，仅用于方法验证。
- 感知链路用到 YOLOv8-seg（ultralytics）；基线与架构探索参考了 Interaction Networks、Graph Network
  Simulators、Neural ODE，以及 NGFF（ICLR 2026）的乘性门设计，详见报告第 2 节。
- 生成式世界模型探针使用 Wan2.2-TI2V-5B（只作定性对照，未微调）。
