# TowerCollapse · 塔的序列预测与放前物理打分（Sequence Prediction & Pre-Placement Scorer v2）

本仓库包含课程项目子任务二（塔的序列预测）及其面向直觉物理规划的升级版 **Planner Scorer v2** 的完整代码、训练/微调权重、可直接复现评测的缓存数据与全套 MuJoCo 数据生成脚本：

- **v1（序列预测 / 后验模式，`K=13`）**：给定积木塔最初 1 秒观测（13 帧 @12 Hz），一次性预测未来 3–6 秒内每一块的三维位置、朝向（旋转向量）及整塔 6 秒内倒塌概率。
- **v2（放前物理前瞻 / 零仿真模式，`K=1`）**：**无需运行任何 MuJoCo 仿真**，仅输入“已有积木真实状态 + 拟放置新块指令”（$t=0$ 静态构型），单次 GPU 前向（约 1.2 ms/候选）即可预测放上去后 **0.083–3.0 s（含首秒滑动/倾斜）** 的全轨迹与倒塌概率，并提供独立的 **Noisy IPE 容错打分器**（自动识别“名义稳但一抖就塌”的刀尖解）。

---

## 1. 仓库结构

```text
tower-seqpred/
├── seqpred/                         核心研究代码（数据生成、缓存构建、训练、微调、评测、可视化）
│   ├── generate.py                  低塔（3–10 块）MuJoCo 数据生成
│   ├── generate_tall.py             高塔（7–28 块）MuJoCo 数据生成
│   ├── generate_v9_mujoco.py        多样 13 家族（6–60 块）MuJoCo 数据生成（支持完整 3D 四元数）
│   ├── v9_families/                 纯 NumPy 13 家族几何生成器（families.py / geometry.py，零外部依赖）
│   ├── seqdata.py                   v1 缓存构建（K=13 帧观测 → 未来 3–6 s）
│   ├── seqdata_v2.py                v2 放前静态缓存构建（K=1 零仿真、40 维零泄露特征 + 累计质心 + 老 teacher 蒸馏目标）
│   ├── block_transformer.py         Block-Transformer 主模型（约 1.42M 参数，v1/v2 共用主干）
│   ├── train.py                     v1 从头训练（AdamW + 余弦退火 + 每轮验证 + best.pt + 早停）
│   ├── train_v2.py                  v2 放前预测器训练（支持老 teacher 特权蒸馏与在线 SO(2) 旋转增强）
│   ├── finetune_so2.py              v1 高塔在线 SO(2) 旋转增强与跨家族混合微调（方案 A / 方案 B）
│   ├── infer_api.py                 v1 推理接口（需 1 s 观测）
│   ├── infer_api_v2.py              v2 零仿真放前推理接口 + 独立 Noisy IPE 容错打分器（无需 MuJoCo）
│   ├── eval_model.py                v1 标准测试集评测（对比同窗基线）
│   ├── eval_v9_mujoco.py            13 家族 × 3 档复杂度评测 + SO(2) 朝向对齐诊断 + 自动出图
│   ├── score_candidates_v2.py       v2 在 decision_bench 上的 0-sim 评测、Noisy IPE 与真实物理抖动存活率检验
│   ├── plot_planner_v2.py           v2 对比与 Noisy IPE 分析图表绘制
│   ├── viz_v9_compare_gif.py        微调前后四栏同步对比 GIF / 关键帧拼图渲染
│   └── ...                          感知前端、消融、基线等全部实验脚本
├── weights/                         10 个训练/微调权重（v1 7 个 + v2 3 个，各 ~5.4 MB，详见第 2 节）
├── data/                            内置可直接复现的缓存与决策基准（详见第 3 节）
│   ├── cache/                       v1/v2 低塔全量缓存、高塔冻结测试缓存、13 家族微调/测试缓存及划分文件
│   ├── decision_bench/              40 座稳态底座 × 9 个顶部放置候选（360 候选，`kick=0`，v2 零仿真评测基准）
│   ├── v9_mj_test/                  13 家族封存测试集元信息（index.jsonl / meta.json）
│   └── v9_mj_seen_train/            9 已见家族微调集元信息（index.jsonl / meta.json）
├── samples/                         两个原始轨迹样例（spec.json + trajectory.npz + labels.json）
├── docs/                            数据格式、指标口径与实验阶段记录
├── planner/                         面向下游规划任务的快速演示与自检脚本（含 quickstart.py / quickstart_v2.py）
├── report/                          课程报告源码与 PDF
└── slides/                          课程展示文稿
```

---

## 2. 权重清单（`weights/`）

所有权重均基于 `Block-Transformer` 主干（约 1.42M 参数，单文件约 5.4 MB）：

### 2.1 v1 序列预测权重（`K=13`，输入前 1 秒观测）

| 权重文件 | 预测窗 | 训练/微调配置 | 适用场景 |
|---|---:|---|---|
| `weights/g2_s28.pt` | 3.0 s (24 帧) | 低塔全量 `v3+v4`（15,748 例），干净真值状态 | 低塔（3–10 块）真值状态主基线 / v2 蒸馏老 teacher |
| `weights/p7emp_s0.pt` | 3.0 s (24 帧) | 低塔 `v3+v4` + 经验感知误差增强 | 低塔 3 秒，对视觉感知噪声鲁棒 |
| `weights/k73_g2_p7emp_s0.pt` | 6.0 s (60 帧) | 低塔 `v3+v4` 6 秒窗 + 经验感知误差增强 | 低塔 6 秒长时域预测 |
| `weights/perc_mix_s0.pt` | 3.0 s (24 帧) | 低塔干净/感知混合训练 | 低塔通用干净与噪声输入 |
| `weights/v5tall6_base.pt` | 3.0 s (24 帧) | 高塔全量 `v5_tall`..`v5_tall6`（22,325 例，7–28 块） | 高塔微调前基线（小偏航分布） |
| `weights/v5tall6_so2.pt` | 3.0 s (24 帧) | **方案 A**：从 `v5tall6_base` 热启动，在线 $SO(2)$ 随机旋转微调 | 具备全局旋转等变性，零高塔遗忘 |
| `weights/v5tall6_so2_v9seen.pt` | 3.0 s (24 帧) | **方案 B（v1 推荐）**：从 `v5tall6_so2` 热启动，`v5tall6` + `v9_mj_seen_train`（仅 9 已见族）+ 在线 $SO(2)$ | **v1 综合泛化最强**：覆盖高塔、低塔及 13 类复杂几何家族（6–60 块） |

### 2.2 v2 放前物理打分权重（`K=1`，严格 0 仿真，预测 `0.083–3.0 s` 含首秒轨迹）

| 权重文件 | 预测窗 | 训练配置 | 适用场景 |
|---|---:|---|---|
| `weights/v2_base.pt` | 3.0 s (36 帧) | 低塔 `v3+v4` 40 维零泄露放前特征（屏蔽 `u` + 相对 3D 坐标 + 累计上覆质心） | 固定坐标系规则积木塔（`decision_bench` AUC `0.9947` / 40/40） |
| `weights/v2_distill.pt` | 3.0 s (36 帧) | 同上 + 老 teacher (`g2_s28`) `logits + mem` 特权蒸馏（无 SO(2)） | 固定坐标系下首秒/终态轨迹最准（`1s=0.3768`, `stb=0.0005`） |
| `weights/v2_distill_so2.pt` | 3.0 s (36 帧) | **v2 推荐默认**：同上 + 老 teacher 软 `logits` 蒸馏 + 在线 $SO(2)$ 随机旋转增强 | **360° 朝向等变 + 最优概率校准（Brier `0.0085`）+ 适配 Noisy IPE** |

---

## 3. 数据清单（`data/`）与 GitHub 容量说明

受 GitHub 单文件 **100 MB** 硬上限限制，所有 `< 100 MB` 的缓存与基准已直接入库；超限的原始轨迹与高塔全量缓存通过仓库内置脚本完整复现：

| 数据组 | 规模与块数 | 仓库内已包含 | 未直接上传部分与复现方式 |
|---|---|---|---|
| **最终低塔 v1** (`v3_scale3` + `v4_big`) | 15,748 塔，3–10 块 | `data/cache/v3v4_k13_h24_g2.npz`（54.3 MB）<br>`data/cache/splits_v3test.json`（冻结 395 例测试划分） | 原始轨迹 1.56 GB → 用 `seqpred/generate.py` 生成 |
| **最终低塔 v2（放前静态）** | 15,748 塔，`K=1, H=36` | `data/cache/v3v4_v2_k1_h36.npz`（49.3 MB，含 40 维特征与 `g2_s28` 蒸馏目标） | 与低塔 v1 共用原始轨迹 → 用 `seqpred/seqdata_v2.py` 构建 |
| **规划放前决策基准** (`decision_bench`) | 40 稳态底座 × 9 候选 = 360 例（`kick=0`） | `data/decision_bench/`（0.64 MB，完整 `index.jsonl` + 全部候选 `spec`） | 完整入库，可直接 0 仿真复现（亦可用 `seqpred/decision_bench.py` 重造） |
| **高塔** (`v5_tall`..`v5_tall6`) | 22,325 塔，7–28 块 | `data/cache/v5tall6_test743_k13_h24_g2.npz`（11.2 MB，冻结 743 例测试缓存）<br>`data/cache/splits_v5tall6_grown.json` | 原始轨迹 3.47 GB、全量缓存 388 MB → 用 `seqpred/generate_tall.py` + `seqpred/seqdata.py` 生成 |
| **多样 13 家族** (`v9` 家族 × MuJoCo) | 测试 596 塔（13 族）<br>微调 849 塔（仅 9 已见族） | `data/cache/v9_mj_test_k13_h24.npz`（11.3 MB）<br>`data/cache/v9_mj_seen_train_k13_h24.npz`（16.5 MB）<br>`data/v9_mj_{test,seen_train}/{index.jsonl,meta.json}` | 原始轨迹 329 MB（仅渲染 3D GIF 需要）→ 用 `seqpred/generate_v9_mujoco.py` 生成 |

---

## 4. 核心结果速览

### 4.1 v1 低塔与高塔结果（输入前 1 秒观测，预测 1–3/6 秒）

| 实验设置 | 3.0s 倒塌位移 | 备注 |
|---|---:|---|
| 低塔真值状态（`g2_s28`，395 测试例） | **0.2014** | 持久性基线 0.4575 的 1/2.3，AUROC 0.9975 |
| 低塔完整视觉感知链路（像素输入） | **0.2596**（全体 0.1517） | 感知端到端代价 +11% |
| 低塔 6 秒窗一次性预测（`k73_g2_p7emp_s0`） | **0.1639** | 2.5 s 后趋稳不发散 |
| 高塔冻结测试集（7–28 块，743 例） | **0.7350**（`v5tall6_so2`） / **0.7338**（`v5tall6_so2_v9seen`） | 稳定子集 0.0012–0.0025，AUROC 0.9985+，微调零遗忘 |

### 4.2 v1 多样 13 家族（596 封存测试集，任意 360° 初始朝向）微调对比

| 模型 / 基线 | 总体 3.0s 倒塌 | 总体 3.0s 稳定 | 3.0s 旋转(°) | 倒塌 AUROC | `seen` 9 族 AUROC | `unseen` 4 族 AUROC | SO(2) 对齐差 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `v5tall6_base`（微调前） | 3.3524 | 3.5074 | 34.26 | 0.5967 | 0.6001 | 0.5942 | +0.2131 |
| `v5tall6_so2`（方案 A） | 2.7099 | 1.6772 | 31.08 | 0.8348 | 0.8360 | 0.8308 | +0.0066 |
| `v5tall6_so2_v9seen`（方案 B） | **1.6555** | **0.1498** | **25.13** | **0.9607** | **0.9906** | **0.8566** | −0.0038 |
| `persistence_last`（同窗基线） | 3.1155 | 0.0027 | 28.39 | — | — | — | — |

### 4.3 v2 放前物理打分器（严格 0 仿真，预测 $0.083\text{–}3.0\text{ s}$ 含首秒轨迹）

**冻结低塔测试集 `v3test`（n = 395）：**

| 模型 | AUROC | Acc | Brier (↓) | 首秒 1.0s 倒塌位移 | 3.0s 倒塌位移 | 3.0s 稳态漂移 |
|---|---:|---:|---:|---:|---:|---:|
| 静力学基线 / $t=0$ 静止 | 0.9304 | — | — | 1.4985 | 1.9052 | 0.0000 |
| `v2_base` | 0.9994 | 98.23% | 0.0164 | 0.3987 | 0.6198 | 0.0035 |
| `v2_distill`（老 teacher 蒸馏） | 0.9989 | 98.99% | 0.0096 | **0.3768** | **0.5993** | **0.0005** |
| **`v2_distill_so2`**（老 teacher + SO(2)） | **0.9996** | **99.24%** | **0.0085** | 0.3884 | 0.6051 | 0.0006 |

**`decision_bench` 规划放前决策基准（40 塔 × 360 候选，`kick=0`）：**

| 方法 | 仿真 | Overall AUC | 塔内 T-AUC | Top-1 安全命中 | 随机旋转后 AUC | 真实物理抖动存活率 ($\sigma=4\%$) |
|---|---:|---:|---:|---:|---:|---:|
| `baseline_margin_top` | 0 s | 0.6127 | 0.6677 | 35/40 (88%) | — | 87.5% |
| `baseline_cum_com_margin` | 0 s | 0.9859 | 0.9572 | 38/40 (95%) | — | 94.6% |
| `v2_base (0.7p+0.3disp)` | **0 s** | **0.9947** | 0.9938 | **40/40 (100%)** | 0.7638 (`p`) | — |
| `v2_distill (0.7p+0.3disp)` | **0 s** | 0.9883 | 0.9713 | 39/40 (98%) | 0.8499 (`p`) | — |
| `v2_distill_so2 (0.7p+0.3disp)` | **0 s** | 0.9937 | 0.9900 | **40/40 (100%)** | **0.9848** (`p`) | 97.1% |
| **`Noisy IPE s02 (robust_risk)`** | **0 s** | 0.9939 | **0.9950** | **40/40 (100%)** | — | — |
| **`Noisy IPE s04 (p_mean)`** | **0 s** | 0.9908 | 0.9844 | **40/40 (100%)** | — | **99.6% (239/240)** |
| `v1_posterior_1s_sim_REF`（后验上界） | 1 s | 0.9938 | 0.9881 | 40/40 (100%) | — | — |

---

## 5. 完整复现指南

### 5.1 环境配置

```bash
# 1. 核心训练、评测与 v2 零仿真推理依赖（无需 MuJoCo）
pip install -r requirements.txt

# 2. 如需运行 MuJoCo 数据生成、真实抖动验证、出图或渲染 GIF，再安装：
pip install mujoco matplotlib scipy Pillow
```

> 约定：除明确说明外，下列 `seqpred/` 下的命令均默认在 `seqpred/` 目录执行。

---

### 5.2 快速使用 Planner Scorer v2（零仿真 & Noisy IPE，无需 MuJoCo）

```python
import sys
sys.path.insert(0, "seqpred")
from infer_api_v2 import PredictorV2

p = PredictorV2("weights/v2_distill_so2.pt")          # GPU 约 1.2 ms/候选

# 1) 干净放前预测（输入已有块真实位姿 + 候选新块拟放位姿，无需仿真）
out = p.predict(spec)
out["collapse"]        # float: 放上去后 6s 内倒塌概率
out["pos"]             # [36, n, 3]: 0.083 - 3.0s 各块世界坐标（含首秒滑动/倾斜）
out["max_disp_1s"]     # float: 首秒内最大归一化位移

# 2) 独立 Noisy IPE 容错打分（对候选放置加执行微扰，单次批前向）
noisy = p.predict_noisy(spec, n_samples=24, sigma_xy_frac=0.04, sigma_yaw=0.03)
noisy["p_mean"]        # 期望倒塌概率（真实物理抖动验证存活率 99.6%）
noisy["p_q90"]         # 90 分位保守风险
noisy["fragility"]     # p_q90 - p_nominal（刀尖敏感度）
noisy["robust_risk"]   # 综合保守风险分
```

直接跑仓库内置演示与 `decision_bench` 全量复现：

```bash
# 在仓库根目录跑单塔 9 候选演示（无需 MuJoCo）
python planner/quickstart_v2.py

# 在 seqpred/ 目录复现 decision_bench 全表（加 --verify-jitter 可额外运行真实 MuJoCo 抖动存活率检验）
cd seqpred
python score_candidates_v2.py \
  --ckpts v2_base=../weights/v2_base.pt \
          v2_distill=../weights/v2_distill.pt \
          v2_distill_so2=../weights/v2_distill_so2.pt \
  --noisy-ckpt ../weights/v2_distill_so2.pt \
  --noisy-samples 24 --noisy-sigmas 0.02 0.04 0.08 \
  --out ../results/planner_v2/decision_bench_v2.json
```

---

### 5.3 v1 快速评测（使用仓库内置权重与缓存，无需 MuJoCo）

```bash
cd seqpred

# 1) 多样 13 家族封存测试集（596 例）微调前后全表与 4 张对比图
python eval_v9_mujoco.py \
  --cache ../data/cache/v9_mj_test_k13_h24.npz \
  --index ../data/v9_mj_test/index.jsonl \
  --out ../results/v9_mujoco_ft \
  --ckpts Base=../weights/v5tall6_base.pt \
          PlanA_SO2=../weights/v5tall6_so2.pt \
          PlanB_SO2_v9=../weights/v5tall6_so2_v9seen.pt

# 2) 高塔冻结 743 例测试集评测
python eval_model.py \
  --cache ../data/cache/v5tall6_test743_k13_h24_g2.npz \
  --ckpt ../weights/v5tall6_so2_v9seen.pt \
  --split all \
  --out ../results/eval_v5tall6_test743

# 3) 低塔 15,748 例缓存验证
python eval_model.py \
  --cache ../data/cache/v3v4_k13_h24_g2.npz \
  --ckpt ../weights/g2_s28.pt \
  --out ../results/eval_v3v4_g2_s28
```

---

### 5.4 从头训练与微调

所有训练脚本均包含 `AdamW`、`CosineAnnealing` 调度、每轮验证保留 `best.pt` 与早停机制：

```bash
cd seqpred

# --- v2 放前物理打分器（直接使用仓库内置的 49.3 MB 缓存） ---
python train_v2.py --cache ../data/cache/v3v4_v2_k1_h36.npz \
  --splits-file ../data/cache/splits_v3test.json --epochs 120 --patience 25 --batch 64 \
  --out ../runs/v2_base

python train_v2.py --cache ../data/cache/v3v4_v2_k1_h36.npz \
  --splits-file ../data/cache/splits_v3test.json --epochs 120 --patience 25 --batch 64 \
  --distill --kd-cls 0.20 --kd-mem 0.15 --out ../runs/v2_distill

python train_v2.py --cache ../data/cache/v3v4_v2_k1_h36.npz \
  --splits-file ../data/cache/splits_v3test.json --epochs 120 --patience 25 --batch 64 \
  --distill --kd-cls 0.20 --so2 --out ../runs/v2_distill_so2

# --- v1 低塔主模型 ---
python train.py --cache ../data/cache/v3v4_k13_h24_g2.npz \
  --splits-file ../data/cache/splits_v3test.json \
  --epochs 200 --patience 30 --batch 64 --static-dims 28 --out ../runs/g2_s28

# --- v1 高塔 + 方案 A/B SO(2) 微调（需先按 5.5B 构建高塔全量缓存） ---
python train.py --cache ../data/cache/v5tall6_k13_h24_g2.npz \
  --splits-file ../data/cache/splits_v5tall6_grown.json \
  --epochs 200 --patience 30 --batch 64 --static-dims 28 --out ../runs/v5tall6_base

python finetune_so2.py --init-ckpt ../weights/v5tall6_base.pt \
  --cache ../data/cache/v5tall6_k13_h24_g2.npz \
  --splits-file ../data/cache/splits_v5tall6_grown.json \
  --epochs 40 --patience 10 --batch 64 --lr 2e-4 --warmup-epochs 2 \
  --out ../runs/v5tall6_so2

python finetune_so2.py --init-ckpt ../runs/v5tall6_so2/best.pt \
  --cache ../data/cache/v5tall6_k13_h24_g2.npz \
  --splits-file ../data/cache/splits_v5tall6_grown.json \
  --extra-cache ../data/cache/v9_mj_seen_train_k13_h24.npz \
  --extra-val-frac 0.15 --extra-repeat 4 --extra-batch 24 \
  --epochs 25 --patience 8 --batch 64 --lr 2e-4 --warmup-epochs 2 \
  --out ../runs/v5tall6_so2_v9seen
```

---

### 5.5 从零生成原始数据与渲染对比动图（需要 `mujoco`）

```bash
cd seqpred

# A. 最终低塔（v3_scale3 + v4_big → 清洗后 15,748 例；v1/v2 缓存共用）
python generate.py --out ../data/v3_scale3 --samples 4000  --workers 6 --scale 3.0 --seed0 200001
python generate.py --out ../data/v4_big    --samples 12000 --workers 6 --scale 3.0 --seed0 300001
python seqdata.py --data ../data/v3_scale3 ../data/v4_big \
  --out ../data/cache/v3v4_k13_h24_g2.npz --obs-steps 13 --pred-start 13 --pred-end 37
python seqdata_v2.py --data ../data/v3_scale3 ../data/v4_big \
  --out ../data/cache/v3v4_v2_k1_h36.npz \
  --teacher-ckpt ../weights/g2_s28.pt --teacher-cache ../data/cache/v3v4_k13_h24_g2.npz

# B. 高塔全量（v5_tall .. v5_tall6 六批次累加 → 清洗后 22,325 例，7–28 块）
python generate_tall.py --out ../data/v5_tall  --samples 1200  --layers 7  10 --u_lo 0.02  --u_hi 0.35 --seed0 950000  --workers 6
python generate_tall.py --out ../data/v5_tall2 --samples 1500  --layers 10 13 --u_lo 0.01  --u_hi 0.28 --seed0 980000  --workers 6
python generate_tall.py --out ../data/v5_tall3 --samples 2500  --layers 12 16 --u_lo 0.005 --u_hi 0.22 --seed0 990000  --workers 6
python generate_tall.py --out ../data/v5_tall4 --samples 3000  --layers 14 18 --u_lo 0.003 --u_hi 0.18 --seed0 995000  --workers 6
python generate_tall.py --out ../data/v5_tall5 --samples 6000  --layers 14 18 --u_lo 0.003 --u_hi 0.18 --seed0 1010000 --workers 6
python generate_tall.py --out ../data/v5_tall6 --samples 12000 --layers 14 18 --u_lo 0.003 --u_hi 0.18 --seed0 1030000 --workers 6
python seqdata.py --data ../data/v5_tall ../data/v5_tall2 ../data/v5_tall3 ../data/v5_tall4 ../data/v5_tall5 ../data/v5_tall6 \
  --out ../data/cache/v5tall6_k13_h24_g2.npz --obs-steps 13 --pred-start 13 --pred-end 37

# C. 多样 13 家族 × MuJoCo（自包含 v9_families/）与四栏对比 GIF
python generate_v9_mujoco.py --out ../data/v9_mj_test --target-each 8 --max-attempts 65 --seed0 20261207 --workers 12
python seqdata.py --data ../data/v9_mj_test --out ../data/cache/v9_mj_test_k13_h24.npz --obs-steps 13 --pred-start 13 --pred-end 37

python generate_v9_mujoco.py --out ../data/v9_mj_seen_train \
  --families column_stack spiral_stair crane_counterweight space_truss bay_frame jenga_lattice tree_fork composite aspect_mix \
  --target-each 16 --max-attempts 90 --seed0 20269901 --workers 12
python seqdata.py --data ../data/v9_mj_seen_train --out ../data/cache/v9_mj_seen_train_k13_h24.npz --obs-steps 13 --pred-start 13 --pred-end 37

python viz_v9_compare_gif.py --auto-pick --data ../data/v9_mj_test \
  --ckpts Base=../weights/v5tall6_base.pt PlanA_SO2=../weights/v5tall6_so2.pt PlanB_SO2_v9=../weights/v5tall6_so2_v9seen.pt
```

---

## 6. 致谢与说明

- 本仓库物理数据均由 MuJoCo 生成；`seqpred/v9_families/` 中的 13 家族纯 NumPy 几何生成器复用自课程小组的 v9 跨家族塔生成方案，仅用于跨家族 MuJoCo 评测与微调验证。
- 详细的数据格式、指标定义与推理 API 契约见 [`docs/数据格式与指标.md`](docs/数据格式与指标.md) 与 [`planner/README.md`](planner/README.md)。
