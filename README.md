# xtbflow

**面向单端反应发现的守恒事件—几何流匹配、多阶段物理筛选与自主反应网络探索框架。**

给定反应物（3D 构象或纯 2D 拓扑图），模型在精确满足质量、电荷与价电子数守恒（BE 矩阵零和投影）以及 $SE(3)$ 等变性的约束下，同时生成电子成断键事件与三维过渡态（TS）初猜，再经神经端点模拟器初筛、四级去重剪枝、多势能面 TS/Hessian/IRC 严格物理认证与自主多步动力学网络扩展完成闭环验证。

- **最新收尾实验报告（2026-12-10）**：[`docs/evidence/single_ended_opt_20261210/REPORT_ZH.md`](docs/evidence/single_ended_opt_20261210/REPORT_ZH.md)
- **项目收尾缺口与外部对标审计**：[`docs/CLOSURE_AUDIT_ZH.md`](docs/CLOSURE_AUDIT_ZH.md)
- **历史阶段索引（M0–O2）**：[`docs/STATUS_ZH.md`](docs/STATUS_ZH.md)
- **项目主页**：<https://askusk521-cyber.github.io/xtbflow/>
- **历史存档**：2026-10-06 之前的 README 与状态页存于 [`archive/status_20260930/`](archive/status_20260930/)；更早材料见 [`archive/`](archive/)。

---

## 核心成果总览（2026-12-10 单端闭环收尾）

在 Transition1x 严格零重叠划分（`train=8,046` / `val=220` / `test=254`，35 个未见测试母体，跨划分 **0 分子式重叠、0 SMILES 重叠**）上，完成全部 3-seed 对照训练、10,000 次母体分组配对 Bootstrap 检验、3 套势能面（`AIMNet2-rxn`、`GFN2-xTB`、`AIMNet2-wB97M-D3`）共 13 组物理 TS/Hessian/IRC 验证、2 个未见分子自主多步反应网络，以及全 80 几何真 `PySCF ωB97X/6-31G(d)` 单点交叉验证：

| 验证维度 | 基线（M0 Joint, 3-seed） | 升级后单端闭环（`Arm 3` / `Arm 4` + 筛选） | 核心结论与机读证据 |
| :--- | :--- | :--- | :--- |
| **T1x 3-seed 离线精度**（35 未见母体） | `hit@0.1 = 9.54%`<br>`hit@0.2 = 22.25%`<br>`medEv = 0.3011 Å` | **`Arm 3`（3D 构象）**：`hit@0.1 = 25.57%`（**2.68×**）、`hit@0.2 = 37.16%`（**+67%**）、`medEv = 0.1486 Å`（**−50.6%**）<br>**`Arm 4`（纯 2D 图无 $x_r$）**：`hit@0.1 = 20.06%`（**2.10×**） | 3-seed 母体分组 Bootstrap 严格显著；去对称化 `Arm 5` 显著退化（[`catalog_3seed_bootstrap.json`](docs/evidence/single_ended_opt_20261210/catalog_3seed_bootstrap.json)） |
| **神经端点模拟器 + 四级筛选** | 无前置筛子；重复与无产物通道消耗大量 IRC | `EndpointSimulator` `one_R` 筛选后测试匹配率 **93.9%**；32-候选池剪除 **74.6%** 冗余，`both_R = 0`，产出 **5.37 独立通道/母体**，梯度少 **16%** | 在更低物理调用成本下提高有效通道产出与多样性（[`sim_s0_test_eval.json`](docs/evidence/single_ended_opt_20261210/sim_s0_test_eval.json)） |
| **三势能面真实 TS/Hessian/IRC** | `AIMNet2-rxn` 有效 TS `75.7%`、有效通道 `66.0%`<br>`GFN2-xTB` 有效通道 `61.0%` | **`Arm 3`**：`AIMNet2-rxn` 有效 TS **82.9%** / 有效通道 **72.6%**（精修重原子 RMSD **0.098 Å**）；`GFN2-xTB` 有效 TS **89.0%** / 有效通道 **76.0%**；`AIMNet2-wB97M-D3` 有效通道 **70.0%** | 跨反应 MLIP、通用 DFT MLIP 与零训练半经验势一致占优（[`physical_verification_summary.json`](docs/evidence/single_ended_opt_20261210/physical_verification_summary.json)） |
| **自主多步反应网络 + 真 DFT 单点** | 仅单步开放探索（O2 未发现更低能垒通道） | `C3H5NO2` 自主发现 **18 节点 / 62 严格 TS+IRC 边（83.8%）**；`C5H5NO` 发现 **16 节点 / 35 边**；`PySCF ωB97X/6-31G(d)` **80/80 全收敛** | 4 级理论一致确认 3 步串联路径全局降垒 **19.0–25.8 kcal/mol**（真 DFT：`+104.24 → +81.68 kcal/mol`，[`c3h5no2_4level_analysis.json`](docs/evidence/single_ended_opt_20261210/c3h5no2_4level_analysis.json)） |

### 关键实验配图

![图 1. T1x 目录消融与 3-seed Hit@delta 曲线](docs/evidence/single_ended_opt_20261210/figures/fig1_catalog_ablation_3seed.png)

![图 2. 三势能面真实物理验证与筛选帕累托前沿](docs/evidence/single_ended_opt_20261210/figures/fig2_physical_verification_and_screening.png)

![图 3. C3H5NO2 62 条 TS 势垒真 DFT 交叉验证与 1 步 vs 3 步势能剖面](docs/evidence/single_ended_opt_20261210/figures/fig3_multistep_network_and_dft_sp.png)

---

## 单端模块架构与可复现入口（`src/xtbflow/single_ended/`）

核心实现全部位于 [`src/xtbflow/single_ended/`](src/xtbflow/single_ended/)，配置见 [`configs/single_ended/`](configs/single_ended/)，测试见 [`tests/test_single_ended.py`](tests/test_single_ended.py)：

- **洁净目标守恒流采样器**（`sampler.py`、`backbone.py`、`graph_features.py`）：`NexusConservedFlow` 直接预测洁净 $(\hat{X}_1, \hat{B}_1)$，结合对称边更新等变骨干、16 维拓扑与最短路径距离（SPD）特征、拉普拉斯谐振弹簧先验 $\mathbf{L}_R^{-1/2}$ 与零和电子守恒投影，支持 3D 构象条件（`arm3_full_conformer.json`）与纯 2D 拓扑图无 $x_r$ 模式（`arm4_graph_harmonic.json`），并保留严格的反应物推理防火墙。
- **神经端点模拟器**（`simulator.py`）：`EndpointSimulator`（1.61M 参数）以生成 TS 预测能量定向双端极小值构型与连通图，用于快速判定 `one_R / both_R / no_R`。
- **四级前置筛选**（`screening.py`）：0.15 Å 重原子完全链接聚类 → `EndpointSimulator` `one_R` 筛选 → 50 kcal/mol MLIP 单点能窗 → 反应族内最远点采样（FPS）。
- **物理认证器与多步探索器**（`verifier.py`、`explorer.py`）：统一封装 `AIMNet2-rxn` / `AIMNet2-wB97M-D3` / `GFN2-xTB` 的 TRIC OptTS + 严格一阶鞍点 Hessian + 双向 IRC（含坐标爆炸与超时守卫），驱动基于路径势垒优先级的多轮反应网络扩展。

主要可复现命令入口（原始数据集与模型权重不入库，仅提交哈希；参数详见各脚本 `--help`）：

```bash
# 1. 训练单端采样器（例如 Arm 3 完整构象 / Arm 4 纯 2D 图）
python scripts/se_train_sampler.py --cache <t1x_m0_v1.npz> \
  --config configs/single_ended/arm3_full_conformer.json --seed 0 --out <run_dir>

# 2. 训练神经端点模拟器
python scripts/se_train_simulator.py --cache <t1x_m0_v1.npz> \
  --config configs/single_ended/simulator.json --seed 0 --out <sim_dir>

# 3. 反应物单端采样与 T1x 离线目录评测（内置目标泄露防火墙）
python scripts/se_eval_catalog.py --cache <t1x_m0_v1.npz> \
  --ckpt <sampler_ckpt.pt> --split test --n-samples 32 --nfe 50 \
  --save-candidates <cands.npz> --out <eval.json>

# 4. 三势能面物理 TS / Hessian / IRC 认证（可选 --screen 开启四级筛选）
python scripts/se_verify_physical.py --cache <t1x_m0_v1.npz> \
  --candidates <cands.npz> --engine aimnet2_rxn --aimnet-model <aimnet2_rxn_0.pt> \
  --screen --sim-predictions <sim_preds.jsonl> --out <verify_dir>

# 5. 自主多步反应网络动力学探索
python scripts/se_explore_network.py --cache <t1x_m0_v1.npz> \
  --sampler-ckpt <arm4_ckpt.pt> --simulator-ckpt <sim_ckpt.pt> \
  --aimnet-model <aimnet2_rxn_0.pt> --rounds 3 --branching-factor 3 --out <net_dir>
```

---

## 科学边界与未完成项（Claim Limits）

1. **化学覆盖域**：当前模型权重仅在气相中性闭壳层单分子 CHNO（≤7 重原子，T1x 8,046 训练反应）上训练，不外推至双分子、自由基/带电体系、杂原子（S/P/卤素/金属）或溶剂催化体系。
2. **未暴露盲测集**：T1x 为已暴露公开分布（尽管严格 0 分子式/SMILES 重叠）；`ReactionQM` 按规范继续保持 `quarantine`，不宣称跨数据集盲测确认。
3. **DFT 认证级别**：`C3H5NO2` 全 80 几何 `PySCF ωB97X/6-31G(d)` 属于 MLIP 优化几何上的**单点能量交叉验证**，尚不等同于全套 DFT OptTS + DFT Hessian + DFT IRC 终审。
4. **流内物理引导**：本轮收益来自单端生成模型升级与生成后筛选/验证闭环，采样轨迹内实时物理引导的三大已知瓶颈（窗口窄、曲率错配、步幅过冲）仍属后续研究议题。
5. **模型边界**：`EndpointSimulator` 在 TS 偏离 0.20 Å 时匹配率降至 69.3%，仅作初筛不可替代真实 IRC；纯 2D 图模式 `Arm 4` 不保手性/对映体。

---

## 研究背景与早期基线（M0–O2）

早期核心假设检验（2026-10-07 M0）在 Transition1x 上对联合（并联）与串联速度回归基线进行了无引导同预算对照：无引导、等候选数条件下联合单候选命中率未显著高于串联，差值区间包含 0；随后的 V1a/V1b 探索、流内引导诊断、枚举基线对比与单步开放世界 DFT 认证（O2）记录详见 [`docs/STATUS_ZH.md`](docs/STATUS_ZH.md)。2026-12-10 的单端升级在此基线上完成方法重构与物理闭环。

## 授权、读取顺序与合并审批

仓库所有者于 2026-09-25 指定本仓库，并授权 AI 完整的项目操作权限：Agent 可以修改、提交、推送、测试、维护 issue，并执行有硬上限的项目计算。完整授权不等于已经取得集群连接、无限算力或科学验证结论。

读取顺序：

1. `AGENTS.md`：当前执行指令。
2. `configs/resources.yaml`：授权、资源状态和预算政策。
3. `configs/task.yaml` 与 `configs/public_first_plan.yaml`：任务与阶段验收。
4. `docs/model_design.md`、`docs/data_contract.md`：方法与数据合同。
5. `archive/`：历史记录，不是现行权限或启动顺序。

**所有合并默认必须先经人工明确审批；唯一例外是仓库所有者或其明确委托的人类审批者清楚说明指定范围内“无需审批”。** 该规则适用于所有 PR、所有目标分支和所有合并方式，不因改动较小、仅改文档、测试通过或 AI 自审通过而豁免。审批与豁免须对应具体的 PR 或变更范围，并在 PR 中记录。未获批准时只提交待审变更，不得通过自动合并、直接推送或其他方式绕过审批。详见 [仓库管理规则](docs/REPOSITORY_MANAGEMENT.md)。

## 软件现状

`src/xtbflow` 包含：

- **单端反应发现闭环**：`single_ended/`（`NexusConservedFlow`、`EndpointSimulator`、四级前置筛选、多势能面 TS/Hessian/IRC 物理认证器、多步动力学网络探索器）；
- **基础流模型与基线**：守恒事件流与约束解码（`models/event_flow.py`、`event_decoder.py`）、等变几何流（`geometry_flow.py`）、联合与串联事件—几何流（`joint_flow.py`）、Delta 能量／力模型（`delta_energy.py`）；
- **训练与评估**：事件流、几何流、联合流与单端闭环训练（`training/`、`scripts/se_*.py`），支持断点续跑与母体分组评估（`evaluation/`）；
- **计算器与物理接口**：GFN2-xTB／tblite 适配、xTBloom、CP2K（`calculators/`），单位边界为 Å、Hartree、Hartree/Å；
- **运行时与治理**：有硬上限的计费、重试、缓存账本与数据准入合同（`runtime/`、`data/`、`governance/`）。

`vendor/mechai_reusable/` 是旧工程的不可变快照，通过适配层调用，不在原处修改。模型权重、原始数据和运行输出不入库，只保存在计算节点的运行目录里，仓库中只提交它们的哈希与机读摘要。

## 本地检查（CPU，与 CI 一致）

```bash
python -m pip install -e ".[test,data]"
python scripts/validate_bootstrap.py
python -m unittest discover -s tests/reusable -p "test_*.py"
python -m pytest -q tests --ignore=tests/reusable
```

`validate_bootstrap.py` 只检查清单内文件的完整性，不运行量化计算或训练。修改清单覆盖的文件后，要运行 `python scripts/validate_bootstrap.py --refresh`，并在同一提交里更新 `bootstrap_inventory.json`。

n2 运行环境见 [`docs/ENVIRONMENT_N2.md`](docs/ENVIRONMENT_N2.md)（2026-09-30 核查），之后的变化见 [`docs/STATUS_ZH.md`](docs/STATUS_ZH.md) 与 [`docs/evidence/single_ended_opt_20261210/REPORT_ZH.md`](docs/evidence/single_ended_opt_20261210/REPORT_ZH.md)。主机私有路径通过环境变量或被忽略的本地配置提供，不发布凭据、受限原始数据和封存的测试标签。

## Runnable MVP

The bounded MVP uses one fixed reactant fixture and a serial candidate path.
From a clean checkout, run the dependency-light software demo with:

```bash
PYTHONPATH=src python -m xtbflow.mvp run --config configs/mvp_fixture.yaml
```

The command creates `artifacts/mvp_run_<timestamp>/` containing
`manifest.json`, `candidates.jsonl`, `ledger.json`, `summary.md`, and
`summary.png`. The default `backend=mock` is a deterministic harmonic proxy
labelled `evidence_level=software_demo`; it is not a physical or chemical
result. Request the existing xTB adapter explicitly with:

```bash
PYTHONPATH=src python -m xtbflow.mvp run --config configs/mvp_fixture.yaml --backend xtb
```

An unavailable native `xtb` module is reported as `status=blocked_backend`
with `reason_code=BLOCKED_BACKEND`; it never falls back to mock. Candidate
rows always include status, reason code, attempt, wall seconds, CPU hours and
GPU hours. Replays expose a stable deterministic summary hash.
