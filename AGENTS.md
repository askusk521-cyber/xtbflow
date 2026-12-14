# xtbflow 项目开发与科研规范（v2：单端零标注量子 RLVR 与开放反应发现）

这份文件是 `xtbflow` 仓库的项目级工作规范。进入仓库后的架构设计、源码修改、
测试、数据审计、RLVR 训练、n2 作业、证据归档与 PR 描述均按本规范执行；若本
规范与用户当前任务冲突，以用户的明确要求为准。历史文档与 `archive/` 仅提供
背景，不能放宽这里的科学和工程边界。

## 课题范式与研究定位

当前课题已从“小型闭壳层单分子监督生成（2026-12-10 v1 收尾）”升级为**面向开
放世界化学反应发现的免标注单端量子可验证强化学习（Single-Ended Quantum RLVR）、
多通道物理搜索自博弈与非统计动力学机制探索（v2 主线）**：

- **核心科学目标**：仅在中性闭壳层 `Transition1x` 完成监督预训练，在**既不提
  供目标产物 `P`、也不提供目标域 `TS` 标注**的前提下，仅输入无标签分布外（OOD）
  反应物 `R`（开壳层自由基、带电离子、重杂原子及大尺度/双分子体系），通过尺寸
  一致电子态条件化守恒流 + 精确 ODE–SDE Flow-GRPO + BE 引导无矩阵鞍点验证 +
  异步解耦物理搜索多通道自博弈，自主发现多样化一阶鞍点、多步反应网络及超越静态
  IRC 的非统计动力学分岔机理。
- **双前置资产融合原则**：
  - 继承 `xtbflow` v1 的**零和投影 BE 电子守恒**、单端洁净目标流、图拉普拉斯
    谐振先验、多势能面认证、动力学路径优先网络扩展及流内引导失效机理依据；
  - 吸收 `SaddleRL` 的**尺寸一致 $O(3)$ PaiNN 向量流**（余弦截断 + 局域有效配
    位数归一化）、端点 Löwdin 电子态条件化、精确 ODE–SDE Flow-GRPO、无矩阵
    Lanczos Morse 谱 + 阻尼 IRC 验证、解耦式 GAD 精英自蒸馏、独立杂化 DFT 黑箱
    审计与变分保守 NVE 准经典动力学（QCT）协议；
  - 保留可选双端模式（`mode="double_ended"`）用于与 `SaddleRL` 做受控消融与对
    齐验证，但**主线研发与核心主张聚焦单端免产物、免标注开放发现**。
- **命名与叙事隔离**：
  - 新建 v2 模块与文档**不得**沿用或模仿 `ReactNexus` 的 `Nexus*` 命名；历史
    `src/xtbflow/single_ended/` 仅作 v1 兼容基线保留，不在其上堆叠混杂命名。
  - 参考资料克隆/解压于被 `.gitignore` 忽略的 `scratch/references/`（`saddlerl/`、
    `prior_work_package/`），视为只读参考，**严禁提交入库**。

## 工作目录和仓库边界

- 项目工作目录固定为 `/home/lhshen/xtbflow`。执行命令时显式使用该目录，不要在
  `/home/lhshen` 根目录直接修改项目文件。
- 开始每项工作先检查 `pwd`、当前分支、工作树、worktree、远端和相关 PR：

  ```bash
  cd /home/lhshen/xtbflow
  pwd
  git status --short --branch
  git worktree list
  git remote -v
  ```

- 一个工作线使用一个独立分支/干净 worktree；**新 v2 工作必须从最新干净的
  `origin/main` 分叉**，堆叠 PR 必须明确记录 base 分支与依赖顺序。不要把合同、
  模型/RLVR 实现、科学数据、训练结果和总进度文档混在同一提交中。
- 不覆盖别人的未提交修改，不在 detached worktree 上直接开发。需要在 n2 运行
  时创建按提交或分支命名的独立执行目录。
- `vendor/mechai_reusable/` 是只读快照，不在原地修改；`archive/` 是历史材料，
  不作为当前实现入口。

## 本地环境和 n2 真实执行环境

### 本地开发机

- 本地源码目录是 `/home/lhshen/xtbflow`，适合阅读源码、设计合同与文档、运行
  Git/静态检查、轻量语法与纯 CPU/mock 单元测试以及准备可复现命令。
- 本地 Python、PyTorch、xTB、tblite、PySCF、CP2K、Slurm 和 GPU 不视为已认证
  的科研执行环境；不得把本地 mock、语法检查或合成势能面单测写成真实量化计算、
  RLVR 收益或 GPU 结果。

### n2 真实执行环境（2026-12-14 实测基线）

- SSH 别名为 `n2`，主机名为 `node2`（192 逻辑 CPU，约 500 GiB 内存）。所有真实
  公开数据下载/解析、SFT/RLVR 训练、量子验证、杂化 DFT 审计、QCT 轨迹与 GPU 基
  准都必须通过 `ssh n2` 执行。
- Slurm 为 21.08.5，分区 `main`，GPU GRES 为 `gpu:pro6000:4`（4× NVIDIA RTX
  PRO 6000 Blackwell，~96 GiB/卡）。GPU 作业必须申请有限时长与明确卡数：

  ```bash
  srun --partition=main --gres=gpu:pro6000:1 --nodes=1 --ntasks=1 \
    --time=00:05:00 bash -lc 'source ~/miniconda3/etc/profile.d/conda.sh; \
    conda activate xtbflow; python -c "import torch; print(torch.cuda.get_device_name(0))"'
  ```

- 已观测的 Conda 环境（根目录 `~/miniconda3`）：
  - `xtbflow`（主训练/半经验环境）：Python 3.10.19、PyTorch 2.10.0+cu128、NumPy
    2.2.6、SciPy 1.15.3、RDKit 2024.03.3、ASE 3.29.0、`tblite`（GFN2-xTB，有限
    差分误差实测 $5.72\times 10^{-7}\text{ Ha/Å}$）、`xtb`（模块报告 20.2）。
  - `xtbflow-qc`（独立 DFT 审计环境）：Python 3.11.17、`PySCF 2.14.0`、`gpu4pyscf`。
  - `xtbflow-cp2k`：CP2K 专用环境；未显式激活并记录可执行文件、版本和协议哈希
    时，不得声称 CP2K 结果。
  - `AIMNet2` 环境（如 `~/xtbflow-runs/review-align-20261009/envs/aimnet`）：调用
    前必须显式核验其元素集合、电荷与开壳层自旋支持契约。
- **外部高保真引擎接入状态（重要约束）**：
  - 截至 2026-12-14，`SC-Rxn-xTB-CC`（`rxnsqm`）、`xTBloom`（`libxtbloom.so`）与
    `GQC-Rxn-3c`（`gqc-rxn`）**尚未安装于 `n2`**。所有代码必须通过可插拔的统一
    `QuantumOracle` 抽象接口与环境变量/配置文件接入后端，**严禁在源码中硬编码
    `/home/jzzeng/...` 或 `/data/jzzeng/...` 路径**；后端缺失时须明确报错退出。
  - 在上述高保真引擎同步就位前，立即可用路径为 `tblite` GFN2-xTB（及经资格核
    验的 `AIMNet2`）配合独立 `xtbflow-qc`（`PySCF` / `GPU4PySCF` 杂化 DFT）实施
    非循环审计。
  - `GenerativeQC` CUDA 半局域泛函力（LDA/PBE/PBE0/r2SCAN）已在
    `docs/GENERATIVEQC_BRIDGE.md` 中证实未通过有限差分核验，**继续保持隔离**，
    禁止用作参考标签或 RLVR 奖励。
- n2 原始数据、缓存、模型权重和私有路径不得提交到仓库；仓库只提交来源 URL、大
  小、SHA-256、字段审计和摘要。`~/xtbflow/xtbflow-exec-*` 等历史执行目录含未提
  交改动时绝不覆盖，新作业须创建按分支或提交命名的独立执行目录。

开始 n2 工作前至少检查：

```bash
ssh n2 'hostname; source ~/miniconda3/etc/profile.d/conda.sh; conda activate xtbflow; \
  python --version; python -c "import torch; print(torch.__version__)"; \
  command -v sbatch; command -v srun; git --version; squeue -u "$USER"'
```

## 科学边界、数据防泄漏与 RLVR 防投机红线

### 1. 电子态、单位与隔离边界

- 所有模型、验证器与 `QuantumOracle` 接口边界必须显式声明 `charge`、`multiplicity`
  （或明确换算 `uhf = multiplicity - 1`）以及物理单位（公开坐标默认 `Å`，原子单
  位内部接口明确标注 `_bohr`、`eh`、`eh_bohr` 或 `ha_ang`）。
- 缺失 charge、multiplicity、单位、原子映射、母反应/反应族分组、来源许可证或重叠
  审计时，使用明确的 `unknown`/`quarantine` 状态，不猜测、不默认中性单重态、不用
  元素序列代替 atom-map 证据。
- `ReactionQMRecord` 只负责来源解析和审计，保持 `quarantine`；不得新增旁路。

### 2. 零泄漏输入防火墙

- **单端推理与单端 RLVR 防火墙**：输入严格限定为**仅反应物信息**（`Z`、`X_r` 或
  2D 连接图、`B_r`、`charge`、`multiplicity`、仅由反应物计算的电子态特征
  $[q_r, s_r, W_r, \dots]$ 与环境描述）。**严禁**传入产物 `P`、过渡态 `TS`、事
  件标签、盲测标签或由参考结果反选的环境参数。
- **双端消融模式防火墙**：仅用于与 `SaddleRL` 对齐或受控消融；端点原子映射与
  IDPP/Löwdin 特征必须严格仅依赖 `(R, P)`，并在 RLVR rollout 前显式清除
  `ts_coords_ang`。
- 盲测集与无标签 RL 池必须保持严格零重叠隔离；盲测标签不得反馈训练、奖励调参、
  选模或阈值选择。

### 3. 在线量子 RLVR 与解耦自博弈红线

- **同策略信用分配严格解耦**：Flow-GRPO 的群组相对优势必须严格基于**未经任何几
  何精修（无 GAD/OptTS）的原始 SDE 采样**计算；GAD / P-RFO 物理搜索仅在独立异
  步支路执行，用于收获通过严格验证的精英鞍点并经离策略 CFM 自蒸馏回策略。
- **单端防模式坍塌约束**：
  - 必须强制 `one_R` 拓扑门控：`both_R`（构象回环）与 `no_R`（未连接反应物）不得
    获得正向终端 IRC 奖励；
  - 必须使用规范通道键 $\kappa = \mathrm{canon}(G_P, \Delta B)$ 实施组内通道去重/
    多样性奖励与按 `(reactant_id, channel_key)` 索引的多通道精英表；
  - 必须记录并汇报单反应物独立有效通道数、尺度/象限均衡采样配比、解析 KL 散度与
    中性锚点回放权重，防止策略坍塌或分布内遗忘。
- **严禁神经代理冒充 RLVR 物理验证器**：`EndpointSimulator` 等神经网络筛子仅可
  用于推理期加速与诊断，**严禁**在 RLVR 训练中充当奖励预言机。
- **非循环黑箱杂化 DFT 审计（奖励投机防火墙）**：
  - 独立杂化 DFT 审计员（`PySCF`/`GPU4PySCF` 杂化泛函或 `GQC-Rxn-3c`）**全程禁
    止**参与预训练、RLVR 奖励、验证集早停或超参数选择；
  - 任何宣称 RLVR 有效或突破数据壁垒的结论，必须同时给出：① 独立黑箱杂化 DFT 一
    阶鞍点率、核力残差、能垒 MedAE/MAE；② 不同保真度验证器对照（至少含 `GFN2-xTB`
    对照以刻画奖励投机相边界）；③ 95% Wilson / Bootstrap 置信区间与配对
    McNemar / Wilcoxon 检验。
- **物理认证层级与失败状态严禁混淆**：
  - 明确区分五个层级：(1) 在线无矩阵 Lanczos + 阻尼 IRC；(2) 全套代理势 TRIC
    OptTS + 精确 Hessian（唯一虚频 $\nu_1 < -50\text{ cm}^{-1}$ 且 $\nu_2 > -20\text{ cm}^{-1}$）
    + 双向 IRC；(3) MLIP 几何上的真 DFT 单点能复核；(4) 全套真 DFT OptTS + 解
    析 Hessian + 双向 DFT IRC；(5) 变分保守 NVE 准经典动力学（必须报告总轨迹数、
    中位 NVE 能量漂移 `kcal/mol`、回穿率与超时率）。
  - 失败必须按真实阶段建账：`not_run`、`clash`、`scf_fail`、`non_index1`、
    `irc_disconnected`、`both_R`、`no_R`、`budget_exhausted`、`report_write_failed`
    不得合并成单一状态，账本必须保留所有已消耗调用、时间与资源。

## 数学与物理不变量强制测试门禁

凡涉及流模型、ODE–SDE 策略梯度、守恒投影、量子 Oracle 适配或无矩阵验证器改动，
均须通过对应不变量测试：

1. **$O(3)$ 等变与零质心**：随机正交旋转 + 平移下输出等变误差 $< 2\times 10^{-5}$，
   质心漂移 $< 10^{-5}$。
2. **BE 电子守恒**：对称误差精确为 `0`，零和投影漂移（float64）$< 10^{-15}$。
3. **ODE–SDE 对数概率一致性**：`sample_sde` 与 `evaluate_sde_policy` 逐步对数概
   率差值 $< 10^{-5}$，KL 散度在 $\theta=\theta_{\mathrm{ref}}$ 时精确为 `0`。
4. **Oracle 梯度资格**：接入 Lanczos、GAD 或 NVE QCT 前，必须通过中心有限差分力
   一致性核验并记录实测误差上限。
5. **无矩阵 Lanczos 谱对齐**：在解析双阱合成势（`HarmonicSaddleMockOracle`）上，
   无矩阵 Lanczos 最低虚频须与全数值 Hessian 一致（$< 1\text{ cm}^{-1}$）。

## 工具、证据与文档规范

- 优先使用 `rg`（若本地未安装则用 `git grep` / `grep`）；命令执行显式定位在
  `/home/lhshen/xtbflow`。只读检查可并行，编辑、提交、推送和依赖前序输出的动作
  顺序执行。
- 修改前先阅读目标模块、相关测试、`configs/resources.yaml`、数据合同和对应
  `docs/` 文档。新增脚本入口须明确输入、输出、单位、电子态、失败状态与资源上限。
- 文档中的每条 n2/Slurm 命令都必须可重放，包含工作目录、分支或 commit、环境激
  活、时间/调用/磁盘预算和输出路径。
- 每个真实阶段产生独立证据文件，优先放于 `docs/evidence/`，文件名带日期或唯一运
  行标识，不得覆盖历史证据，失败报告同样保留。报告至少包含执行主机、源码 SHA、
  配置/协议哈希、来源资产哈希、环境版本、资源消耗、状态、Claim Limits 与未完成项。
- **证据分级与诚实声明**：撰写规划、报告与论文时严格区分 **[A 级｜本地实测事实]**、
  **[B 级｜外部公开摘要（未全文/代码复现）]** 与 **[C 级｜待验证假设]**；软件
  smoke/fixture 只能证明可运行性，不能外推为化学准确性或架构领先。

## 测试、提交和 PR

- 项目目录：`src/xtbflow/`（可安装包）、`tests/`（pytest 合同与物理不变量测试）、
  `tests/reusable/`（标准库/PyTorch 可复用测试）、`configs/`（协议、资源和清单）、
  `scripts/`（有界入口）。
- 代码风格：Python 3.10+、四空格、类型注解、小而明确的函数；测试名 `test_*.py`
  与 `test_*`。
- 目标环境可用时运行：

  ```bash
  PYTHONPATH=src:vendor/mechai_reusable pytest -q
  PYTHONPATH=src:vendor/mechai_reusable \
    python -m unittest discover -s tests/reusable -p 'test_*.py'
  python scripts/validate_bootstrap.py
  ```

- 在干净分支上有意修改受清单保护的文件后，在同一提交中用
  `python scripts/validate_bootstrap.py --refresh` 更新 `bootstrap_inventory.json`
  并重新验证，禁止手工伪造哈希。
- 提交标题使用 `feat:`、`fix:`、`test:`、`docs:` 或 `chore:`，保持单一目的。PR 须
  写明改动、关联 issue、测试命令、n2 命令与 commit、数据/配置哈希、真实结果、
  Claim Limits 与未完成项。
- 不自动合并 PR，不强推覆盖他人分支，不提交凭据、私有数据、模型权重、`scratch/`
  参考资料或无界作业配置。

## 开始和结束检查清单

开始前：确认工作目录为 `/home/lhshen/xtbflow`，确认分支/worktree 是否基于最新
干净 `origin/main`，确认任务是否需要 n2 及所需 Oracle 能力，确认预算上限与输出
路径不会覆盖历史证据。

结束前：运行匹配测试与物理不变量检查，执行 `git diff --check`，在干净提交前同
步检查/刷新 `bootstrap_inventory.json`，记录 n2 主机/环境/commit/哈希/资源/失
败状态，更新必要文档，再提交并推送独立分支。所有未完成项、未验证假设与科学
Claim Limits 必须完整保留在证据与 PR 中。
