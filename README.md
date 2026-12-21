# Sparse-Harnessing

这是从 `QiWu-Sparse-Harnessing` 整理出的独立 SpMV Harnessing 参考仓库，保留 H0 的可编辑 agent 组件、SpMV 执行与评测代码、INV/DOM/COMPOSE 外层 Harnessing 搜索逻辑，以及对应的测试和基准资产。仓库不包含 API 密钥、A100 登录凭据、运行记录或生成结果。

## 架构概览

```text
一项 SpMV 任务
  └─ 每个矩阵分别启动一个 OpenCode coordinator
       ├─ 读取 H0 的共享指令和 spmv-workflow skill
       ├─ Planner 为当前 kernel 槽生成策略
       ├─ Coder 生成候选源码
       ├─ qiwu_delegate MCP → 宿主执行编译、正确性校验和计时
       ├─ 候选失败或没有改进时，按需调用 Diagnostician
       ├─ 有改进且后续决策需要计数器时，调用 NCU profiling
       └─ 使用完槽位后交回最佳候选，由宿主做最终盲测和评分

  外层 Harnessing
    ├─ 从同一父版本分别生成 INV 通用方案和 DOM 稀疏领域方案
    ├─ 两个已修改分支各自运行完整 SpMV 任务
    ├─ COMPOSE 根据分支证据组合、保留或撤销修改
    └─ 组合版本独立复测，只有完整且几何平均加速比更高时才晋级
```

一次任务内部的 Coder 槽迭代与外层 Harnessing 迭代是两个层级。内层优化 kernel，外层优化 H0 组件。外层一轮按 INV、DOM、COMPOSE 顺序推进，分支未完整评测时不能据此晋级。

## 文件职责

| 路径 | 用途 |
| --- | --- |
| `harnesses/spmv/h0/systemprompt.md` | coordinator 和 worker 共用的任务目标与协作边界 |
| `harnesses/spmv/h0/guardrails.md` | 正确性、评测、资源和安全约束 |
| `harnesses/spmv/h0/LongTermMEMORY.md` | 可复用的 SpMV 实践经验，供 Planner 与 Coder 使用 |
| `harnesses/spmv/h0/skills/spmv-workflow/SKILL.md` | coordinator 的逐矩阵控制流程，包括 Planner/Coder/Diagnostician 调用时机和槽位分配 |
| `harnesses/spmv/h0/skills/spmv-patterns/` | 矩阵结构分类规则和推荐格式 |
| `harnesses/spmv/h0/skills/a100-ncu/SKILL.md` | 何时需要 NCU、如何使用 profiling 工具 |
| `harnesses/spmv/h0/sub_agents/*/AGENT.md` | Planner、Coder、Diagnostician 各自职责和输入输出要求 |
| `harnesses/spmv/h0/tool_descriptions/tool_guidance.md` | coordinator 可调用的 MCP 工具及参数说明 |
| `harnesses/spmv/baseline-empty/` | 不注入 H0 组件的 OpenCode 对照 Harness |
| `harness2/spmv/` | SpMV 上下文、角色委派、MCP 工具、GPU 执行、评测、评分和续跑逻辑 |
| `harness2/cli/spmv.py` | SpMV `check`、`run`、`search` 命令入口 |
| `harness2/spmv/search_policy.py` | 外层 INV/DOM/COMPOSE 搜索和采纳逻辑 |
| `benchmarks/spmv/` | 25 矩阵任务、cuSPARSE-best 快照和 evaluator CUDA/C++ 资产 |
| `configs/spmv/` | 任务、FP32 评测 profile 和 A100 GPU 池配置 |
| `tests/test_spmv.py` | SpMV 工作流、预算、工具、评测和搜索策略的离线回归测试 |
| `scripts/` | 可选的特征抽取、格式树训练和布局快照工具，不是 kernel 运行必需项 |

## 安装与离线检查

需要 Python 3.12 或 3.13。真实 OpenCode 执行使用本地 OpenCode 1.19.5。使用 Node 安装锁定版本：

```sh
npm ci
python -m unittest discover -s tests -v
python -m harness2.cli.spmv check --explain-workflow
python -m harness2.cli.spmv check --harness harnesses/spmv/baseline-empty
```

离线检查读取内置任务和基线元数据，不访问模型服务或 GPU。测试需要 Python 标准库即可运行。

## 模型与运行配置

复制 `.env.example` 中的变量到运行 shell 环境。程序不会自动加载 `.env`。请在本地填入自己的凭据，不要将凭据提交到代码仓库。

```sh
export OPENCODE_API_KEY='your-opencode-key'
export QIWU_SOLVER_MODEL='opencode-go/deepseek-v4.1-flash'
export QIWU_OPENCODE_BIN="$(pwd)/node_modules/.bin/opencode"
export QIWU_MATRIX_ROOT='/data/path/to/matrix_suite_tar'
export QIWU_MATRIX_BATCH_SIZE=25
```

OpenCode Go 的令牌名为 `OPENCODE_API_KEY`。切换其他 provider 时按 OpenCode 配置和 `harness2/spmv/cli_runner.py` 的 provider 分支提供对应环境变量。样例仅列常用配置，不携带密钥。

显式 CLI 参数优先于环境变量，环境变量优先于程序默认值。默认每个矩阵有 5 个 Coder 槽和 10 个 Planner/Diagnostician 辅助槽，coordinator 不占辅助槽。矩阵模型调用并发和 GPU 执行并发分别受控。

## A100 真实运行

真实执行要求 Linux A100 主机、OpenCode 1.19.5、完整 SuiteSparse 输入目录和 `rg`（ripgrep）。开始完整实验前建议先指定少量矩阵做 smoke run。以下命令会调用模型并使用 GPU：

```sh
python -m harness2.cli.spmv run \
  --run-id h0-reference-smoke \
  --matrix-root "$QIWU_MATRIX_ROOT" \
  --batch-size 1
```

完整 25 矩阵任务：

```sh
python -m harness2.cli.spmv run \
  --run-id h0-reference-25 \
  --matrix-root "$QIWU_MATRIX_ROOT" \
  --batch-size 25
```

启动三轮外层 Harnessing：

```sh
python -m harness2.cli.spmv search \
  --run-id h0-search-reference \
  --matrix-root "$QIWU_MATRIX_ROOT" \
  --batch-size 25 \
  --rounds 3 \
  --require-complete-rollouts
```

所有输出写入 `runs/`，包括 manifest、角色输入输出、MCP 调用回执、编译和正确性结果、计时、分支 diff 与采纳决定。API 调用和 GPU 运行有实际成本。不要对已发出但未完成的 rollout 使用同一 run ID 重新发起。

## 指标和边界

新任务基线是 `benchmarks/spmv/baselines/kernelperf-a100-fp32-expanded-cusparse-best-handoff25.json`，来自 QiWu-KernelPerf 的 A100 FP32 expanded `cusparse-best` 快照。任务使用 `handoff25.json` 中的 25 个矩阵，集合性能按逐矩阵相对基线加速比的几何平均计算。当前评测 profile 在 A100 上使用 CUDA 12.2，而快照记录的 cuSPARSE sweep 为 CUDA 13.4.1。跨 CUDA 版本的分数适合作为项目既定比较口径，不能解释为完全同软件栈对照。

评测器会对 Matrix Market `pattern` 输入进行确定性伪随机权重赋值，并用变化向量进行正确性检查。候选源码由宿主编译和验证，模型不能自行报告性能数字作为评分依据。GPU 使用前会检查可用设备和外部进程，性能测量由宿主执行。

## 可选矩阵分析

`scripts/` 下的特征和布局工具用于构造 `--pattern-features` 输入，可选依赖安装方式如下：

```sh
python -m pip install -e '.[research]'
python scripts/build_spmv_layout_snapshot.py \
  --manifest benchmarks/spmv/suites/handoff25.json \
  --matrix-root "$QIWU_MATRIX_ROOT" \
  --output spmv-layout-features.json
python -m harness2.cli.spmv check --pattern-features spmv-layout-features.json
```

特征快照按矩阵 SHA-256 绑定到输入。它改变 Planner 获得的矩阵特征上下文，不改变 correctness 或性能评分定义。
