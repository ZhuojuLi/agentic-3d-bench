# agentic-3d-bench（中文说明）

[![CI](https://github.com/ZhuojuLi/agentic-3d-bench/actions/workflows/ci.yml/badge.svg)](https://github.com/ZhuojuLi/agentic-3d-bench/actions/workflows/ci.yml) ![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue) ![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-green)

面向 **Three.js r180** 与 **Blender 4.2+/5.0+ Cycles** 多轮视觉自纠错 3D 代码 Agent 的**容器加固评测 Harness、两阶段黑盒主动多机位 3D 裁判（Active Multi-Camera Judge v2）、公开安全 HTML 对比报告生成器**，以及**视觉评审 → 精准返修（Visual-Critique → Surgical-Repair）上下文蒸馏后训练飞轮**。

## 为什么需要两阶段黑盒主动裁判

传统静态单图评测存在两类盲区：预设单视角截图容易漏检背面镂空、底部悬空（`z > 0`）、部件穿模与交互控件失效；而直接向多模态裁判暴露源码又容易受注释注入干扰，破坏盲评公平性。本仓库将 **Stage-1 黑盒离线主动多机位巡检（冻结分数与缺陷清单）** 与 **Stage-2 去注释源码根因诊断（字节级断言 Stage-1 分数不变）** 严格解耦，同时兼顾公平评测与可训练的代码级根因信号。

## 30 秒离线快速验证（纯 CPU，无需 GPU / Docker / API Key）

```bash
pip install -e ".[dev]"
pytest -q && python scripts/check_sanitization.py
python examples/run_synthetic_demo.py --out-dir /tmp/agentic_3d_demo
```

实机多轮渲染评测需配置 `.env`（参考 `.env.example`）与可选阈值配置 `config.example.yaml`，并构建本地加固沙箱镜像：

```bash
docker build -f docker/Dockerfile.sandbox -t bench-3d-sandbox:local docker
python scripts/run_bench_3d_multiturn.py --cases-json examples/sample_bench_cases.json \
  --arm Candidate=your-model@http://127.0.0.1:8000 --sandbox docker --judge-mode active --out-dir ./runs/demo
```

## 核心模块架构

- **多轮加固沙箱主控（`scripts/run_bench_3d_multiturn.py`、`scripts/bench_runner/`）**：以 `--read-only --cap-drop ALL --pids-limit 512` 隔离执行 `Write -> ./render.sh -> Read PNG -> Edit` 多轮闭环；内置本地 Three.js r180 CDN 透明拦截（`scripts/render_threejs_multiturn.cjs`）与 Blender 四视角 Cycles + GLB 导出（`scripts/render_blender_multiview_v2.py`）。
- **两阶段主动多机位裁判 v2（`scripts/agentic_3d_judge.py`、`scripts/judge_core/`）**：
  - **Stage 1（`--network none` 黑盒主动巡检）**：Three.js 端内存注入渲染与控制器钩子（`set_camera` 任意球坐标机位、虚拟时钟帧抓取、DOM HUD 状态差分）；Blender 端基于 `BVHTree` 计算网格表面真实接触/悬空距离（`gap_m`）、启用 OIDN 降噪与匿名化光源/着色器节点遥测；支持单臂五维评分与双盲换位 A/B 裁决。
  - **Stage 2（冻结分数根因诊断）**：剥离 HTML/JS/Python 注释后定位 `root_cause` 与 `fix_hint`，并程序化校验 `_frozen_stage1_signature` 字节级不变。
- **公开安全可视化看板（`scripts/bench_3d_report_template.py`、`scripts/report_core/`）**：生成单臂、双臂 G/S/B 与多臂横向对比静态 HTML + `report_data.json`，自动清洗宿主机路径、RFC-1918 私有网段 IP 与凭据字面量。
- **视觉返修数据飞轮（`scripts/flywheel/`）**：执行 SHA-256 评测集零泄露拦截（`check-leak`）、生成精准返修指令，并在硬缺陷与质量增益门禁（默认 `v1.overall >= 7.5`、`v1.aesthetic >= 7.0`、`Δaesthetic >= +1.0` 或 `Δoverall >= +0.8`）下导出第一人称上下文蒸馏 `rft_context_distilled.jsonl` 与 `dpo_visual_pairs.jsonl`。

## 离线实测验证结果

| 验证项 | 实测指标 |
|---|---|
| 离线单元与集成测试套件（`tests/`） | **32 / 32 全部通过**（`100%`，纯 CPU ~2.7s） |
| 仓库级零泄露卫生扫描（`scripts/check_sanitization.py`） | **0 违规项** |
| 示例评测题与禁训哈希（`examples/sample_bench_cases.json`） | **4 道题**（`2` Three.js + `2` Blender，`L2–L3`），**8** 条 SHA-256 禁训哈希 |
| 视觉返修种子题池（`examples/visual_repair_seed_prompts.json`） | **32 道题**（`16` Three.js + `16` Blender，`L2–L4`），与评测集 **0** 碰撞 |
| 离线端到端合成演示（`examples/run_synthetic_demo.py`） | **< 0.2s** 完成双臂看板生成、Stage-2 分数冻结校验与 RFT/DPO 编译 |

## 局限说明与许可

- 离线单测与合成 Quickstart 完整覆盖调度、沙箱命令、盲评去盲、分数冻结、脱敏清洗与数据飞轮门禁；真实 3D 渲染需本机安装 Docker、Blender 4.2+/5.0+ 及 Node.js（`playwright-core` + `three@0.180.0`）。
- 许可证：Apache-2.0（见 [LICENSE](LICENSE)）。
