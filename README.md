# agentic-3d-bench

面向多轮视觉自纠错 3D 代码 Agent（**Three.js r180 + Blender Cycles**）的**容器加固评测 Harness、两阶段主动多机位 3D 裁判 v2（Active Multi-Camera Judge v2）、交互式可视化报告生成器**，以及**视觉评审 → 精准返修（Visual-Critique → Surgical-Repair）上下文蒸馏后训练飞轮**。

> 主页与完整演进主线：[zhuojuli.github.io](https://zhuojuli.github.io/)

---

## 核心设计理念

传统静态单图评测存在两类系统性盲区：一是单张预设截图容易遮挡背面镂空、底部悬空、部件穿模与交互控件失效；二是静态打分只能给总分，无法在不污染评测公平性的前提下产出可供模型后训练复用的精准代码根因。

本仓库用**三层闭环架构**解耦“安全生成与渲染”“黑盒主动审验与冻结根因诊断”“零泄露后训练数据飞轮”：

```mermaid
flowchart TD
  subgraph L1["第一层：多轮视觉自纠错加固沙箱 (run_bench_3d_multiturn.py)"]
    CASES["L1-L4 评测题集<br/>Three.js r180 / Blender Cycles"] --> AGENT["多轮 Agent 循环<br/>Write → ./render.sh → Read PNG → Edit"]
    AGENT --> SANDBOX["Hardened Docker Sandbox<br/>--read-only · --cap-drop ALL · --pids-limit 512"]
    SANDBOX --> REND["本地离线渲染器<br/>render_threejs_multiturn.cjs (r180 本地拦截)<br/>render_blender_multiview_v2.py (Cycles 4 视角 + GLB)"]
    REND -->|视觉截图 + 运行时诊断| AGENT
  end

  subgraph L2["第二层：两阶段主动多机位 3D 裁判 v2 (agentic_3d_judge.py)"]
    REND --> S1["Stage 1：黑盒主动多机位巡检 (--network none)<br/>judge_inspect_threejs.cjs (set_camera / 时间轴 / HUD Diff)<br/>judge_inspect_blender.py (BVH 表面接触检测 / OIDN / 节点遥测)"]
    S1 --> FREEZE["程序化冻结 Stage-1 分数与缺陷清单<br/>(零源码、零模型名、支持盲评 A/B 换位)"]
    FREEZE --> S2["Stage 2：去注释代码根因诊断<br/>strip_source_comments → root_cause + fix_hint<br/>断言 Stage-1 签名字节级不变"]
    S2 --> REPORT["交互式可视化报告<br/>bench_3d_report_template.py<br/>单臂 / 双盲 GSB / 多臂对比 + 脱敏门禁"]
  end

  subgraph L3["第三层：视觉评审 → 精准返修后训练飞轮 (scripts/flywheel/)"]
    S2 --> LEAK["零泄露门禁 check-leak<br/>SHA-256 碰撞拦截 forbidden_keys.json"]
    LEAK --> REPAIR["On-Policy 精准返修 v0 → v1<br/>build_surgical_repair_brief + 同沙箱复审"]
    REPAIR --> DISTILL["上下文蒸馏与质量门禁 compile-dataset<br/>rft_context_distilled.jsonl (Visual Critic &lt;think&gt; + Patch)<br/>dpo_visual_pairs.jsonl (chosen=v1, rejected=v0)"]
  end
```

### 核心模块清单

| 模块路径 | 职责与核心机制 |
|---|---|
| `scripts/run_bench_3d_multiturn.py` | 统一多轮视觉自纠错评测主控：支持 `host` / `docker` 加固隔离、多臂并发评测、Claude stream-json 轮次/看图/返修遥测解析、Active Judge v2 / Static Judge / 3 票换位盲评 GSB 接入 |
| `scripts/render_threejs_multiturn.cjs` | 离线鲁棒 Three.js r180 无头渲染器：本地 loopback 静态服务透明拦截主流 CDN URL 指向本地 `three@0.180.0`，虚拟时钟确定性抓取 `t0 / mid / end` 三帧、拼接 `strip.png` 并执行 OrbitControls 拖拽探针 |
| `scripts/render_blender_multiview_v2.py` | Blender 4.2 / 5.0 无头脚本执行器与智能四视角 Cycles 渲染器：自动导出 `scene.glb`、区分主体与天空穹顶包围盒、保留场景自带灯光与英雄相机 |
| `scripts/blender_multiview_epilogue.py` | 非侵入式 Blender 多视角后置脚本：在不破坏主图渲染的前提下按主体包围盒补拍侧视、背视与俯视图 |
| `scripts/agentic_3d_judge.py` | 两阶段主动多机位 3D 裁判 v2：Stage-1 离线 `--network none` 主动调机位/时间轴/HUD 交互；Stage-2 去除源码注释后诊断 `root_cause` 与 `fix_hint` 并程序化验证 Stage-1 分数冻结；支持单臂与双盲 A/B 对比 |
| `scripts/judge_inspect_blender.py` | Blender 主动巡检器：`BVHTree` 网格表面级真实接触/悬空距离（`gap_m`）检测、OIDN 降噪与高反弹光线配置、匿名化光源与着色器节点遥测 |
| `scripts/judge_inspect_threejs.cjs` | Three.js 主动巡检器：内存级注入 `WebGLRenderer.render` 与 `OrbitControls.update` 钩子（零磁盘改动），提供裁判接管视角 `set_camera`、匿名化场景图/运动遥测与 DOM HUD 状态 Diff |
| `scripts/bench_3d_report_template.py` | 出版级静态 HTML 评测看板生成器：支持单臂、双臂 G/S/B 对比、N 臂合并、Active Judge v2 证据图与 Stage-2 根因叠加、交互式 Three.js 预览与严格公开脱敏清洗 |
| `scripts/flywheel/build_visual_repair_flywheel.py` | 视觉返修后训练数据编译器：`check-leak` 零泄露校验、`build-repair-brief` 缺陷指令生成、`compile-dataset` 严格收益与零硬缺陷门禁导出上下文蒸馏 RFT 与 Turn-Level DPO JSONL |
| `scripts/flywheel/run_flywheel_pilot.py` | 端到端 On-Policy 视觉返修飞轮调度器（`v0 生成+巡检 → v1 精准返修 → v1 复审 → 数据集编译与报告输出`） |
| `docker/Dockerfile.sandbox` | 轻量加固沙箱基础镜像（工具链以只读方式挂载，支持可选 `APT_MIRROR` 构建参数） |
| `examples/` | 4 道独立合成示例评测题（`sample_bench_cases.json`：2 Three.js + 2 Blender，L2/L3）、对应零泄露哈希索引（`sample_forbidden_keys.json`）及 32 道脱敏 L2–L4 视觉返修训练种子题（`visual_repair_seed_prompts.json`） |
| `scripts/check_sanitization.py` | 仓库级公开卫生与零泄露自动扫描脚本（拦截 `.env`、凭据字面量、宿主机路径与私有 IP） |

---

## 离线测试验证（无需 GPU 或外部模型 API）

全部核心逻辑——Docker 加固命令构造、盲评匿名化与去盲映射、空回复 `max_tokens` 升级重试、源码去注释与 Stage-2 分数冻结断言、流式遥测解析、HTML/JS 语法校验、报告零泄露清洗、飞轮零泄露拦截与 RFT/DPO 编译——均覆盖离线单元测试：

```bash
# 1) 运行全量离线单元测试
python3 -m pytest -q

# 2) 运行仓库级零泄露卫生检查
python3 scripts/check_sanitization.py

# 3) CLI --dry-run 冒烟校验（零外部调用）
python3 scripts/run_bench_3d_multiturn.py \
  --cases-json examples/sample_bench_cases.json \
  --arm Base=demo-base@http://127.0.0.1:8001 \
  --sandbox docker \
  --out-dir /tmp/bench_dry_demo \
  --dry-run

python3 scripts/flywheel/build_visual_repair_flywheel.py check-leak \
  --prompts-json examples/visual_repair_seed_prompts.json
```

---

## 快速上手（完整实机运行）

1. **配置环境变量**：复制 `.env.example` 为 `.env`（切勿提交 `.env`）并填入自定义 OpenAI 兼容多模态裁判端点与工具路径：
   ```bash
   cp .env.example .env
   ```
   支持环境变量优先级：`<PROVIDER>_*` > `JUDGE_*` > `ANIM3D_*` > `OPENAI_*`；工具链通过 `BLENDER_BIN`、`SANDBOX_IMAGE`、`NODE_ROOT`、`PLAYWRIGHT_BROWSERS_PATH` 配置。

2. **构建加固沙箱镜像**（Three.js 实机渲染需在仓库根目录额外安装 `three@0.180.0` 与 `playwright-core`）：
   ```bash
   docker build -f docker/Dockerfile.sandbox -t bench-3d-sandbox:local docker
   ```

3. **运行多轮评测 + 主动多机位裁判 v2**：
   ```bash
   python3 scripts/run_bench_3d_multiturn.py \
     --cases-json examples/sample_bench_cases.json \
     --arm Model-A=your-model@http://127.0.0.1:8000 \
     --sandbox docker \
     --judge-provider default \
     --judge-mode active \
     --out-dir ./runs/demo_run
   ```

4. **独立执行主动裁判或双盲 A/B 审验，并合成对比看板**：
   ```bash
   python3 scripts/agentic_3d_judge.py \
     --arm-dir Base=./runs/run_base \
     --arm-dir Cand=./runs/run_cand \
     --cases-json examples/sample_bench_cases.json \
     --out-dir ./runs/pairwise_audit

   python3 scripts/bench_3d_report_template.py \
     --arm-dir Base=./runs/run_base \
     --arm-dir Cand=./runs/run_cand \
     --out-dir ./reports/demo_compare
   ```

---

## 诚实边界与公开脱敏说明

- **已验证产出**：本仓库内全部评测主控、加固沙箱命令构造、Active Judge v2 两阶段冻结机制、HTML/JS 报告生成器与视觉返修飞轮数据编译器均通过全量离线单测与 CLI 冒烟验证；完整实机渲染依赖本机 Docker、Blender 4.2+/5.0+ 及 Node.js + Playwright/Three.js 运行时。
- **不包含的私有资产**：本仓库为全新整理的脱敏开源版本，**不包含**内部私有评测题集、实机运行产物（`runs/`、`reports/`）、模型权重、`.env` 生产凭据或任何内部网关地址；`examples/sample_bench_cases.json` 中的 4 道示例题与 `examples/visual_repair_seed_prompts.json` 均已做零重叠核验，仅用于功能演示与离线回归测试。
- **自定义脱敏扩展**：如需在导出的公开 HTML/JSON 报告中额外屏蔽团队内部代号，可通过环境变量 `BENCH_REDACT_TERMS="term1,term2"` 注入。

## License

Apache-2.0（见 [LICENSE](LICENSE)）。
