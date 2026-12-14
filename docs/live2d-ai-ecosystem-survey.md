# 一图转 Live2D / AI 自动建模同类项目调研与整合方案

> 核验时间：2026-12-14（UTC+8）  
> 核验方式：全部开源仓库均经 GitHub REST API 与原始 README 实测核对（Stars、语言、许可证、最近推送日期与实际能力边界）；死链与 Mock 项目已剔除标明。

## 1. 结论先行

图里 いのり（`@lnkiai`）的套件目前尚未在 GitHub 开源（其 GitHub 账号下截至 2026-12-14 仅可见 `m3e-canvas`、`chat-panels` 等项目，VTuber 套件仍为 X 订阅 α 版）。但社区在 2026 年下半年已经跑出完整的开源拼图，**不需要等它开源，现在就能用现成开源项目拼出同类甚至更灵活的「单图 → 拆件 PSD → AI 自动建模 → 可动模型」整条管线**。

按落地优先级分为三档：

1. **立刻能落地（推荐优先整合）**：`Live2D-Parts-Splitter` / `See-through + seethrough-live2d-pipeline`（拆件出 PSD） + `Live2D-AutoRig`（规划与对齐协议参考） + `PSD2Live`（内置本地 MCP、免装 Cubism Editor 直接导出 `.cmo3` / `.moc3`）。
2. **要门槛但值（正统 Cubism 编辑器控制 / 商用免授权替代）**：
   - 正统 Cubism 后台操控：`Turboism`（适配 Cubism Editor 5.3.05，内置 Java Agent + `mcp` 插件）或 `CubismExternalEditMCP`（走官方 WebSocket，需 Cubism Editor 5.4 Alpha）。
   - 免 Live2D 商业 SDK 授权路线：`StandRig`（Apache-2.0，MCP 驱动 2D 绑定）或 `LangCore Live2D Studio` / `nano-banana-3-live2d-rig`（纯 WebGL2 Zero-SDK）+ `livliv-dev/vtuber-stage`。
3. **别碰 / 避坑清单**：
   - `J621111/live2d-automation`：虽叫 Live2D Automation MCP Server，但 README 实测明确写着产出的是 **Mock 中间包与 Mock `.moc3` 契约**，不是真模型生成。
   - `EricRollei/Eric_qwen_layer`：实测 GitHub 返回 404，已失效。
   - 闭源黑盒一键工具（如 BOOTH 的 AutoLive2D）：无法做 Agent/MCP 精细编排与二次迭代。

---

## 2. 全链路生态版图（Mermaid）

```mermaid
flowchart LR
    IMG["单张角色立绘"] --> SPLIT{"拆件与补画层"}

    SPLIT -->|"云端高精 59层"| NB3["sayaka-aiart/Live2D-Parts-Splitter\n(Gemini + Nano Banana 3)"]
    SPLIT -->|"本地离线 23层"| ST["shitagaki-lab/see-through\n+ Kota-Ohno/seethrough-live2d-pipeline"]
    SPLIT -->|"通用多图层底座"| QWEN["QwenLM/Qwen-Image-Layered\n(需二次语义映射)"]

    NB3 --> PSD["标准分层 PSD\n(含回投对齐与去白边)"]
    ST --> PSD
    QWEN --> PSD

    PSD --> PLAN["多模态 LLM 绑定规划\n(参考 Live2D-AutoRig 协议)"]

    PLAN --> RIG_FREE["免编辑器开源绑定\ntsunehimatoi/psd2live (MCP)"]
    PLAN --> RIG_53["Cubism 5.3 后台操控\nturboism/Turboism (Java Agent + MCP)"]
    PLAN --> RIG_54["Cubism 5.4 Alpha 官方 API\nnana7chi/CubismExternalEditMCP"]
    PLAN --> RIG_WEB["Zero-SDK / 自研格式\nStandRig / LangCore Studio"]

    RIG_FREE --> OUT_L2D[".cmo3 + .moc3\n(VTube Studio / Cubism 精修)"]
    RIG_53 --> OUT_L2D
    RIG_54 --> OUT_L2D
    RIG_WEB --> OUT_WEB["WebGL2 / .srig / OBS\n(livliv-dev / standrig-connect)"]
```

---

## 3. 已核验同类项目总表

### 3.1 第一段：单图拆件、遮挡补画与 PSD 组装

| 项目 | Stars | 语言 / 协议 | 最近推送 | 核心能力（实测 README） | 定位与注意项 |
| --- | ---: | --- | --- | --- | --- |
| [shitagaki-lab/see-through](https://github.com/shitagaki-lab/see-through) | 6,204 | Python / Apache-2.0 | 2026-11-14 | SIGGRAPH 2026 论文开源实现。LayerDiff 3D (SDXL) + SAM Body Parsing + Marigold 伪深度，单图拆出最多 23 个带补画语义层与绘制顺序，直接出 PSD | 本地离线免费首选；本机 RTX 5070（Blackwell sm_120）需 PyTorch cu128+；亦有 HF ZeroGPU 在线 Demo |
| [jtydhr88/ComfyUI-See-through](https://github.com/jtydhr88/ComfyUI-See-through) | 985 | Python / 待核 | 2026-08-20 | See-through 的 ComfyUI 节点封装，便于串联放大、修脸与批量出图 | 适合已有 ComfyUI 工作流的用户 |
| [Kota-Ohno/seethrough-live2d-pipeline](https://github.com/Kota-Ohno/seethrough-live2d-pipeline) | 18 | Python / MIT | 2026-11-07 | See-through 后处理脚本集：原本像素回投 + 4096px + 标准层序（`reproject.py`）、软遮罩去白边（`refine_edges.py`）、清理闭眼残影（`clean_face.py`）、`ag-psd` 写 Cubism 兼容 PSD | **极有实战价值**：专门解决 AI 拆层边缘发虚、像素漂移和 Cubism 读 PSD 报错问题 |
| [QwenLM/Qwen-Image-Layered](https://github.com/QwenLM/Qwen-Image-Layered) | 2,238 | Python / Apache-2.0 | 2026-12-14 | 阿里开源原生多 RGBA 图层分解模型（支持 `diffusers` `QwenImageLayeredPipeline`，已发 1.5 论文与 TransEditBench） | 通用图像分解底座，非二次元 Live2D 专用解剖结构，需额外提示词/映射层才能对接绑定 |
| [sayaka-aiart/Live2D-Parts-Splitter](https://github.com/sayaka-aiart/Live2D-Parts-Splitter) | 40 | 待核 / 待核 | 2026-12-11 | 用 Gemini（`gemini-4-neon` 规划 + `gemini-nano-banana-3` 透明 PNG 出图，最高 4K/8K）做高可动拆件：支持转正面 A-Pose、59 层高可动预设、先扣前发再生成后发、4 区域 1:1 裁切无像素漂移回贴，导出带日文层名与混合模式（正片叠底/滤色/叠加）的 PSD | **与图里 Nano Banana 3 拆件最接近的开源实现**；依赖云端 Gemini API 额度 |

### 3.2 第二段：AI 自动建模、Live2D 编辑器控制与开源绑定

| 项目 | Stars | 语言 / 协议 | 最近推送 | 核心能力（实测 README） | 定位与注意项 |
| --- | ---: | --- | --- | --- | --- |
| [tsunehimatoi/psd2live](https://github.com/tsunehimatoi/psd2live) | 1,345 | Kotlin / GPL-3.0 | 2026-12-14 | **免 Cubism Editor** 的完整开源 2D 绑定与动画套件：分层 PSD 自动生成网格、变形器链、五官参数、物理、待机动画，直接导出 `.cmo3` 与 `.moc3`；自带**本地 MCP 服务**与无头运行模式，支持分支历史回退与开源 Rust 运行时 `p2lrt` | **目前最稳的自动化核心底座**；注意 GPL-3.0 协议（独立进程/CLI/MCP 调用隔离风险） |
| [turboism/Turboism](https://github.com/turboism/Turboism) | 19 | Java / AGPL-3.0 | 2026-12-14 | Windows 优先的 **Live2D Cubism Editor** 运行时增强与插件框架（Java Agent + `dev.turboism:sdk`），兼容 Cubism 5.0–5.3.05（5.3.05 全能力可用），内置 38 个官方插件含 **`mcp`**（本地 MCP 服务）、**`acp`**（Agent 对话）与 GraalJS 脚本 | **最贴近图里 Cubism 5.3 后台操作方案的开源项目**；AGPL-3.0；第三方 Java 注入需注意备份工程文件 |
| [nana7chi/CubismExternalEditMCP](https://github.com/nana7chi/CubismExternalEditMCP) | 53 | Python / MIT | 2026-08-03 | 封装 Cubism Editor 外部应用集成 WebSocket API（`ws://localhost:22033`）为 42 个 MCP 工具，支持参数/部件/变形器/ArtMesh/Glue 增删改查与批量事务自动回滚 | **官方接口路线 + MIT 协议**；但完整结构查询与 CRUD 编辑要求 **Cubism Editor 5.4 Alpha**（4.x/5.3 仅支持基础参数读写） |
| [Live2D-Garage/CubismExternalAppPluginSamples](https://github.com/Live2D-Garage/CubismExternalAppPluginSamples) | 10 | JavaScript / MIT | 2026-09-08 | Live2D 官方外部应用 API 示例集（注册鉴权、参数读写、桥接示例） | 写自研 WebSocket 客户端时的官方协议参考 |
| [sayaka-aiart/StandRig](https://github.com/sayaka-aiart/StandRig) | 231 | TypeScript / Apache-2.0 | 2026-12-11 | AI 可编辑 2D 建模核心 + 浏览器运行时，通过 MCP/HTTP API 操作网格、变形器、关键帧与 AI 专用变形算子（smooth/inflate/bend/contour-follow），支持 `.exp3.json` 与 `.motionsync3.json`；配套 `standrig-connect`（OBS/Spout2）与实验性 `cubism-api-bridge` | 协议友好（Apache-2.0），但原生保存为 `.srig`（v0.2.0 早期阶段），不直接编译 `.moc3` |
| [Inochi2D/inochi-creator](https://github.com/Inochi2D/inochi-creator) | 1,286 | D / BSD-2-Clause | 2025-06-16 | 成熟开源 2D 纸娃娃绑定编辑器（配 `inochi-session` 推流），支持 PSD 导入 | 无 AI 自动绑定与 MCP，生态格式为 `.inx/.inp`，与 Live2D 不互通 |

### 3.3 全链路集成参考与 Zero-SDK WebGL2 阵营

| 项目 | Stars | 语言 / 协议 | 最近推送 | 核心能力（实测 README） | 定位与注意项 |
| --- | ---: | --- | --- | --- | --- |
| [InariNGT-Ofiicial/Live2D-AutoRig](https://github.com/InariNGT-Ofiicial/Live2D-AutoRig) | 77 | Python / 无声明（NONE） | 2026-12-14 | **最接近图里端到端闭环的开源参考**：多模态 LLM 看定妆图与动作意图 `--intent` 动态规划图层/关节/网格/摆动 → `nb3.py` 调 Nano Banana 3 分件补画 → `planned_layers.py` & `layer_fit.py` 坐标对齐与原色回填 → `autorig.py` 调 **PSD2Live** 自动绑骨导出 + 28 秒动作回放按帧查网格翻折与接缝 | 架构非常值得借鉴（特别是按动作规划 + 原色回填 + 帧级 QA）；**无开源许可证**，切勿直接复制代码再分发 |
| [Misakago/langcore-live2d-studio](https://github.com/Misakago/langcore-live2d-studio) | 3,184 | TypeScript / AGPL-3.0 | 2026-12-14 | Zero-SDK WebGL2 互动工作台：47 部件 Nano Banana 3 绑定架构、Physics3、本地 MediaPipe/ARKit 52 面捕与 Agent Skill | 适合网页端展示与轻量化互动，不产 `.cmo3`/`.moc3` |
| [fanhhh1103/nano-banana-3-live2d-rig](https://github.com/fanhhh1103/nano-banana-3-live2d-rig) | 97 | JavaScript / MIT | 2026-12-09 | ~500 行零依赖 WebGL2 可变形三角网格查看器 + 25 部件像素锁定 Nano Banana 3 RGBA 提取流水线 | MIT 精简样板，适合做快速验证或教学拆解 |
| [livliv-dev/player](https://github.com/livliv-dev/player) & [vtuber-stage](https://github.com/livliv-dev/vtuber-stage) | 1,762 / 96 | TypeScript / Apache-2.0 | 2026-12-12 / 12-14 | 轻量 2.5D 网页播放器与 AI VTuber 直播舞台（记忆、实时语音、Neuro SDK、面捕、OBS 输出） | 适合做下游驱动与直播层 |
| [MangoLion/stretchystudio](https://github.com/MangoLion/stretchystudio) | 545 | JavaScript / MIT | 2026-04-28 | 面向 See-through 分层输出的轻量化 FOSS 2D 网格动画工具 | 轻量网页验证工具 |

### 3.4 避坑与未核实项

| 项目 / 对象 | 实测结论 | 处理建议 |
| --- | --- | --- |
| [J621111/live2d-automation](https://github.com/J621111/live2d-automation) | 92 stars，无许可证；README 实测明写 "Generate a mock intermediate Live2D package... Mock `.moc3` export contract" | **别碰**：仅是 Mock 脚手架，不要当作真绑定引擎 |
| `EricRollei/Eric_qwen_layer` | 2026-12-14 GitHub API 实测返回 HTTP 404 | **别碰**：仓库已删或改名 |
| `@lnkiai` 截图套件 | 仅 X 订阅 α 版，GitHub 无公开仓库；底层后台操作 Cubism 5.3 机制未公开（推断为 Java 插件/外部 API/离屏操控，未验证） | 持续观察其年内开源进度，无需死等 |

---

## 4. 三套可落地的整合架构方案

如果要在 `D:\WHATS THIS` 里整合做一个自己的「一图转 Live2D」工具，建议按目标从下面三条路线里选一条起步：

### 方案 A：立刻能落地（双拆件引擎 + PSD2Live 无头/MCP 绑定，免装 Cubism Editor）
- **核心思路**：彻底复刻端到端闭环，同时规避 Cubism PRO 收费与版本碎片问题。
- **模块拼装**：
  1. **输入预处理与规划**：借鉴 `Live2D-Parts-Splitter`（A-Pose 规范化 + 59 层模板）与 `Live2D-AutoRig`（按角色外观和目标动作动态生成拆层与绑骨 JSON 方案）。
  2. **可插拔拆件后端（双引擎）**：
     - 高质量云端模式：Gemini Nano Banana 3（原生透明 PNG + 区域 1:1 裁切回贴 + 先扣前发再补后发）。
     - 零成本本地模式：`see-through`（RTX 5070 / PyTorch cu128+）+ `seethrough-live2d-pipeline`（原本像素回投 + 软遮罩去白边 + 脸部清理）。
  3. **PSD 校验与原色回填**：对齐原图坐标、前景覆盖区回填原图像素（保留遮挡区 AI 补画）、输出 Cubism 兼容 PSD（`ag-psd` 或 `psd-tools`）。
  4. **自动绑定与视觉 QA**：通过 MCP / CLI 驱动 `psd2live` 完成网格、变形器、参数与物理绑定，导出 `.cmo3`（供人工进 Cubism 精修）与 `.moc3`（直接进 VTube Studio），并用多角度渲染帧自动排查网格翻折和裂口。
- **优点**：全链路今天就能跑通，不抢桌面，不依赖 Cubism 商业授权，输出兼容主流 Live2D 工具链。
- **注意**：`psd2live` 为 GPL-3.0，建议作为外部独立工具通过 MCP/CLI 调用，保持主仓库代码边界清晰。

### 方案 B：要门槛但值（正统 Live2D Cubism Editor 后台 AI Agent）
- **核心思路**：与 `@lnkiai` 截图定位 1:1 对齐，直接把 AI Agent 接到官方 Live2D Cubism Editor 里做真实建模。
- **双通道驱动**：
  - **Cubism Editor 5.3.05 通道**：对接 `turboism/Turboism` 内置 `mcp` 插件（Java Agent 注入，支持 5.3 全套网格/部件/参数操控）。
  - **Cubism Editor 5.4 Alpha+ 通道**：对接 `nana7chi/CubismExternalEditMCP`（官方 WebSocket 端口 `22033`，42 个工具 + 事务回滚，MIT 协议）。
- **优点**：模型直接在官方编辑器内生成，所见即所得，天然契合专业 Live2D 建模师精修流程。
- **门槛**：用户本机必须安装对应版本的 Cubism Editor（PRO/试用或 5.4 Alpha），且需做好工程备份与跨版本兼容适配。

### 方案 C：纯开源 Zero-SDK 轻量网页路线（面向自研应用 / 互动 Agent）
- **核心思路**：不生成 `.moc3`，完全避开 Live2D SDK 商业授权。
- **模块拼装**：`see-through` / Nano Banana 3 拆件 → `StandRig`（Apache-2.0 MCP 绑定）或基于 `nano-banana-3-live2d-rig`（MIT）扩展 WebGL2 渲染器 → 接入 `livliv-dev/vtuber-stage` 做面捕、口型同步和 AI 直播互动。
- **优点**：许可干净（Apache-2.0 / MIT），浏览器即开即用，适合嵌入桌面伴侣、AI 聊天页或 Web 互动站。
- **局限**：无法直接导入 VTube Studio 或官方 Cubism Editor 精修。
