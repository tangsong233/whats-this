# 一图转 Live2D / AI 自动建模同类项目调研与整合方案

> 核验时间：2026-12-20（UTC+8，在 2026-12-14 初版基础上按 GitHub API 双轴时间窗 + 多关键词交叉全量补扫）
>
> 核验方式：全部开源仓库均经 GitHub REST API、仓库目录树与原始 README/源码实测核对（Stars、语言、许可证、建库与推送日期、实际导出格式与能力边界）；死链、Mock 项目与疑似假破解刷星仓库已剔除标明。

## 1. 结论先行

截至 2026-12-20，单图转 Live2D 开源生态已完成从「纯拆层 + 外挂编辑器」向 **「Agent Skill 编排 + 原生 `.moc3` 直编（MIT） + 开源 Cubism 运行时验证（PurismCore MIT）」** 的跨越。最关键的变化有三条：

1. **彻底绕开 Cubism Editor 与 GPL-3.0 的纯 MIT `.moc3` 闭环已经打通**：`youngstudent2/img2live2d-skill`（MIT）提供了 1,126 行通用 **Cubism 5.0（`csmMocVersion_50`，ABI v5）二进制 `.moc3` 编译器**（支持 BlendShape、颜色池、Glue、二连杆 IK 与 VTS 打包），且与 `SakuraMotion/PurismCore`（MIT，C99 净室开源 Cubism Core 运行时）严格兼容；`bellisji233/live2d-halfbody-skill`（MIT）也已跑通半身直出 `.moc3` 与三维转头投影。
2. **PSD2Live 路线有了成熟 MIT 调优样板**：`shino369/live2d-from-image`（235★，MIT）与已补挂 MIT 的 `InariNGT-Ofiicial/Live2D-AutoRig`（156★，MIT）沉淀了大量 `PSD2Live` 建模模式、动作诊断与帧级回归规则，可直接提升咱们现役 Phase 3 质量。
3. **拆层工艺与 WebGPU/WebGL2 前沿持续抬高画质天花板**：`pengx17/live2d-forge`（562★，MIT，输出 `K2D2` WebGPU）沉淀了 6 段冻结 `layer_ir.json` 与 7 项硬质检门禁；`yuyuyzl/EasyVtuberLive2D`（无证，P2 依赖非商 THA4）在 4K 绿幕窄缝反解、零模糊拓扑保真修边与软硬门限分离上工艺领先（咱们已净室自研吸收其核心边缘算法落地至 `D:\WHATS THIS`）。

按落地优先级分为三档：

1. **立刻能落地（纯 MIT，零许可风险，直接拉满 `D:\WHATS THIS` 上限）**：
   - **短期增益（不换建模底座）**：吸收 `shino369/live2d-from-image`（MIT）的 `PSD2Live` 绑定规则与动作诊断手册，以及 `pengx17/live2d-forge`（MIT）的 7 项结构化质检维度，继续提升现役 `PSD2Live` 路线稳定性。
   - **中期换代（甩掉 GPL-3.0 黑盒，新增 MIT 原生 `.moc3` 直编后端）**：以 `youngstudent2/img2live2d-skill`（MIT Cubism 5.0 `.moc3` 编译器）+ `bellisji233/live2d-halfbody-skill`（MIT 3D 头转投影/三段发物理）为架构参考，配合 `SakuraMotion/PurismCore`（MIT 开源 `.moc3` 离线渲染验证）构建咱们自己的纯 MIT Phase 3 后端，实现零显卡、零 GPL、零商业 SDK 授权障碍的原生 VTube Studio 模型直出。
2. **要门槛但值（编辑器协同 / 高阶离线动作蒸馏）**：
   - 正统 Cubism 后台操控：`Turboism`（AGPL-3.0，Cubism 5.3.05）或 `CubismExternalEditMCP`（MIT，需 Cubism 5.4 Alpha）；开源桌面编辑器关注 `getzipzi/zipzi-2d`（Rust/GPUI + MIT Python SDK，早期 Alpha）。
   - 非商高立体感转头实验：`EasyVtuberLive2D` 的 THA4 `mode_07` 离线 9×9 蒸馏（RTX 5070 可跑，但权重为 CC BY-NC 4.0 仅限非商）。
3. **别碰 / 避坑清单**：
   - `studio-ide62/live2d-cubism-editor`、`wesleyper3ira/live2d-cubism-pro-for-indie`、`Studiolooptree5423/live2d-cubism-pro`：三者均在 2026-12-15 集中建库、短时间刷到 ~390★ 且无有效开源协议，高度疑似假破解版 Cubism 挂马/引流坑（未下载，严禁触碰）。
   - `J621111/live2d-automation`：README 实测仅产出 Mock `.moc3` 契约，非真实模型。
   - `EricRollei/Eric_qwen_layer`：GitHub 返回 404，已失效。
   - 无 LICENSE 仓库（如 `EasyVtuberLive2D`、`fifteen42/live2d-from-art`）：可本地独立安装试跑或做黑盒/方法论参考，严禁直接复制其源码进本仓库。

---

## 2. 全链路生态版图（2026-12-20 更新）

```mermaid
flowchart LR
    IMG["单张角色立绘 / 三视图"] --> SPLIT{"拆件与边缘精修层"}

    SPLIT -->|"云端高精 4K"| NB3["Live2D-Parts-Splitter (MIT)\n+ img2live2d-skill / EasyVtuberLive2D 工艺"]
    SPLIT -->|"本地离线 23层"| ST["shitagaki-lab/see-through (Apache-2.0)\n+ seethrough-live2d-pipeline (MIT)"]
    SPLIT -->|"通用多图层"| QWEN["Qwen-Image-Layered (Apache-2.0)"]

    NB3 --> PSD["抗锯齿分层 4K PSD\n(本仓已落地零模糊拓扑修边 + 色彩反解)"]
    ST --> PSD
    QWEN --> PSD

    PSD --> RIG{"自动绑定与编译引擎"}

    RIG -->|"MIT 直出 .moc3 v5 (推荐换代)"| MOC5["img2live2d-skill moc3_writer (MIT)\n+ live2d-halfbody-skill (MIT)"]
    RIG -->|"免编辑器 MCP (现役)"| P2L["tsunehimatoi/psd2live (GPL-3.0)\n参考 shino369/live2d-from-image (MIT)\n& Live2D-AutoRig (MIT)"]
    RIG -->|"Cubism 编辑器操控"| CUB["Turboism (5.3) / CubismExternalEditMCP (5.4)\n或 zipzi-2d (Rust 开源编辑器)"]
    RIG -->|"非商 THA4 蒸馏 (.moc3 v2)"| THA["EasyVtuberLive2D\n(无证 + THA4 CC BY-NC)"]
    RIG -->|"Zero-SDK WebGPU/WebGL2"| WEB["live2d-forge (K2D2 WebGPU, MIT)\nRuiC-2D / LangCore / NanoLive2D"]

    MOC5 --> VER["离线运行时与帧级 QA\nSakuraMotion/PurismCore (MIT)\n或官方 Live2DCubismCore.dll"]
    P2L --> VER
    CUB --> VER
    THA --> VER
    VER --> OUT[".moc3 / .cmo3 / VTube Studio ZIP"]
    WEB --> OUT_WEB["WebGPU / WebGL2 / OBS 浏览器源"]
```

---

## 3. 已核验同类项目总表（2026-12-20 实测）

### 3.1 第一梯队：原生 `.moc3` 直编器与开源 Cubism 运行时（零编辑器、直出 VTS）

| 项目 | Stars | 语言 / 协议 | 建库 → 推送 | 核心能力（实测 README / 源码） | 对本仓价值与边界 |
| --- | ---: | --- | --- | --- | --- |
| [youngstudent2/img2live2d-skill](https://github.com/youngstudent2/img2live2d-skill) | 56 | JS + Python / **MIT** | 12-12 → 12-15 | 面向 Antigravity + NB3 的商业级六档（T1–T6，至 350 层）Skill：WebGL2 Studio 求解器（3D 变形器、骨骼蒙皮、二连杆 IK、Glue、23 种烘焙表情）+ **`scripts/vts/moc3_writer.py`（1,126 行纯 Python Cubism 5.0 ABI v5 `.moc3` 编译器）** + 6 遍 RGB 溢色图集 + VTS 打包与动作回归检查；纯 Skill ZIP 仅 `624.1 KB` | **最值得整合的 MIT Phase 3 换代母本**：免显卡、免 THA4、免 GPL，原生直出兼容 Core 5.0/5.1 与 PurismCore 的 `.moc3` |
| [SakuraMotion/PurismCore](https://github.com/SakuraMotion/PurismCore) | 64 | C99 / **MIT** | 06-03 → 08-21 | Live2D Cubism Core 的净室开源 C99 重实现（零外部依赖，提供 Windows/Linux/macOS 共享库、WASM 与单头文件版本），可直接加载与求解 `.moc3`（含 ABI v5） | **本地离线验证关键拼图**：配合 MIT `.moc3` 编译器实现完全脱离官方闭源 Core 与 PSD2Live 的全链路离线渲染验收 |
| [bellisji233/live2d-halfbody-skill](https://github.com/bellisji233/live2d-halfbody-skill) | 84 | Python / **MIT** | 10-23 → 12-18 | 半身立绘直出 VTS `.moc3`（免 Cubism Editor / 免网格手编）：真实 3D 头部投影（远眼/远眉透视收窄、远耳滑入脸后）、软脸颊形变、三段滞后长发/双马尾物理、AIUEO 五元音口型与手势快捷键 | **MIT 3D 头转与分层物理极佳参考**；仅面向正面半身且不产 `.cmo3` 工程 |
| [yuyuyzl/EasyVtuberLive2D](https://github.com/yuyuyzl/EasyVtuberLive2D) | 33 | Python / **无 LICENSE** | 12-15 → 12-20 | 4K 绿幕窄缝反解、M0 前发停点与 `ownership.json` 外科拆层、零模糊拓扑修边 + THA4 `mode_07` 离线 9×9 蒸馏 → 纯 Python `.moc3 v2` + 四阶 Bernstein 长发物理 + 60Hz VTS 仿真盲审 | 拆层与边缘工艺极强（本仓已净室自研同类边缘算法）；**仓库无开源协议且 THA4 权重为 CC BY-NC 4.0 非商**，严禁抄码，可本地独立跑测试 |
| [fifteen42/live2d-from-art](https://github.com/fifteen42/live2d-from-art) | 20 | Python / **无 LICENSE** | 09-15 → 12-16 | 实验性 Agent Skill，探索立绘直出 `.moc3` 写入工作流 | 无许可证且成熟度低于前两项，仅作观察 |

### 3.2 第二梯队：PSD2Live / Cubism 生态 Agent Skill 与开源编辑器

| 项目 | Stars | 语言 / 协议 | 建库 → 推送 | 核心能力（实测 README） | 对本仓价值与边界 |
| --- | ---: | --- | --- | --- | --- |
| [tsunehimatoi/psd2live](https://github.com/tsunehimatoi/psd2live) | 1,345+ | Kotlin / GPL-3.0 | — → 12-14+ | 免 Cubism Editor 的开源 2D 绑定与动画套件，内置本地 MCP 服务，直接导出 `.cmo3` 与 `.moc3` | 本仓现役 Phase 3 外部独立引擎（协议隔离） |
| [shino369/live2d-from-image](https://github.com/shino369/live2d-from-image) | 235 | Python / **MIT** | 12-13 → 12-19 | 基于 `PSD2Live` 的 Agent Skill，单图/分层图/PSD → Cubism 5 `.moc3` + VTS + WebGL 预览；内置 `rig-patterns.md`、`motion-diagnostics.md`、`polish-playbook.md`、`rig_tools.py` 与摄像头交互质检 | **现役 PSD2Live 路线的直接 MIT 经验库**，可立即对照补强咱们 `auto_rigger.py` 的绑定策略与穿帮诊断 |
| [InariNGT-Ofiicial/Live2D-AutoRig](https://github.com/InariNGT-Ofiicial/Live2D-AutoRig) | 156 | Python / **MIT**（12/14 后已补挂） | 12-10 → 12-20 | 多模态 LLM 按动作意图动态规划拆层、绑骨与网格 → NB3 分件 → 原色回填 → `PSD2Live` 导出 + 28 秒动作逐帧 QA | **已补 MIT 协议**，其动态动作规划与长序列动作回归思路可直接借鉴 |
| [stvlynn/build-live2d](https://github.com/stvlynn/build-live2d) | 43 | Python / **MIT** | 12-19 → 12-19 | 面向正/侧/背三视图的 Live2D 生产 Skill，覆盖分层、Cubism 绑定、手势动画（挥手/比心/敬礼）与 `scripts/audit.py` 帧级审片规范 | 适合未来扩展多视图/手势动画质检规范 |
| [getzipzi/zipzi-2d](https://github.com/getzipzi/zipzi-2d) | 265 | Rust / GPL-3.0（SDK **MIT**） | 10-24 → 12-18 | Rust + GPUI 原生 2D 建模动画桌面编辑器，支持 Live2D Cubism 参数化与 Spine 骨骼，内置 Python API 与人机共享撤销栈 | 早期 Alpha（格式仍在演进），长期值得跟踪作为开源可视化精修器 |
| [turboism/Turboism](https://github.com/turboism/Turboism) | 19+ | Java / AGPL-3.0 | — → 12-14+ | Windows Cubism Editor 5.0–5.3.05 Java Agent 增强框架，内置 `mcp` / `acp` 插件 | 正统 Cubism 5.3 后台操控方案 |
| [nana7chi/CubismExternalEditMCP](https://github.com/nana7chi/CubismExternalEditMCP) | 53+ | Python / **MIT** | — → 08-03 | 封装 Cubism 5.4 Alpha 官方 WebSocket API 为 42 个 MCP 工具（支持事务回滚） | 依赖 Cubism 5.4 Alpha |

### 3.3 第三梯队：单图拆层、补画与 PSD 组装基础层

| 项目 | Stars | 语言 / 协议 | 最近推送 | 核心能力 | 定位 |
| --- | ---: | --- | --- | --- | --- |
| [shitagaki-lab/see-through](https://github.com/shitagaki-lab/see-through) | 6,204+ | Python / Apache-2.0 | 11-14 | SIGGRAPH 2026 论文实现，单图本地拆 23 层带补画 PSD（RTX 5070 需 cu128+） | 本仓已接入本机 RTX 5070 离线底稿引擎 |
| [QwenLM/Qwen-Image-Layered](https://github.com/QwenLM/Qwen-Image-Layered) | 2,238+ | Python / Apache-2.0 | 12-14 | 通用原生多 RGBA 图层分解底座 | 非 Live2D 专用，需二次语义映射 |
| [sayaka-aiart/Live2D-Parts-Splitter](https://github.com/sayaka-aiart/Live2D-Parts-Splitter) | 40+ | JS / **MIT** | 12-11 | Gemini + NB3 59 层预设、4 区域 1:1 裁切与混合模式 PSD | 本仓 Phase 2 预设与裁切参考源 |
| [Kota-Ohno/seethrough-live2d-pipeline](https://github.com/Kota-Ohno/seethrough-live2d-pipeline) | 18+ | Python / **MIT** | 11-07 | 原图像素回投、软遮罩去白边、闭眼残影清理与 `ag-psd` 写 PSD | 本仓 Phase 1 基线参考源（本仓现已超越其边缘精度） |

### 3.4 第四梯队：Zero-SDK WebGPU / WebGL2 互动阵营（不产 `.moc3`，工程与视觉标杆）

| 项目 | Stars | 语言 / 协议 | 建库 → 推送 | 核心能力（实测 README） | 可借鉴点 |
| --- | ---: | --- | --- | --- | --- |
| [Misakago/langcore-live2d-studio](https://github.com/Misakago/langcore-live2d-studio) | 3,741 | TypeScript / AGPL-3.0 | 12-09 → 12-20 | Zero-SDK WebGL2 互动工作台，47 部件 NB3 架构、Physics3 与本地 MediaPipe/ARKit 52 面捕 | 前端面捕与交互体验参考 |
| [pengx17/live2d-forge](https://github.com/pengx17/live2d-forge) | 562 | JS + Pion / **MIT** | 12-02 → 12-18 | 单图 → `K2D2` WebGPU 虚拟形象：6 段冻结 `layer_ir.json`、6 条原子 CLI 命令、21 骨骼 + 4 节点 S 波头发、2D `form` 法线/AO 与 `strand` 发丝切向场延迟重打光、**7 项硬质检**（framing/geometry/contacts/privacy/structure/rig_head/pixels） | **极佳的 MIT 工程规范参考**：尤其是 `layer_ir.json` 契约与 7 项硬质检拆解；注意不导出 `.moc3` |
| [HRuiCcc/RuiC-2D](https://github.com/HRuiCcc/RuiC-2D) | 433 | Python + Node / **MIT** | 11-06 → 11-24 | 全本地单图 2D 编辑器（`.yxavatar`），免 PSD、免云端生图即可本地分割/绑骨/配音口型/MediaPipe 驱动与 OBS 透明输出 | 极佳的纯本地降级工作流参考 |
| [sayaka-aiart/StandRig](https://github.com/sayaka-aiart/StandRig) | 231+ | TypeScript / Apache-2.0 | — → 12-11 | AI 可编辑 2D 建模核心（`.srig`），支持平滑/膨胀/弯曲/沿轮廓变形算子 | 变形算子参考，不直编 `.moc3` |
| [Return7-T/nano-live2d-studio](https://github.com/Return7-T/nano-live2d-studio) | 119 | JS / **MIT** | 12-09 → 12-11 | NB3 38 层拆分 + 60FPS WebGL2 骨骼绑定 + 52-ARKit 桌宠 | WebGL2 轻量绑定参考 |
| [fanhhh1103/nano-banana-3-live2d-rig](https://github.com/fanhhh1103/nano-banana-3-live2d-rig) | 113 | JS / **MIT** | 12-09 → 12-20 | ~500 行零依赖 WebGL2 三角网格查看器 + 25 部件 NB3 提取 | 精简 WebGL2 样板 |
| [lobehub/lobe-live2d-editor](https://github.com/lobehub/lobe-live2d-editor) | 88 | TS / **MIT** | 12-09 → 12-19 | 浏览器内零后端 WebGL2 立绘转可动编辑器（无 Cubism SDK、无 API Key） | 浏览器端轻交互参考 |
| [Wzhang3912/image2live2d](https://github.com/Wzhang3912/image2live2d) | 54 | Python / Apache-2.0 | 07-10 → 12-12 | 分离角色图层转可复用可绑定 2D 纸娃娃 | 轻量管线参考 |
| [kh4c/Live2dMaker](https://github.com/kh4c/Live2dMaker) | 29 | Python / **MIT** | 12-13 → 12-16 | 面向 Antigravity + NB3 的 4K 交互式工作流（~10–20 次生图，配合本地 `see-through` V3 可压至 ~6–10 次），含 WebGL2 预览与 OBS HUD；明确披露不支持 `.moc3` | 与本仓「NB3 + 本地 See-through」混拼思路高度同构，可参考其对话式外科返修体验 |

### 3.5 避坑与风控清单

| 项目 / 对象 | 实测状态 | 处置建议 |
| --- | --- | --- |
| `studio-ide62/live2d-cubism-editor`、`wesleyper3ira/live2d-cubism-pro-for-indie`、`Studiolooptree5423/live2d-cubism-pro` | 均在 2026-12-15 集中建库、短时暴涨至 ~390★、`NOASSERTION` 协议，描述仿冒官方 Cubism Pro（推断为刷星引流/假破解风险，未下载） | **严禁碰**：不要克隆或运行任何构建物/Release |
| [J621111/live2d-automation](https://github.com/J621111/live2d-automation) | 92★，无证；README 明写仅生成 Mock `.moc3` 契约 | **别碰** |
| `EricRollei/Eric_qwen_layer` | GitHub API 返回 HTTP 404 | **已失效** |
| `yuyuyzl/EasyVtuberLive2D` / `fifteen42/live2d-from-art` | 无开源 LICENSE 文件（前者另含 CC BY-NC 4.0 THA4 权重） | **严禁复制源码进本仓**；仅作方法论启发或本地独立工具测试 |

---

## 4. `D:\WHATS THIS` 终极融合升级路线（2026-12-20 修订）

结合本仓已完成的能力（59 层 NB3 / 拼盘网格 / 本地 RTX 5070 See-through 混拼 + 刚验收通过的零模糊拓扑保真修边与 4K 抗锯齿重建 + PSD2Live MCP 建模桥 + 面板与视觉 QA），建议分两步完成向「全栈 MIT 天花板」跃迁：

### 第一步（立刻能落地，低成本快见效）：补齐现役拆层 + PSD2Live + 7 项质检
1. **拆层与接缝**：保持咱们刚上线的 4K 拓扑保真修边与色彩反解，补上 `ownership` 按角色声明可选层（无翻领跳过 Collar、露耳短发跳过 SideHair）与 `16:9` 眼口局部高分微距裁切，彻底消除全身立绘脸部像素偏稀的问题。
2. **现役 `PSD2Live` 绑定精调**：对照 `shino369/live2d-from-image`（MIT）的 `rig-patterns.md` / `motion-diagnostics.md`，优化咱们 `auto_rigger.py` 的网格密度、参数曲线与后发分层权重，同时把 `qa_detail_sheet` 渲染分辨率提上去。
3. **质检门禁升级**：结合 `pengx17/live2d-forge`（MIT）的 7 项硬检查与软/硬门限分离，把「网格翻面/闭嘴漏口/遮罩错接」设为硬阻断，把启发式数值波动改为带 400% 双底切片复核的软告警。

### 第二步（战略换代，彻底甩掉 GPL-3.0 黑盒与显存门槛）：新增纯 MIT 原生 Cubism 5.0 `.moc3` 后端
1. **直出 `.moc3` v5 编译器**：参考 `youngstudent2/img2live2d-skill`（MIT，`moc3_writer.py`）的 Cubism 5.0 ABI v5 结构，加上 `bellisji233/live2d-halfbody-skill`（MIT）的三维头部投影与三段发物理模型，在 `D:\WHATS THIS` 内新增 `rigging/moc3_compiler.py` 作为 **第二建模后端**（与现役 `psd2live` 并行可选：要 `.cmo3` 进编辑器手修走 `psd2live`，要零黑盒高控原生 `.moc3` + VTS 包走自研 MIT 编译器）。
2. **零授权离线真机验收**：集成 `SakuraMotion/PurismCore`（MIT C99 开源 Cubism Core）做离线 `.moc3` 一致性校验、多角度 60Hz 渲染与逐帧回归测试，彻底摆脱对官方闭源 Core DLL/JS 的强依赖。
