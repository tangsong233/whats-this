# 一图转 Live2D 天花板画质整合实施方案（借用优先 + 精准自研）

> 制定日期：2026-12-14（UTC+8）  
> 目标工作区：`D:\WHATS THIS`（私有仓库 `tangsong233/whats-this`）  
> 核心原则：**能直接借用或集成的成熟轮子绝不重写；只把各家缺失的画质短板与端到端胶水精准自研补齐；所有外部工具与开源许可边界清晰隔离。**

---

## 1. 借用 vs 自研总览（实测核对版）

全部可借用仓库已在 2026-12-14 实测检查过源码树、依赖、许可证与发行包。

| 环节 | 策略 | 来源 / 模块 | 协议与隔离方式 | 为什么这么选（实测依据） |
| --- | --- | --- | --- | --- |
| 1. 59 层高可动规划提示词 + Nano Banana 3 分件 + 黑白底扣图 | **直接借用改造** | `sayaka-aiart/Live2D-Parts-Splitter`（`live2d_prompts.md`、`generate_with_api.py`、`psd_exporter.py`、`gui/`） | **MIT**（保留原版权声明，纳入独立子模块/适配层） | 仅 5 个核心文件，已用新版官方 `google-genai` SDK，自带正面 A-Pose、59 层高可动拆法、先扣前发再补后发、4 区域 1:1 裁切与本地 Web 审图界面 |
| 2. 软遮罩去白边 + 闭眼脸清理 + Cubism 兼容 PSD 写出 | **直接借用改造** | `Kota-Ohno/seethrough-live2d-pipeline`（`refine_edges.py`、`clean_face.py`、`agpsd_build.mjs`） | **MIT**（保留原版权声明，按统一契约封装） | 专门解决 AI 拆件发丝白边、闭眼残影以及 `ag-psd` 写 PSD 兼容 Cubism/混合模式的问题 |
| 3. 本地离线拆件兜底（可选混合模式） | **外部可选调用** | `shitagaki-lab/see-through` | **Apache-2.0**（独立 Python 环境，按需安装；本机 RTX 5070 需 PyTorch cu128+） | SIGGRAPH 2026 开源模型，单图免 API 费拆 23 层，适合做「本地大件初拆 + 云端 NB3 精拆五官发丝」省额度混跑 |
| 4. 自动绑定、网格、物理、渲染与 `.cmo3`/`.moc3` 导出 | **外部独立工具（零改源码）** | `tsunehimatoi/psd2live` v3.13.2（Win x64 便携版约 152MB，含 ffmpeg） | **GPL-3.0**（仅作为本机独立可执行程序安装，通过 `http://127.0.0.1:23871/mcp` Streamable HTTP 通信，彻底隔离协议传染） | 免装 Cubism Editor 直接导 `.cmo3` / `.moc3` 与损失报告；自带完整本地 MCP、Git 分支试跑/回滚、九点转头、2D 布料发丝物理和 Cubism Native 对照预览 |
| 5. 商业级官方编辑器精修（后续可选） | **无代码预留** | Live2D Cubism Editor 5.3.05 + `turboism/Turboism` | AGPL-3.0（外部独立软件，靠标准 `.cmo3` 文件无缝交接） | 本机目前未装 Cubism；日后装好后直接打开产出的 `.cmo3` 即可，不影响当前闭环 |
| 6. 统一编排、断点续跑与项目状态机 | **自研** | `src/wt_live2d/orchestrator/` | 自有代码 | 现有项目各自为政，需统一管理输入、规划 JSON、分步缓存、单层重绘、API 成本估算与端到端 CLI |
| 7. 前景优先坐标对齐 + 可见区原色回填 + 差异热力图 | **自研** | `src/wt_live2d/postprocess/pixel_restorer.py` | 自有代码（**绝不复制无许可证仓库 `Live2D-AutoRig` 源码**） | `Live2D-Parts-Splitter` 缺少原色回填；必须独立实现前景优先 2–8px 纠偏 + 顶层遮挡掩码保护 + 非替换表情层原色回填，守住原画笔触 |
| 8. 3×3 九向参考图生成 + PSD2Live MCP 自动化驱动桥 | **自研** | `src/wt_live2d/rigging/` | 自有代码 | 把九向转头参考图、4K 精修 PSD、PSD2Live MCP 试跑/提交/回退、多姿态渲染和 `.report.json` 导出检查串成确定性流程 |
| 9. 多姿态视觉与几何自动质检闭环 | **自研** | `src/wt_live2d/qa/` | 自有代码 | 针对渲染出的眨眼/口型/转头/甩发帧做 Alpha 裂口与穿帮硬指标检测 + 多模态 LLM 对照原画与九向图核验，超标自动回滚微调（上限 2 轮防烧额度） |

---

## 2. 端到端数据流与模块边界（Mermaid）

```mermaid
flowchart LR
    IN["inputs/character.png\n+ intent 动作意图"] --> ORCH["[自研] Orchestrator\n项目状态机 / 断点续跑"]

    ORCH --> PLAN["[借用MIT] 规划器\n59层基线 + 角色动态增删\n-> plan.json"]
    PLAN --> SPLIT{"[借用+适配] 拆件后端"}
    SPLIT -->|"主力最高画质"| NB3["Gemini Nano Banana 3\nA-Pose / 4区域1:1裁切\n先扣前发补后发 / 3x3九向图"]
    SPLIT -->|"可选本地混跑"| ST["See-through 外部调用\n23层离线大件初拆"]

    NB3 --> RAW["work/raw_layers/*.png\n+ work/nine_view/*.png"]
    ST --> RAW

    RAW --> RESTORE["[自研] pixel_restorer\n前景优先2-8px对齐\n可见区原色回填(保遮挡补画)\n输出 MAE 与 5x 差异热力图"]
    RESTORE --> EDGE["[借用MIT] 边缘精修与打包\n软遮罩去白边 / 闭眼脸清理\nag-psd 写出带混合模式 4K PSD"]

    EDGE --> PSD["outputs/model_4k.psd"]
    PSD --> MCP["[自研] PSD2Live MCP 驱动桥\nStreamable HTTP :23871/mcp\n试跑 preview -> 提交 apply"]
    MCP <--> P2L["[外部工具 GPL] PSD2Live v3.13.2\n自适应网格 / 九点转头 / 物理\n多姿态渲染 / 导出 .cmo3 + .moc3"]

    P2L --> QA["[自研] QA 质检闭环\n裂口与穿帮检测 + 损失报告\n多模态视觉对照原画与九向图"]
    QA -->|"不达标(<=2轮) -> 分支回滚修复"| MCP
    QA -->|"验收通过"| DONE["outputs/\nmodel_4k.psd\nmodel.cmo3\nruntime/.moc3\nqa_report.json"]
```

---

## 3. 目标仓库目录设计（`D:\WHATS THIS`）

严格遵循 `AGENTS.md`（UTF-8 无 BOM、LF 换行、不在仓内遗留临时文件与硬编码密钥）：

```text
D:\WHATS THIS\
├── docs\
│   ├── STATUS.md                       # 哈基米维护的项目账本与决策记录
│   ├── live2d-ai-ecosystem-survey.md   # 同类项目实测调研
│   ├── architecture-best-quality.md    # 六段画质架构总纲
│   └── implementation-plan.md          # 本文：借用与自研实施方案
├── third_party_licenses\               # 借用 MIT 代码时存放原作者完整 LICENSE
├── src\wt_live2d\
│   ├── cli.py                          # 统一入口：plan / split / refine / rig / qa / run
│   ├── schema\
│   │   └── project.py                  # project.json、layer_manifest.json、qa_report.json 数据契约
│   ├── orchestrator\
│   │   └── pipeline.py                 # 步骤调度、断点续跑、文件哈希缓存、单层重跑
│   ├── splitters\
│   │   ├── base.py                     # 统一拆件后端接口（输入立绘+计划 -> raw_layers）
│   │   ├── nb3_splitter.py             # [借用改造 MIT] Gemini 4 Neon 规划 + NB3 4区域裁切 + 九向图
│   │   ├── prompts\                    # [借用改造 MIT] 59 层高可动模板与先扣前发提示词
│   │   └── seethrough_adapter.py       # [预留外部适配器] 对接本地 See-through 独立进程
│   ├── postprocess\
│   │   ├── pixel_restorer.py           # [自研] 前景优先对齐 + 原色回填 + 5x 差异热力图 + MAE
│   │   ├── edge_cleaner.py             # [借用改造 MIT] 原图软遮罩去白边 + 闭眼脸残影清理
│   │   └── psd_builder.py              # 封装 Node ag-psd / Python 回退导出 4K 混合模式 PSD
│   ├── rigging\
│   │   ├── psd2live_mcp.py             # [自研] Streamable HTTP /mcp 客户端（CAS state、试跑/提交/回滚）
│   │   └── auto_rigger.py              # [自研] 导入 PSD -> 绑骨/九点转头/物理 -> 导 .cmo3/.moc3 + 解析损失报告
│   └── qa\
│       ├── metrics.py                  # [自研] 渲染帧 Alpha 裂口、穿帮、静止合成 MAE 检查
│       └── visual_reviewer.py          # [自研] 多模态 LLM 对照原画与九向图审片并生成修复指令
├── tools\psd_writer\
│   ├── package.json                    # 仅依赖 ag-psd + canvas/sharp（用于高兼容 PSD 写出）
│   └── build_psd.mjs                   # [借用改造 MIT] 读取 manifest JSON 写 4K 分层混合模式 PSD
├── tests\
│   ├── fixtures\                       # 纯代码生成的合成角色夹具（不依赖外网和版权立绘）
│   ├── test_pixel_restorer.py          # 验证纠偏、原色回填 MAE 下降、遮挡区保留、替换表情层豁免
│   ├── test_psd_roundtrip.py           # 验证混合模式/分组 PSD 导出与回读完整性
│   ├── test_mcp_client.py              # 用本地 Mock HTTP MCP 服务测试试跑/提交/回滚/错误恢复
│   └── test_pipeline_e2e_offline.py    # 全链路离线冒烟测试（Mock NB3 + Mock MCP）
├── .env.example                        # GEMINI_API_KEY、PSD2LIVE_MCP_ENDPOINT、PSD2LIVE_MCP_TOKEN 等占位符
├── pyproject.toml                      # Python 3.12 项目配置（google-genai, pillow, numpy, opencv-python, scipy, psd-tools, httpx, pytest）
└── README.md
```

---

## 4. 外部工具与依赖清点（提前报备，确认后再装）

按红线要求，以下外部工具与依赖仅在主人确认对应阶段时再下载/安装：

1. **Python 依赖（Phase 1 起）**：`pillow`、`numpy`、`opencv-python`、`scipy`、`psd-tools`、`httpx`、`pydantic`、`pytest`；Phase 2 追加官方 `google-genai`。来源 PyPI。
2. **Node 依赖（Phase 1 起）**：`ag-psd`（仅装在 `tools/psd_writer/` 下，来源 npm，几 MB），用于确保导出的 4K 分层混合模式 PSD 被 Cubism 与 PSD2Live 稳定读取。
3. **PSD2Live 外部程序（Phase 3 实机联调时安装）**：
   - 文件：`PSD2Live-3.13.2-windows-x64-portable-ffmpeg.zip`（约 **152 MB**，便携解压版，不改系统服务/注册表）
   - 来源：GitHub `https://github.com/tsunehimatoi/psd2live/releases/tag/v3.13.2`
   - 放至仓外目录（如 `C:\Tools\PSD2Live`），通过 `.env` 里的 `PSD2LIVE_MCP_ENDPOINT` / `PSD2LIVE_MCP_TOKEN` 连接。
4. **本地 See-through（可选，暂不强制安装）**：需要独立 Python 环境 + PyTorch cu128+（适配本机 RTX 5070 Blackwell `sm_120`）+ HuggingFace SDXL/SAM/Marigold 权重（十余 GB）。Phase 2 先做好外部适配器契约，主人需要离线混跑时再单独装。

---

## 5. 四期双 Agent 推进计划（哈基米派单 + Codex 实现 + 独立复测）

每期控制在清晰边界内，**全部配齐离线可复现自动化测试**，验收通过后再由哈基米更新 `docs/STATUS.md` 并按 Conventional Commits 提交：

| 期数 | 本期产出 | 借用 / 自研配比 | 验收硬指标（哈基米独立复测） |
| --- | --- | --- | --- |
| **Phase 1：骨架 + 画质精修引擎 + PSD 写出** | `pyproject.toml`、项目 Schema、自研 `pixel_restorer`（对齐 + 原色回填 + 热力图）、借用改造 MIT 去白边与 `ag-psd` 导出器、离线合成夹具单测 | 自研 70% / 借用 MIT 30% | `pytest` 全绿；合成夹具经回填后可见区 RGB MAE 严格下降、遮挡补画区像素 0 破坏、标记为替换表情的图层不被误回填；导出的 PSD 被 `psd-tools` 完整读回且混合模式与层组无损 |
| **Phase 2：拆件双后端 + 九向参考图** | 借用改造 `Live2D-Parts-Splitter`（59 层提示词、A-Pose、4 区域 1:1 裁切、先扣前发补后发、断点续跑）+ 新增 3×3 九向头部参考图生成 + `see-through` 外部适配器 + 串联 Phase 1 | 借用 MIT 70% / 自研 30% | 离线 Mock 测试全绿；用户填入 `GEMINI_API_KEY` 后，1 张测试立绘可端到端产出 4K 精修 `.psd`、3×3 九向参考图与 5 倍差异热力图，支持单层失败局部重跑 |
| **Phase 3：PSD2Live MCP 建模桥** | 自研 Streamable HTTP `/mcp` 客户端（CAS `state`、预览试跑、原子提交、分支回滚、多姿态 PNG 渲染）+ `auto_rigger`（导入 PSD、九点转头与物理设置、导出 `.cmo3`/`.moc3` 并解析 `.report.json`） | 外部工具 80% / 自研胶水 20% | 离线 Mock MCP 回归测试全绿（含失败自动回滚）；实机连 `PSD2Live` v3.13.2 后成功跑通 1 份 PSD 到 `.cmo3` + VTube Studio 运行包完整导出 |
| **Phase 4：自动质检闭环 + 轻量审图入口** | 自研渲染帧裂口/穿帮检查 + 多模态视觉对照原画与九向图评分 + 最多 2 轮自动回滚微调；可选集成 `Live2D-Parts-Splitter` 的本地 Web 审图层页面 | 自研 75% / 借用 MIT 25% | 离线全链路 E2E 测试全绿；输出结构化 `qa_report.json` 与可视化拼图报告；触发故障注入时自动执行分支回滚且不陷入死循环 |
