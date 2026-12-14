# 项目账本

## 项目元数据

| 项目 | 信息 |
| --- | --- |
| 工作区 | `D:\WHATS THIS` |
| 远端 | https://github.com/tangsong233/whats-this （Private） |
| 默认分支 | `main` |
| 协作模式 | 哈基米负责指挥、架构决策与独立验收，Codex 负责开发与测试 |

## 技术栈与架构

- **产品定位**：单张二次元立绘 → 高可动分层 4K PSD → AI 自动绑定导出 `.cmo3` / `.moc3`（VTube Studio / Cubism 兼容）与自动视觉质检闭环。
- **核心架构**：六段融合流水线（详见 `docs/architecture-best-quality.md` 与 `docs/implementation-plan.md`），遵循「借用 MIT/外部成熟轮子 + 精准自研画质与胶水」原则。
- **技术栈**：
  - Python 3.12（`.venv`）：`pillow`、`numpy`、`opencv-python`、`pydantic>=2,<3`、`google-genai>=3.8.0`（已装 `3.9.0`，使用 `v1beta` `Interactions API`）、`httpx>=0.27`，测试依赖 `pytest`、`psd-tools`。
  - Node.js 24（`tools/psd_writer/`）：`ag-psd` + `pngjs` 输出 Cubism 兼容分层混合模式 PSD。
  - 外部独立工具（协议隔离）：`PSD2Live` v3.13.2（GPL-3.0，Streamable HTTP `/mcp` 默认端口 `23871`）；可选本地离线后端 `see-through`（Apache-2.0，RTX 5070 需 PyTorch cu128+）。

## 当前阶段与任务看板

| 任务 | 状态 | 下一步 |
| --- | --- | --- |
| 基础设施与独立规则 | 完成 | 持续按双 Agent 规则派单与验收 |
| 同类项目调研与融合方案定稿 | 完成 | 已落盘 `docs/live2d-ai-ecosystem-survey.md`、`docs/architecture-best-quality.md`、`docs/implementation-plan.md` |
| Phase 1：骨架 + 像素对齐回填引擎 + 去白边/脸部清理 + 分层 PSD 导出 + 离线单测 | 已验收 | 已提交 `03bb7c9` |
| Phase 2：双拆件后端（NB3 59 层 + 九向参考 + See-through 适配器）+ 端到端串联 | 已验收 | 已提交 `429043c` |
| Phase 3：PSD2Live Streamable HTTP MCP 建模桥 + 导出与损失报告 + 本地 HTTP Mock 回归 | 已验收 | 进入 Phase 4：多姿态自动视觉质检闭环 + Windows 临时目录锁重试加固 |
| Phase 4：多姿态自动视觉质检闭环 | 待启动 | 完成渲染帧硬指标检查、多模态审片与有限轮分支回滚微调 |

## 决策记录

| 编号 | 日期（UTC+8） | 决策 |
| --- | --- | --- |
| D-001 | 2026-12-13 | 初始化本地 Git 仓库（`main`），关联私有 GitHub 远端 `tangsong233/whats-this`，基线提交为 `5ea8637`。 |
| D-002 | 2026-12-13 | 建立工作区独立双 Agent 规则。`AGENTS.md` 为共享宪章，`GEMINI.md` 为哈基米指挥手册。`.gitattributes` 统一文本 LF，批处理文件检出为 CRLF，二进制文件不转换换行。项目账本统一使用 `docs/STATUS.md`。 |
| D-003 | 2026-12-14 | 确立最高画质六段整合方案：云端 Gemini Nano Banana 3 主力 59 层高可动拆件 + 预留本地 See-through 混合接口；借用 MIT 项目 `Live2D-Parts-Splitter` 与 `seethrough-live2d-pipeline` 成熟模块，外部 HTTP MCP 调用 `PSD2Live`（隔离 GPL-3.0），自研统一编排、前景优先原色回填、MCP 驱动桥与自动质检闭环；绝不复制无许可证仓库源码。 |
| D-004 | 2026-12-14 | Phase 1 经 1 轮返工后独立验收通过（36/36 pytest 通过，UTF-8 无 BOM / LF 全检通过）。返工修复两项关键画质缺陷：(1) 可见非替代表情的 `keep` 与 `multiply`/`screen`/`linear_dodge`/`overlay` 层计入遮挡保护掩码，消除阴影双倍叠加并保护底层补画（测试场景 MAE 进一步从 0.7624 降至 0.3065）；(2) 白底参考图核心区改用 `distance > 10`（对齐 MIT 上游），避免浅肤色与白衣被误裁半透明；同时 PSD 图层组默认设置 `opened: true`。 |
| D-005 | 2026-12-14 | Phase 2 经 1 轮返工后独立验收通过（73/73 pytest 通过，含 Phase 1 全部 36 项 + Phase 2 37 项，UTF-8 无 BOM / LF 全检通过）。原样保留 `sayaka-aiart/Live2D-Parts-Splitter` MIT 许可及 59 层/8 模板资产，全面升级至官方 `google-genai 3.9.0` `v1beta` `Interactions API`，完成 4 区域 1:1 裁切互逆回贴、SHA-256 断点续跑缓存、先扣前发补后发、3×3 九向头部参考、See-through 外部适配器与混跑合并以及 `plan`/`split`/`run` CLI。返工修复 4 项生产隐患：非透明模式透明立绘预合成纯色背景、黑白底噪点死区、`--layers` 局部重绘保留磁盘已有层不丢单、以及中日文头发角色匹配补全。 |
| D-006 | 2026-12-14 | Phase 3 经 1 轮协议对齐返工后独立验收通过（97/97 pytest 通过，新增 24 项基于真实本机 TCP ThreadingHTTPServer 的 MCP/编排回归测试，UTF-8 无 BOM / LF 全检通过）。净室自研 PSD2Live v3.13.2 Streamable HTTP `/mcp` 客户端（core/full 双路由、JSON/SSE 解码、Bearer/Mcp-Session-Id、后台 `job_wait` 终态校验、CAS `state`、预览试跑/原子提交/检查点回滚）及 `auto_rigger`、`rig` / `run --rig` CLI。返工对齐了 4 处官方文档线协议差异：`view_render_poses` 的 `viewport` + 扁平 `poses`、`workspace_preview_edits` 顶层与嵌套 `diagnostics` 合并、`workspace_inspect` 优先采集 `quality`、以及 core 模式直发 `wait_ms` 与 `workspace_get_operation` 的 `id` 字段。另记录复测中观察到的 Windows `staging_directory` 偶发 `WinError 32` 文件锁瞬态冲突，列入 Phase 4 顺手加固。 |
