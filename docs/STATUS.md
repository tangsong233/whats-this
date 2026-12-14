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
  - Python 3.12（`.venv`）：`pillow`、`numpy`、`opencv-python`、`pydantic>=2,<3`，测试依赖 `pytest`、`psd-tools`；Phase 2 起接入官方 `google-genai`。
  - Node.js 24（`tools/psd_writer/`）：`ag-psd` + `pngjs` 输出 Cubism 兼容分层混合模式 PSD。
  - 外部独立工具（Phase 3，协议隔离）：`PSD2Live` v3.13.2（GPL-3.0，Streamable HTTP `/mcp` 默认端口 `23871`）；可选本地离线后端 `see-through`（Apache-2.0，RTX 5070 需 PyTorch cu128+）。

## 当前阶段与任务看板

| 任务 | 状态 | 下一步 |
| --- | --- | --- |
| 基础设施与独立规则 | 完成 | 持续按双 Agent 规则派单与验收 |
| 同类项目调研与融合方案定稿 | 完成 | 已落盘 `docs/live2d-ai-ecosystem-survey.md`、`docs/architecture-best-quality.md`、`docs/implementation-plan.md` |
| Phase 1：骨架 + 像素对齐回填引擎 + 去白边/脸部清理 + 分层 PSD 导出 + 离线单测 | 已验收 | 进入 Phase 2：借用改造 Nano Banana 3 拆件 + 3×3 九向参考图 + See-through 适配器 |
| Phase 2：双拆件后端与九向参考图 | 待启动 | 经用户确认后安装 `google-genai` 并派单给 Codex |
| Phase 3：PSD2Live MCP 建模桥 | 待启动 | 离线 Mock 验完后按需部署外部便携版 PSD2Live 实机联调 |
| Phase 4：多姿态自动视觉质检闭环 | 待启动 | 完成渲染帧硬指标检查与有限轮分支回滚修复 |

## 决策记录

| 编号 | 日期（UTC+8） | 决策 |
| --- | --- | --- |
| D-001 | 2026-12-13 | 初始化本地 Git 仓库（`main`），关联私有 GitHub 远端 `tangsong233/whats-this`，基线提交为 `5ea8637`。 |
| D-002 | 2026-12-13 | 建立工作区独立双 Agent 规则。`AGENTS.md` 为共享宪章，`GEMINI.md` 为哈基米指挥手册。`.gitattributes` 统一文本 LF，批处理文件检出为 CRLF，二进制文件不转换换行。项目账本统一使用 `docs/STATUS.md`。 |
| D-003 | 2026-12-14 | 确立最高画质六段整合方案：云端 Gemini Nano Banana 3 主力 59 层高可动拆件 + 预留本地 See-through 混合接口；借用 MIT 项目 `Live2D-Parts-Splitter` 与 `seethrough-live2d-pipeline` 成熟模块，外部 HTTP MCP 调用 `PSD2Live`（隔离 GPL-3.0），自研统一编排、前景优先原色回填、MCP 驱动桥与自动质检闭环；绝不复制无许可证仓库源码。 |
| D-004 | 2026-12-14 | Phase 1 经 1 轮返工后独立验收通过（36/36 pytest 通过，UTF-8 无 BOM / LF 全检通过）。返工修复两项关键画质缺陷：(1) 可见非替代表情的 `keep` 与 `multiply`/`screen`/`linear_dodge`/`overlay` 层计入遮挡保护掩码，消除阴影双倍叠加并保护底层补画（测试场景 MAE 进一步从 0.7624 降至 0.3065）；(2) 白底参考图核心区改用 `distance > 10`（对齐 MIT 上游），避免浅肤色与白衣被误裁半透明；同时 PSD 图层组默认设置 `opened: true`。 |
