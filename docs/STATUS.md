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
| Phase 3：PSD2Live Streamable HTTP MCP 建模桥 + 导出与损失报告 + 本地 HTTP Mock 回归 | 已验收 | 已提交 `2396277` |
| Phase 4：多姿态自动视觉质检闭环 + Windows 临时目录锁重试加固 | 已验收 | 已提交 `bbd9318` 并同步 `origin/main` |
| 本地 Web 控制面板（`wt-live2d panel` + 无窗口启动器与桌面快捷方式） | 已验收 | 已提交 `acb405c`、`6325bee`；待确认后推送远端 |
| 规划/审图兼容网关（Magpie）、Vertex AI Express 开关与 Flow 提示词包半自动工作流 | 已验收 | 核心与 CLI（`ba11a07`）、面板集成（`cd7e1b6`）、偏好持久化与九向导入（`56bd01f`）及 PSD2Live MCP 自动发现（`f2185d9`）均已验收 |
| 拼盘网格拆件（67 次压成 3–6 次）、See-through 底稿 PSD 解包混拼与本机 RTX 5070 环境 | 已验收 | 核心（`38cecdb`）、面板集成（`2d8054b`）及本机 RTX 5070 真机上游兼容修复（`8725705`）均已验收，本地 `C:\Tools\see-through`（`torch 2.8.0+cu128` + 3 组 HF 权重）实跑产出 23 层 `model.psd` 通过；待确认后推送远端 |
| Flow / 兼容生图网关后端（`gflow serve` OpenAI Images & `flow2api` Gemini REST + 冷却/熔断） | 已验收 | 核心与 CLI（`531d211`）及 Studio 面板集成均已验收（306/306 pytest、真机浏览器浅/深色与移动端 0 报错）；待用户确认安装本机桥接工具、重启 8780 面板及推送远端 |

## 决策记录

| 编号 | 日期（UTC+8） | 决策 |
| --- | --- | --- |
| D-001 | 2026-12-13 | 初始化本地 Git 仓库（`main`），关联私有 GitHub 远端 `tangsong233/whats-this`，基线提交为 `5ea8637`。 |
| D-002 | 2026-12-13 | 建立工作区独立双 Agent 规则。`AGENTS.md` 为共享宪章，`GEMINI.md` 为哈基米指挥手册。`.gitattributes` 统一文本 LF，批处理文件检出为 CRLF，二进制文件不转换换行。项目账本统一使用 `docs/STATUS.md`。 |
| D-003 | 2026-12-14 | 确立最高画质六段整合方案：云端 Gemini Nano Banana 3 主力 59 层高可动拆件 + 预留本地 See-through 混合接口；借用 MIT 项目 `Live2D-Parts-Splitter` 与 `seethrough-live2d-pipeline` 成熟模块，外部 HTTP MCP 调用 `PSD2Live`（隔离 GPL-3.0），自研统一编排、前景优先原色回填、MCP 驱动桥与自动质检闭环；绝不复制无许可证仓库源码。 |
| D-004 | 2026-12-14 | Phase 1 经 1 轮返工后独立验收通过（36/36 pytest 通过，UTF-8 无 BOM / LF 全检通过）。返工修复两项关键画质缺陷：(1) 可见非替代表情的 `keep` 与 `multiply`/`screen`/`linear_dodge`/`overlay` 层计入遮挡保护掩码，消除阴影双倍叠加并保护底层补画（测试场景 MAE 进一步从 0.7624 降至 0.3065）；(2) 白底参考图核心区改用 `distance > 10`（对齐 MIT 上游），避免浅肤色与白衣被误裁半透明；同时 PSD 图层组默认设置 `opened: true`。 |
| D-005 | 2026-12-14 | Phase 2 经 1 轮返工后独立验收通过（73/73 pytest 通过，含 Phase 1 全部 36 项 + Phase 2 37 项，UTF-8 无 BOM / LF 全检通过）。原样保留 `sayaka-aiart/Live2D-Parts-Splitter` MIT 许可及 59 层/8 模板资产，全面升级至官方 `google-genai 3.9.0` `v1beta` `Interactions API`，完成 4 区域 1:1 裁切互逆回贴、SHA-256 断点续跑缓存、先扣前发补后发、3×3 九向头部参考、See-through 外部适配器与混跑合并以及 `plan`/`split`/`run` CLI。返工修复 4 项生产隐患：非透明模式透明立绘预合成纯色背景、黑白底噪点死区、`--layers` 局部重绘保留磁盘已有层不丢单、以及中日文头发角色匹配补全。 |
| D-006 | 2026-12-14 | Phase 3 经 1 轮协议对齐返工后独立验收通过（97/97 pytest 通过，新增 24 项基于真实本机 TCP ThreadingHTTPServer 的 MCP/编排回归测试，UTF-8 无 BOM / LF 全检通过）。净室自研 PSD2Live v3.13.2 Streamable HTTP `/mcp` 客户端（core/full 双路由、JSON/SSE 解码、Bearer/Mcp-Session-Id、后台 `job_wait` 终态校验、CAS `state`、预览试跑/原子提交/检查点回滚）及 `auto_rigger`、`rig` / `run --rig` CLI。返工对齐了 4 处官方文档线协议差异：`view_render_poses` 的 `viewport` + 扁平 `poses`、`workspace_preview_edits` 顶层与嵌套 `diagnostics` 合并、`workspace_inspect` 优先采集 `quality`、以及 core 模式直发 `wait_ms` 与 `workspace_get_operation` 的 `id` 字段。另记录复测中观察到的 Windows `staging_directory` 偶发 `WinError 32` 文件锁瞬态冲突，列入 Phase 4 顺手加固。 |
| D-007 | 2026-12-14 | Phase 4 经 1 轮定向返工后独立验收通过（136/136 pytest 通过，含既有 97 项 + 新增 39 项，UTF-8 无 BOM / LF 全检通过，零新增依赖）。完成 Windows `staging_directory` 瞬态 `PermissionError` 指数退避重试加固、`GeminiClientProtocol.plan_json` 向后兼容多图输入、渲染帧硬指标检测（独立 PNG 与单张 3×3 拼图切片、前景占比、内部 Alpha 裂口空洞、排除底边的上左右裁切、纯不透明空白帧、白底中性姿态 RGB MAE、损坏 PNG 及导出错误/警告聚合）、多模态 Gemini 视觉审片、有界 2 轮检查点修复/退化自动回滚/接受后重存重导闭环、自包含 HTML 与带标签拼图质检报告，以及 `qa` / `rig --qa` / `run --rig --qa` 四阶段 CLI 串联。返工修复 4 项审计与边界缺陷：(1) 修复失败记录独立落账不覆写上一轮已接受记录，且异常清理回滚不遮蔽原错；(2) 修复后候选轮不沿用过期 Round 1 导出错误，改由最终重导实测判定；(3) 保留未命名首帧原文件名并安全跳过缺失的可选热力图；(4) CLI 三个入口统一透传 `GEMINI_PLANNER_MODEL` 至审片模型。 |
| D-008 | 2026-12-14 | 本地 Web 控制面板（`wt-live2d panel`）经 1 轮浏览器实看截图与代码审查返工后独立验收通过（145/145 pytest 通过，新增 9 项本机 HTTP/SSE/全链路面板回归测试，`node --check` 与 10 文件 UTF-8 无 BOM / LF 全检通过，零新增依赖）。后端基于标准库 `ThreadingHTTPServer` 实现项目隔离、路径穿越与符号链接防护、CSRF 同源及自定义头拦截、纯内存脱敏凭据管理、全局串行任务互斥（409）、SSE 实时日志推送与 PSD2Live 连通探测；前端零 CDN/零内联 JS/零 `innerHTML`，支持浅/深色双主题、四区域 SVG 可拖动缩放裁切框、59 层勾选重绘、高清棋盘格灯箱、精修 5× 差异热力图、建模导出下载与质检回滚时间线。返工一并修复了 390×844 移动端顶栏折行、标签防压缩、侧栏去嵌套滚动裁切、灯箱右对齐、裁切值四位小数、高对比度标签下划线、SSE 日志数组保底与 Windows 空 MIME 拖拽上传，并在真实浏览器（1440×900 浅/深色与 390×844 移动端，0 控制台错误 / 0 失败请求）复拍验收通过。另记录外部便携版 `PSD2Live` v3.13.2 已校验 SHA-256 并解压至仓外 `C:\Tools\PSD2Live`。 |
| D-009 | 2026-12-14 | 补齐 Windows 无黑框幂等启动器（`src/wt_live2d/panel/launcher.py` + `tools/launch_panel.pyw`）、六档多分辨率品牌图标（`tools/wt_live2d_studio.ico`）与设置页安全停服接口（`POST /api/shutdown`，任务运行中 409、空闲优雅关闭 SSE 与服务），并在 Windows 侧禁用 `allow_reuse_address` 防重复绑定。全量回归 150/150 pytest 通过，独立验证 `pythonw.exe` 无窗口启动/健康复用/停服，并在桌面创建 `wt-live2d Studio.lnk` 快捷方式。 |
| D-010 | 2026-12-14 | 核验并补齐多后端规划/审图与 Flow 网页端半自动拆件闭环（零新增依赖，全量回归 191/191 pytest 通过，`node --check` 与 UTF-8 无 BOM / LF 全检通过）：(1) 实测现有 `AQ.A...` 密钥在 AI Studio 返回 70 个模型（含 `gemini-nano-banana-3`/`gemini-4-neon`），在 Vertex AI Express 侧已通过项目 `191876159642` 鉴权，仅待控制台启用 `aiplatform.googleapis.com`；同步为 `GoogleGenAIAdapter` 与面板设置增加 `vertexai`（`v1beta1`）开关；(2) 新增 `OpenAICompatPlannerAdapter` 与 `CompositeGeminiClient`，接入规划/视觉审图分流（实测直连本机 Magpie `127.0.0.1:3425/v1` 成功拉取 144 个模型并完成多模态 JSON 校验），兼容网关模式下无 Gemini Key 即可独立规划与审片，面板设置支持保存前临时探测模型并填充 `<datalist>`；(3) 新增 `splitters/prompt_pack.py`、`export-prompt-pack` / `import-layer` CLI 与面板「分层与重绘」Flow 工具栏（导出含裁切参考图与前发遮除参考图的 `.zip`、单卡复制词/参考图/直接拖入与批量按文件名匹配拖入、自动识别透明或绿幕/白底阴影/黑底高光并按裁切框还原整图坐标、自动重建 `manifest.json` 直通 Phase 1 精修出 PSD）。真机浏览器复测 1440×900 浅/深色与 390×844 移动端均 0 控制台错误 / 0 失败请求 / 无横向溢出，并经 1 轮返工修齐工具栏链接与卡片底部按钮基线对齐。 |
| D-011 | 2026-12-15 | 补齐 Studio 非密钥偏好本机持久化与 Flow 3×3 九向头部参考（Nine-View）提示词包导出及拖回导入闭环（零新增依赖，全量回归 200/200 pytest 通过，`node --check` 与 UTF-8 无 BOM / LF 全检通过）：(1) `PanelState` 支持启动时从环境变量加载初始配置并从 `{projects_root}/.studio_settings.json` 恢复公开非密钥偏好，`configure()` 原子落盘仅写公开字段（严格排除且防护三个密钥及前缀不落盘、防符号链接/损坏 JSON 回退）；(2) `splitters/prompt_pack.py` 新增 `build_nine_view_entries`、`match_nine_view_key` 与 `import_nine_view_image`（8 方向提示词与 `generate_nine_view_sheet` 逐字一致，支持单向渐进导入自动拼接 `nine_view/nine_view_sheet.png` 及整张 3×3 拼图导入，同步更新 `split_report.json`），配套 `import-nine-view` CLI、`POST /api/projects/<id>/nine-view/import` 路由与面板 `#nineFlow` / `#nineSlots` 方向卡拖放 UI。真机浏览器复测 1440×900 与 390×844 均 0 控制台错误 / 0 失败请求 / 无横向溢出。 |
| D-012 | 2026-12-15 | 实现 Windows 本机 `PSD2Live` MCP 端口与访问令牌自动发现及一键重读（零新增依赖，全量回归 220/220 pytest 通过，`node --check` 与 UTF-8 无 BOM / LF 全检通过，且已联调真实 `C:\Tools\PSD2Live\PSD2Live.exe` v3.13.2 实测零配置启动握手 `mode: core` 通过）：(1) `rigging/psd2live_mcp.py` 新增 `decode_java_prefs`、`is_local_mcp_endpoint` 与 `discover_local_psd2live_mcp`（读取 `~/.psd2live/mcp-runtime.json` 与 `HKCU\Software\JavaSoft\Prefs\io\github\psd2live\agent`，严格限定仅回环 HTTP 端点可自动注入令牌，拒绝符号链接/联接与显式空串回退）；(2) `cli.py` 与 `PanelState` 接入启动自动发现（令牌仅存内存不落盘），新增 `POST /api/discover/psd2live` 与设置页「自动读取本机令牌」按钮；(3) `tests/conftest.py` 新增全局 `autouse` 隔离 fixture，确保单测不受宿主机真实注册表干扰。 |
| D-013 | 2026-12-15 | 落地拼盘网格拆件（Grid Sprite-Sheet）、外部 See-through 底稿 PSD 解包混拼与本机 RTX 5070 See-through 环境（零新增仓内依赖，全量回归 237/237 pytest 通过，`node --check` 与 UTF-8 无 BOM / LF 全检通过，真机浏览器 1440×900 浅/深色与 390×844 移动端均 0 控制台错误 / 0 失败请求 / 无横向溢出）：(1) 新增 `splitters/grid_pack.py` 与 `export-grid-pack` / `import-grid` / `split --backend nb3-grid` CLI，按 `(crop_source, blend_mode)` 分桶将 59 层压缩为 `core_face`（5 张）/ `essential`（6 张）/ `full`（14 张）拼盘及单次 3×3 九向头转拼盘，支持 Flow 拖回自动去边切片、抠图、裁切框坐标还原与 NB3 API SHA-256 缓存直跑；(2) `seethrough_adapter.py` 新增 `unpack_seethrough_psd`（支持 5% 宽高比误差内等比缩放解包至 `seethrough_layers/` + `seethrough_manifest.json`）并智能识别上游 `inference_psd.py` 的 `--srcp/--save_dir/--save_to_psd/--tblr_split/--group_offload` 与 `.hf_cache`，单层/拼盘/局部重绘均自动与 See-through 底稿双向混拼产出 `manifest.json` 直通 Phase 1 `model.psd`；(3) 面板新增 `#gridBar` / `#gridSheets` 卡片拖放区、`POST /api/projects/<id>/{grid-pack,grid/import,seethrough/unpack}` 路由及 `seethrough_python`/`seethrough_repo` 非密钥持久化配置；(4) 经用户明确批准在仓外独立目录 `C:\Tools\see-through` 完成 `shitagaki-lab/see-through` + `torch 2.8.0+cu128`（RTX 5070 CUDA 验证通过）+ 3 组 HuggingFace 权重（14.73 GB，存于 `C:\Tools\see-through\.hf_cache`）安装。 |
| D-014 | 2026-12-15 | 通过 RTX 5070 12GB 真机端到端实跑发现并修复 `seethrough_adapter.py` 与真实上游 `shitagaki-lab/see-through` 的 4 项兼容缺陷（全量回归 254/254 pytest 通过，UTF-8 无 BOM / LF 全检通过）：(1) 上游 `dump_parts_psd` 同时输出彩图与 `*_depth.psd`，新增 `_depth` 过滤并原子保留 `seethrough_raw.psd`；(2) 上游 `center_square_pad_resize` 将非方形原图居中零填充至正方形画布，`_unpack` 新增方形补边精确逆变换并跳过空占位像素层；(3) `_role` 补全上游 v3/v2 真实标签映射（`eyewear`/`headwear`/`earwear`/`neckwear`/`objects` 优先归 `accessory` 防混拼换眼误删眼镜，`irides-*` 归 `eye`，`hairf`/`hairb` 归前后发，`topwear`/`bottomwear`/`legwear`/`footwear`/`handwear`/`neck` 归 `body`）；(4) 自动探测上游参数默认加入 `--resolution 1024`，避开 12GB 显存跑 1280px 溢入共享内存。真机默认参数复跑 `test_image.png`（`928×1232`）实测：See-through 耗时 `418.9s` 产出 23 层 `1024×1024` 原始 PSD，逆变换还原回 `928×1232` 后绝大部分图层偏移 0–1px，Phase 1 精修耗时 `3.1s` 回填 `158,968` 原图有效像素（人物前景 MAE `12.5488 -> 7.4342`），顺利产出 23 层 Cubism 兼容 `model.psd`。 |
| D-015 | 2026-12-15 | 完成 Flow / 兼容生图网关双协议接入与防风控熔断保护（零新增依赖，全量回归 306/306 pytest 通过，`node --check` 与 UTF-8 无 BOM / LF 全检通过，真机浏览器 1440×900 浅/深色与 390×844 移动端均 0 控制台错误 / 无横向溢出）：(1) 核心与 CLI（`531d211`）新增 `OpenAICompatImageAdapter`（原生对齐 `gflow serve` 的 `GET /v1/models`、`POST /v1/images/edits` 单/多参考图与 `b64_json` 及安全 32 MiB 限流 URL 下载）、`GeminiRestImageAdapter`（原生对齐 `flow2api` 的 `POST /v1beta/models/{model}:generateContent` 与双格式模型列表）、可配置单调时钟冷却节奏器（默认 15s）、0 自动重试防重复扣费、遇 401/403/429/5xx 立即抛 `FatalGenerationError` 锁存熔断并保留已缓存拼盘/图层，以及非原生透明后端自动降级绿幕抠图；(2) Studio 面板新增 `image_backend`/`image_base_url`/`image_api_key`（纯内存脱敏不落盘）/`image_model`/`image_cooldown_seconds` 配置持久化、`POST /api/probe/image` 探测路由、设置页「生图与 Flow 网关后端」控件及顶栏状态灯，支持免 Gemini 密钥通过兼容生图网关执行 `nb3-grid` 拼盘拆件与预设全流程，并同步更新 `.env.example` 与 `README.md`。 |
