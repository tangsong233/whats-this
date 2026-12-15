# WHATS THIS

## 本地 Web 控制面板

Windows 下可用项目虚拟环境的 `.venv\Scripts\pythonw.exe` 打开 `tools/launch_panel.pyw`。
将两者的完整路径分别作为快捷方式的程序和参数（路径含空格时分别加双引号），双击即可无黑框启动。
重复双击会在浏览器中打开已有面板。项目保存在 `work/panel_projects`，启动失败可查看 `work/panel_launcher.log`。
关闭网页后服务仍在运行。要退出，请在「工作室设置」中点击「停止后台服务」并确认。
若有任务正在运行，请等任务结束后再试。

在已配置项目环境的终端中运行 `wt-live2d panel --open`，或执行
`python -m wt_live2d.cli panel --host 127.0.0.1 --port 8780 --projects-dir work/panel_projects`，
打开 http://127.0.0.1:8780/ 。服务没有登录验证，请保持本机监听。按 Ctrl+C 停止服务。

新建项目后上传立绘，选「规划」生成预设 59 层，调整四个裁切框并保存，再选「拆件」使用已保存计划。
可在分层页勾选重绘、检查透明边缘和九向参考，在精修页对照 5× 热力图并下载 PSD。
完整流程会重新规划。PSD 保留输入画布尺寸，4K 输出请使用 4K 原图。替换素材不会删除旧产物，
不同角色请分项目保存。精修写出需本机 Node 和 tools/psd_writer 的 ag-psd。

也可直接上传 PSD 选择「建模」。先保存 PSD2Live 当前工作，导入会丢弃该会话未保存的编辑。
设置中填写本机 MCP 地址和令牌后测试连接，选择导出目标与质检，查看姿态拼图、损失报告和回滚记录。
独立质检读取已有建模渲染。实时日志通过 SSE 更新，所有项目共用一个执行槽。
密钥和令牌只在本次服务进程中保留，留空沿用，勾选清除后保存可移除。
预设规划可离线运行。动态规划与「AI 视觉审片」会把素材发送给所选规划后端。拆件、九向图和 A-Pose 使用所选生图后端。

在「工作室设置」选择 OpenAI 兼容网关，填写地址和可选密钥，点「探测网关模型」可在保存前查看模型列表。选择支持图像输入和结构化输出的模型后保存。使用网关单独规划或审片无需 Gemini 密钥。使用 Vertex AI Express 时，勾选对应开关并填写该通道的 Gemini 密钥。面板启动时读取非空的 `WT_PLANNER_*`、`WT_IMAGE_*`、`GEMINI_*` 与 `PSD2LIVE_MCP_*` 配置，再用本机保存的偏好覆盖对应默认值。
在「工作室设置 → 生图与 Flow 网关后端」可保留官方 Gemini NB3，或选择以下兼容服务。填入实际地址（仅回环 HTTP 或 HTTPS）和可选的 `WT_IMAGE_API_KEY`，点「探测生图网关」可在保存前查看模型。参考图和提示词会发往所选服务。

| 服务 | `WT_IMAGE_BACKEND` | `WT_IMAGE_BASE_URL` 示例 | `WT_IMAGE_MODEL` 示例 |
| --- | --- | --- | --- |
| `gflow serve` | `openai_images` | `http://127.0.0.1:8000/v1` | `nano3` |
| `flow2api` | `gemini_rest` | `http://127.0.0.1:8000/v1beta` | `gemini-3.1-flash-image` |

使用兼容生图网关时，预设规划且关闭视觉审图即可免 Gemini 密钥运行。动态规划或视觉审图仍需配置规划后端。Flow 建议选「拆件 → NB3 拼盘」合并多层请求，冷却间隔 `WT_IMAGE_COOLDOWN_SECONDS` 建议至少 15 秒（可设 0–300）。遇 HTTP 429/403 会自动熔断，保留已缓存拼盘。确认限流解除或权限恢复后再续跑。

保存设置会把规划与生图后端、冷却间隔、网关地址、模型、Vertex 开关和 MCP 地址等公开字段写入项目根目录的 `.studio_settings.json`（默认在 `work/panel_projects/`）。同一目录下的项目共享这些偏好。API 密钥与令牌不会写入该文件。若环境变量仍有凭据，重启时会重新读取。

Studio 省流混拼流程：上传原画，在「分层与重绘」导入同宽高比的 See-through 底稿 PSD（最多 256 MB，按原画尺寸缩放）。生成规划后选「五官精细」导出拼盘包，用卡片的参考图和提示词生成整张拼盘。将结果拖回对应卡片，或按包内文件名批量导入。切片会自动与底稿混拼，也可按单层精补。九向头转拼图请拖到专用 3×3 卡片。执行「精修」并勾选写出 PSD，得到 `model.psd`。

也可在「图层生成」选「NB3 拼盘」及档位调用所选生图服务，或选 See-through 本地拆件。在「工作室设置」填写可信的 Python 可执行文件路径和仓库目录，保存到 `.studio_settings.json`。启动时先读取 `SEETHROUGH_PYTHON` 和 `SEETHROUGH_REPO`，再加载已保存的偏好。

用 Flow 或其他网页工具拆件时，先保存规划，在「分层与重绘」导出提示词包并下载 ZIP。勾选图层可仅导出所选提示词，未勾选则导出全部。上传卡片对应的参考图，用「复制词」取得提示词。将结果拖到对应卡片可直接指定图层，批量导入则按包内的图层 ID 命名。绿幕裁切图通常用自动识别，必要时选「强制绿幕」和「按裁切框还原」。导入会更新清单，可直接执行「精修」生成 `model.psd`。

Phase 1 在本地对齐分层 PNG、回填可见区域原色、清理边缘和脸部，导出分组 PSD 与质检结果。无需 API 密钥。

## 离线运行

从仓库根目录运行。使用已有 Python 3.12 虚拟环境和 Node 24，PSD 写入器依赖 `tools/psd_writer` 下的 ag-psd 和 pngjs。安装入口名为 `wt-live2d`，源码方式如下。

```powershell
$env:PYTHONPATH = "src"
$env:PYTHONDONTWRITEBYTECODE = "1"
& .\.venv\Scripts\python.exe -m wt_live2d.cli validate-manifest --manifest work/manifest.json
& .\.venv\Scripts\python.exe -m wt_live2d.cli refine --manifest work/manifest.json --out outputs/demo
& .\.venv\Scripts\python.exe -m pytest -v
```

`validate-manifest` 检查结构和 ID，`refine` 再读取图像。图片路径相对清单目录。参考图尺寸必须匹配画布，图层从左上角按整数偏移贴入，超出画布的像素会被裁掉。

```json
{
  "schema_version": "1.0",
  "canvas_width": 1024,
  "canvas_height": 1024,
  "reference_image": "reference.png",
  "layers": [
    {"id":"face","name":"脸","group":"Head","image_path":"face.png","role":"face","z_index":0},
    {"id":"eye_l","name":"左目","group":"Head/Eyes","image_path":"left.png","left":320,"top":400,"role":"eye","z_index":1}
  ]
}
```

- 输出包含 `model.psd`、`postprocess_report.json` 和 `heatmap_before.png`、`heatmap_after.png`。热力图逐通道显示 5 倍绝对差，MAE 统计参考图 Alpha 大于零的区域。
- 可选 `--no-edge-refine`、`--no-face-clean`、`--no-psd` 和 `--max-shift N`。N 为非负整数，0 关闭对齐。报告位移是施加的修正量，向右、向下为正。
- `restore_policy` 支持 `align_restore`（默认）、`align`、`restore`、`keep`。回填要求每个 RGB 通道差值均不超过 45。隐藏层、替代表情、`keep` 层和非 `normal` 混合层均跳过自身对齐与回填。边缘与脸部清理独立控制。
- 只有隐藏层、替代表情和 `opacity == 0` 的图层不累计遮挡。其余图层（含 `keep`、`multiply`、`screen` 等）在像素 Alpha 大于 0 的位置保护下层，防止上层颜色覆盖底色或阴影、高光重复叠加。
- 替代表情从静态预览中排除，PSD 可见性由 `visible` 单独决定。
- z_index 从小到大排列，同值按清单顺序。要保持单一组，请连续排列同组图层。交错时写入器会重开同名组以保留层序。

边缘清理与 Node 写入器按 Kota-Ohno/seethrough-live2d-pipeline 的算法说明改编，见 [MIT 许可](third_party_licenses/seethrough-live2d-pipeline-MIT.txt)。


## Phase 2 拆件与九向头部参考

59 层预设和提示词来自 [sayaka-aiart/Live2D-Parts-Splitter 的 MIT 授权材料](third_party_licenses/Live2D-Parts-Splitter-MIT.txt)。以下命令使用已安装的 `wt-live2d` 入口，也可像上文一样替换为 `& .\.venv\Scripts\python.exe -m wt_live2d.cli`。

### 离线规划

```powershell
wt-live2d plan --image work/character.png --out work/demo --mode preset
```

此命令不需要密钥，生成 `plan.json`，不调用模型。计划按从前到后排列，导出清单按从底到顶编号。裁切框中心 x、y 分别除以画布宽、高，正方形边长除以画布长边。自动框根据透明区域或白底前景估算，半身像和特殊构图建议先检查四个框。

### CLI 规划后端与网页拆件

PowerShell 中使用本机 Magpie 的示例（远程网关须用 HTTPS）。`WT_PLANNER_API_KEY` 仅在网关需要鉴权时设置。切换回 Google 时将 `WT_PLANNER_BACKEND` 设为 `gemini` 并移除 `WT_PLANNER_MODEL` 覆盖。设置 `$env:GEMINI_VERTEXAI="1"` 可为 Google 请求启用 Vertex AI Express，设为 `0` 关闭。

```powershell
$env:WT_PLANNER_BACKEND="openai_compat"
$env:WT_PLANNER_BASE_URL="http://127.0.0.1:3425/v1"
$env:WT_PLANNER_MODEL="auto/gemini-3.5-flash"
wt-live2d plan --image work/character.png --out work/demo --mode dynamic
```

沿用上面的预设或动态规划，解压 `work/demo/prompt_pack/prompt_pack.zip`，按 `prompts.md` 配合参考图生成图片。下面的 `001_hat` 是预设示例，文件名不匹配时可加 `--part-id 图层ID`。

```powershell
wt-live2d export-prompt-pack --image work/character.png --plan work/demo/plan.json --out work/demo
wt-live2d import-layer --image work/character.png --plan work/demo/plan.json --out work/demo --file work/001_hat.png --matte auto --placement auto
wt-live2d refine --manifest work/demo/manifest.json --out work/demo
```

提示词包还包含 8 个头转方向。用 `refs/head_crop.png` 作正面参考，先生成左右、上下，再按提示附上正交参考图生成斜向。在「分层与重绘」把单图拖到方向卡，或按 `nine_l.png`、`nine_ul.png` 等目标文件名批量导入。整张 3×3 图可直接拖到九向预览区。CLI 示例任选一种。

```powershell
wt-live2d import-nine-view --image work/character.png --plan work/demo/plan.json --out work/demo --file work/nine_ul.png
wt-live2d import-nine-view --image work/character.png --plan work/demo/plan.json --out work/demo --file work/grid.png --view sheet
```

每次导入单图都会用已有方向重建 `nine_view/nine_view_sheet.png`，缺图留透明格，正面默认取原画头部裁切。整图导入保留原尺寸，不拆分为方向图。之后再导入单图会覆盖这张拼图。面板建模和 QA 会读取该路径。

### Gemini 生成

在进程环境里设置 `GEMINI_API_KEY`。`.env.example` 仅列出变量，不会自动加载。规划模型 `GEMINI_PLANNER_MODEL` 默认 `gemini-4-neon`，出图模型 `GEMINI_IMAGE_MODEL` 默认 `gemini-nano-banana-3`。使用 google-genai >=3.8.0 的 v1beta Interactions。以下命令会将参考图和提示词发给 Gemini，可能产生费用。完整预设首次拆件请求 59 次出图，九向另需 8 次，失败重试会增加请求次数。

```powershell
wt-live2d split --image work/character.png --plan work/demo/plan.json --out work/demo --nine-view
wt-live2d split --image work/character.png --plan work/demo/plan.json --out work/demo --layers 009_brow_l,010_brow_r
wt-live2d refine --manifest work/demo/manifest.json --out outputs/demo

wt-live2d plan --image work/character.png --out work/custom --mode dynamic --intent "细分眼睑和发丝"
wt-live2d run --image work/character.png --out outputs/full --mode preset --apose --nine-view
```

- `split` 输出 `layers/*.png`、`manifest.json`、`split_report.json` 和 `split_cache.json`。相同目录可续跑。`--layers` 强制重画所列层。计划中未选中的层只要 PNG 仍在磁盘上，清单就会保留，即使缓存已失效。`--force` 在未选层时重画全部。前发变化可能使后发缓存失效，需再执行一次不带选层参数的拆件。单层失败会保留成功层，CLI 返回 1。零成功时以错误和本次报告为准，目录里可能留有上次清单。
- `run` 串联规划、NB3 拆件、可选九向和 Phase 1。任一拆件失败即停止，避免导出不完整 PSD。支持 `--mode dynamic --intent "..."`、`--no-psd`、`--no-edge-refine`、`--no-face-clean` 和 `--max-shift N`。`--apose` 每次先请求一次 A 姿势转换。
- `split`、`run` 默认使用透明背景，可加 `--chroma-fallback` 切换绿幕或品红幕。乘算影和加亮层分别使用白底和黑底。`--nine-view` 从中心头部裁切图生成左右上下，再用中心、水平父图、垂直父图生成斜角，按方向缓存到 `nine_view/`，合成 `nine_view_sheet.png`。

### 本地 See-through 与混合清单

当前环境需有 psd-tools。设置 `SEETHROUGH_PYTHON` 为外部解释器路径，`SEETHROUGH_REPO` 为包含 `inference/scripts/inference_psd.py` 的仓库根目录。脚本工作目录为该仓库，默认参数为 `--input {input} --output {output}`。若外部版本参数不同，设置 `SEETHROUGH_ARGS` 为 JSON 字符串数组，例如 `["--image","{input}","--output_dir","{out_dir}"]`。脚本需在临时输出目录生成一个与原图同尺寸的 PSD。未启用九向时该后端无需 Gemini 密钥。

```powershell
wt-live2d split --backend seethrough --image work/character.png --plan work/demo/plan.json --out work/coarse
```

```python
from wt_live2d.splitters.seethrough_adapter import merge_hybrid_layers
from wt_live2d.orchestrator.pipeline import run_refine_pipeline

merged = merge_hybrid_layers("work/coarse/manifest.json", "work/demo/manifest.json", "work/merged")
run_refine_pipeline(merged, "outputs/merged")
```

混合时建议在独立目录准备只含精拆层的覆盖清单。先匹配相同 ID，再按非 `other` 角色成组替换，未匹配的新层追加到顶部。粗拆角色按图层名推断，请检查命名和层序。混合清单引用原有文件，需保留两个来源目录。外部适配器面向普通像素层，复杂组混合、蒙版和特效不保证还原。

离线回归使用上文的 pytest 命令。测试注入假 Gemini 客户端，用本地替身脚本验证子进程，并用真实 ag-psd 写出 PSD 后通过 psd-tools 回读。

## Phase 3 · PSD2Live 自动建模和导出

单独启动外部便携版 PSD2Live v3.13.2，启用 Streamable HTTP MCP 服务。仓库不包含 PSD2Live，也不会下载或启动它。服务与 CLI 需要能访问相同的绝对路径。**先保存当前工程**，导入会发送 `discard_unsaved=true`，检查点只能恢复导入并生成 Rig 之后的状态。

Windows 上先打开 PSD2Live 并开启 MCP。未设置 `PSD2LIVE_MCP_TOKEN` 时，Studio 启动会自动读取本机令牌，CLI 的 `rig`、`run --rig` 和 `qa` 在线修复也可免手动配置。端口优先从 `~/.psd2live/mcp-runtime.json` 获取，缺失时读取当前用户的 Java 首选项。自动读取的令牌只用于本机回环 HTTP 地址，仅保存在内存中。要刷新令牌，在「工作室设置」点击「自动读取本机令牌」，Studio 会立即测试连接，并保存发现的本机地址。

也可在当前 PowerShell 会话中设置服务提供的 `PSD2LIVE_MCP_TOKEN`。下例隐藏输入，令牌只用于 Bearer 认证。默认端点为 `http://127.0.0.1:23871/mcp`，可用 `PSD2LIVE_MCP_ENDPOINT` 覆盖，单独执行 `rig` 时也可以传 `--endpoint`。仅连接可信服务。

```powershell
$env:PYTHONPATH = "src"
$env:PSD2LIVE_MCP_TOKEN = [System.Net.NetworkCredential]::new("", (Read-Host "MCP token" -AsSecureString)).Password
$env:PSD2LIVE_MCP_ENDPOINT = "http://127.0.0.1:23871/mcp"

# 已有分层 PSD，无需调用 Gemini
.\.venv\Scripts\python.exe -m wt_live2d.cli rig --psd outputs/demo/model.psd --out outputs/rig --modifiers recommended --presets front_hair,back_hair --targets cmo3,moc3 --nine-view-sheet work/demo/nine_view/nine_view_sheet.png

# 从原图开始，沿用 Phase 2 的 Gemini 配置，会调用生成服务
.\.venv\Scripts\python.exe -m wt_live2d.cli run --image portrait.png --out outputs/full --nine-view --rig --rig-targets cmo3,moc3
```

默认不添加物理预设。已有九向图可用 `--nine-view-sheet` 挂载为 3×3 参考网格，没有时省略。单独建模可用 `--no-render` 和 `--no-save-project` 跳过姿态渲染和工程保存。导出目标支持 `cmo3,moc3,p2lrt,psd`。串联时 `--rig` 与 `--no-psd` 互斥，省略 `--rig` 时维持原流程。

输出目录中，`model.psd2live` 是工程，`renders/` 存放九姿态渲染返回的 PNG，`exports/<目标>/` 存放模型和对应的 `*.report.json`。检查 `rig_report.json` 中的质量信息、损失摘要和各目标的警告与错误。挂图、预设或编辑失败时会尝试切回 `pre-auto-rig` 检查点，查看 `rolled_back` 和 `rollback_reason` 确认结果。渲染和导出失败不会撤销已完成的编辑。

离线测试使用本机随机端口上的 HTTP 模拟服务，覆盖 core/full 路由、后台任务和回滚。模拟导出文件只用于验证编排，模型兼容性需用外部 PSD2Live 实机验证。

## Phase 4 多姿态质检

已有渲染时可以完全离线复查。以下命令在仓库根目录执行。报告里的相对输入路径也以当前工作目录为准。

```powershell
$env:PYTHONPATH = "src"
$env:PYTHONDONTWRITEBYTECODE = "1"

# 从建模报告读取九张独立图或一张 3×3 拼图，并检查导出诊断
& .\.venv\Scripts\python.exe -m wt_live2d.cli qa --rig-report outputs/full/rig_report.json --postprocess-report outputs/full/postprocess_report.json --reference portrait.png --out outputs/full

# 独立 PNG 按输入顺序检查，第一张作为中性姿态
& .\.venv\Scripts\python.exe -m wt_live2d.cli qa --renders neutral.png,blink.png --reference portrait.png --out outputs/check --max-hole-ratio 0.005 --max-border-clip 0.15 --max-neutral-mae 18

# 四阶段离线回归，使用假 Gemini 客户端和本机 HTTP Mock，无需密钥
& .\.venv\Scripts\python.exe -m pytest -v
```

透明图检查前景占比、内部空洞、上边及左右裁切，允许半身像贴底。不透明图检查空白帧。提供参考图时，另算白底中性姿态 RGB MAE。导出错误、空输入和损坏图片会使检查失败。加 `--fail-on-export-warnings` 可把导出警告也视为失败。命令 `qa` 输出 JSON，通过返回 0，失败返回 1。

打开输出目录的 `qa_report.html` 查看每轮指标、视觉审片和回滚原因。请把同目录的 `qa_contact_sheet.png`、参考图和热图一起保留。绿框和红框分别表示单姿态硬指标通过和失败，总结论还考虑导出及视觉评分。`qa_report.json` 记录各轮原图路径和修复步骤，重渲染结果位于 `renders/qa_round_02/` 等目录。

以下命令需要已配置的 PSD2Live 服务。第二条还会调用 Gemini 生成服务。

```powershell
& .\.venv\Scripts\python.exe -m wt_live2d.cli rig --psd outputs/demo/model.psd --out outputs/rig --qa
& .\.venv\Scripts\python.exe -m wt_live2d.cli run --image portrait.png --out outputs/full --rig --qa
```

`--qa` 默认只做硬指标检查。建模时需保留姿态渲染。`rig` 或 `run --rig` 加 `--qa-visual-review` 会自动启用 QA，并向所选规划后端发送拼图、可用参考图和诊断。单独执行 `qa` 时用 `--visual-review` 开启审片，默认要求审片通过且分数至少 7.5。仅当需要在当前打开的工程上尝试修复时才给单独的 `qa` 指定 `--endpoint`，先确认服务中打开的工程与渲染匹配。

修复需要 MCP 连接和审片建议，Python 调用也可传入 `repair_planner`。没有建议时直接结束。默认最多修复两次，共评估三轮。`qa --max-repair-rounds` 接受 0 到 5，设为 0 只评估。修复前建立检查点并预览，编辑失败或复查退化会尝试回滚并停止。串联建模时，保留的修复会按原配置重新保存工程和导出。独立 `qa` 命令不自动覆盖工程文件或导出物。
