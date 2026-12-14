# WHATS THIS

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
