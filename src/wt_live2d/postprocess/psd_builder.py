import json
from pathlib import Path
import subprocess
import time
from contextlib import contextmanager
from shutil import rmtree
from uuid import uuid4

from PIL import Image

from .pixel_restorer import composite

WRITER = Path(__file__).resolve().parents[3] / "tools/psd_writer/build_psd.mjs"


@contextmanager
def staging_directory(parent, *, retries=5, delay_seconds=0.05):
    if retries < 0 or delay_seconds < 0:
        raise ValueError("negative cleanup retry settings")
    # Inherit the workspace ACL on Windows, including sandbox access.
    root = parent / (".wt-" + uuid4().hex)
    root.mkdir()
    try:
        yield root
    finally:
        for attempt in range(retries + 1):
            try:
                rmtree(root)
                break
            except FileNotFoundError:
                break
            except PermissionError:
                if attempt == retries:
                    raise
                time.sleep(delay_seconds * 2**attempt)


def build_layered_psd(layers, output, preview=None):
    output = Path(output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    if preview is None:
        preview = composite(layers, layers[0].rgba)
    h, w = preview.shape[:2]
    with staging_directory(output.parent) as root:
        Image.fromarray(preview).save(root / "preview.png")
        entries = []
        for i, layer in enumerate(layers):
            image = Image.fromarray(layer.rgba)
            box = image.getchannel("A").getbbox()
            tile = image.crop(box) if box else Image.new("RGBA", (1, 1))
            filename = f"{i}.png"
            tile.save(root / filename)
            entries.append(layer.spec.model_dump() | {
                "image_path": filename, "left": box[0] if box else 0,
                "top": box[1] if box else 0,
            })
        spec = root / "spec.json"
        spec.write_text(json.dumps({
            "canvas_width": w, "canvas_height": h,
            "preview_path": "preview.png", "layers": entries,
        }, ensure_ascii=False), encoding="utf-8")
        target = root / "model.psd"
        proc = subprocess.run(
            ["node", str(WRITER), "--spec", str(spec), "--out", str(target)],
            capture_output=True, encoding="utf-8",
        )
        if proc.returncode:
            raise RuntimeError(f"PSD writer failed ({proc.returncode}): {proc.stderr.strip()}")
        target.replace(output)
