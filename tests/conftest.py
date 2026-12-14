import json
from pathlib import Path
from wt_live2d.postprocess.psd_builder import staging_directory

import numpy as np
from PIL import Image
import pytest
from wt_live2d.rigging import psd2live_mcp


@pytest.fixture(autouse=True)
def isolate_psd2live(monkeypatch):
    monkeypatch.setattr(psd2live_mcp, "discover_local_psd2live_mcp", lambda *a, **kw: (None, None))


@pytest.fixture
def workspace():
    with staging_directory(Path.cwd()) as directory:
        yield directory


@pytest.fixture
def scene(workspace):
    def blank():
        return np.zeros((96, 112, 4), np.uint8)

    entries = []

    def add(key, name, role, pixels, **kwargs):
        filename = key + ".png"
        Image.fromarray(pixels).save(workspace / filename)
        entries.append(dict(id=key, name=name, image_path=filename, role=role,
                            z_index=len(entries), **kwargs))

    # Construct ground truth independently of the compositor under test.
    back = blank()
    back[4:93, 6:106] = [64, 36, 70, 255]
    add("back_hair", "後ろ髪", "hair_back", back, restore_policy="restore")
    ref = back.copy()
    face = blank()
    face[15:88, 14:98] = [220, 170, 150, 255]
    face[61:73, 24:41] = [220, 151, 147, 255]
    ref[15:88, 14:98] = face[15:88, 14:98]
    face[22:31, 36:71] = [182, 137, 131, 255]
    face[26, 42:55] = [85, 60, 60, 255]
    face[75, 49:65] = [31, 19, 16, 255]
    for x in (29, 69):
        face[42:55, x:x+14] = [80, 45, 40, 255]
    add("face", "脸", "face", face, group="Head", restore_policy="restore")
    for key, name, x in (("eye_l", "左目", 29), ("eye_r", "오른눈", 69)):
        eye = blank()[:13, :14]
        eye[:] = [20, 35, 78, 255]
        ref[42:55, x:x+14] = eye
        add(key, name, "eye", eye, group="Head/Eyes", left=x, top=42)
    smile = blank()
    smile[47:49, 24:87] = [225, 155, 143, 255]
    add("smile", "笑眼", "eye", smile, group="Head/Eyes",
        is_expression_alt=True, visible=False)
    bangs = blank()
    rng = np.random.default_rng(713)
    bangs[8:36, 17:95, :3] = rng.integers(60, 195, (28, 78, 3))
    bangs[8:36, 17:95, 3] = 255
    ref[8:36, 17:95] = bangs[8:36, 17:95]
    bangs[8:36, 17:95, :3] += 12
    bangs[4:7, 3:6] = [255, 255, 255, 190]
    add("bangs", "刘海", "hair_front", bangs, group="Head", left=2, top=-1)
    shadow = blank()
    shadow[80:85, 42:72] = [153, 153, 153, 255]
    ref[80:85, 42:72, :3] = [176, 136, 120]
    shadow[80:85, 42:52, :3] = 51
    ref[80:85, 42:52, :3] = [132, 102, 90]
    add("shadow", "影", "shadow", shadow, blend_mode="multiply", opacity=.5)
    Image.fromarray(ref).save(workspace / "ref.png")
    path = workspace / "manifest.json"
    path.write_text(json.dumps(dict(canvas_width=112, canvas_height=96,
                                    reference_image="ref.png", layers=entries[::-1])),
                    encoding="utf-8")
    return path
