import json
import subprocess

import numpy as np
import pytest
from PIL import Image
from psd_tools import PSDImage
from psd_tools.constants import BlendMode
from pydantic import ValidationError

from wt_live2d.orchestrator.pipeline import load_images
from wt_live2d.postprocess import psd_builder
from wt_live2d.postprocess.pixel_restorer import Layer
from wt_live2d.schema.project import LayerManifest, LayerSpec


def spec(**options):
    return dict(id="id", image_path="tile.png", name="白", z_index=1) | options


@pytest.mark.parametrize("invalid", [
    {"layers": []}, {"layers": [spec(), spec()]}, {"layers": [spec(id=" ")]},
    {"layers": [spec(opacity=1.1)]}, {"layers": [spec(group="Head//Eyes")]},
    {"layers": [spec(blend_mode="bad")]}, {"canvas_height": 0}, {"schema_version": "2.0"},
])
def test_invalid_manifest(invalid):
    manifest = dict(canvas_width=12, canvas_height=10, reference_image="ref.png", layers=[spec()])
    with pytest.raises(ValidationError):
        LayerManifest.model_validate(manifest | invalid)


def test_image_errors(scene):
    data = json.loads(scene.read_bytes())
    data["canvas_width"] += 1
    scene.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(ValueError, match="reference_image size"):
        load_images(scene)
    data["canvas_width"] -= 1
    data["layers"][0]["image_path"] = "missing.png"
    scene.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(FileNotFoundError, match="missing.png"):
        load_images(scene)


def test_empty_and_interleaved(workspace):
    path = workspace / "model.psd"
    layers = []
    for i, mode in enumerate(["normal", "screen", "linear_dodge", "overlay"]):
        image = np.zeros((10, 12, 4), np.uint8)
        if i:
            image[2:7, 3:9] = [39, 77, 12, 160]
        s = LayerSpec(**spec(z_index=i, group="H" if i % 2 else None, name=str(i),
                             id=str(i), blend_mode=mode))
        layers.append(Layer(s, image))
    psd_builder.build_layered_psd(layers[::-1], path)
    psd = PSDImage.open(path)
    assert [l.name for l in psd] == ["0", "H", "2", "H"]
    assert psd[0].bbox == (0, 0, 1, 1) and psd[0].topil().getpixel((0, 0))[3] == 0
    assert psd[1][0].blend_mode == BlendMode.SCREEN
    assert psd[2].blend_mode == BlendMode.LINEAR_DODGE
    assert psd[3][0].blend_mode == BlendMode.OVERLAY
    assert psd[2].topil().getpixel((0, 0)) == (39, 77, 12, 160)
    assert list(workspace.iterdir()) == [path]


def test_node_errors(workspace):
    source, out = workspace / "spec.json", workspace / "out.psd"
    Image.new("RGBA", (2, 2)).save(workspace / "preview.png")
    for item, message in [(spec(), "tile.png"), (spec(opacity=-1), "invalid layer settings")]:
        source.write_text(json.dumps(dict(canvas_width=2, canvas_height=2,
                                          preview_path="preview.png", layers=[item])),
                          encoding="utf-8")
        proc = subprocess.run(["node", psd_builder.WRITER, "--spec", source, "--out", out],
                              capture_output=True, encoding="utf-8")
        assert proc.returncode and message in proc.stderr and not out.exists()


def test_writer_failure_cleanup(workspace, monkeypatch):
    path = workspace / "model.psd"
    path.write_bytes(b"prior output")
    monkeypatch.setattr(psd_builder, "WRITER", workspace / "absent.mjs")
    layer = Layer(LayerSpec(**spec()), np.zeros((4, 4, 4), np.uint8))
    with pytest.raises(RuntimeError, match="PSD writer failed"):
        psd_builder.build_layered_psd([layer], path)
    assert path.read_bytes() == b"prior output"
    assert list(workspace.iterdir()) == [path]


@pytest.mark.parametrize("locked", [0, 2, 3])
def test_staging_lock_retry(workspace, monkeypatch, locked):
    remove = psd_builder.rmtree
    error = PermissionError("locked")
    calls, sleeps = [], []

    def cleanup(path):
        calls.append(path)
        if len(calls) <= locked:
            raise error
        remove(path)

    monkeypatch.setattr(psd_builder, "rmtree", cleanup)
    monkeypatch.setattr(psd_builder.time, "sleep", sleeps.append)
    if locked == 3:
        with pytest.raises(PermissionError) as caught:
            with psd_builder.staging_directory(workspace, retries=2) as folder:
                assert folder.is_dir()
        assert caught.value is error
        remove(folder)
    else:
        with psd_builder.staging_directory(workspace, retries=2) as folder:
            assert folder.is_dir()
    assert not folder.exists()
    assert calls == [folder] * min(locked + 1, 3)
    assert sleeps == [0.05, 0.1][:locked]


def test_staging_already_removed(workspace):
    with psd_builder.staging_directory(workspace) as folder:
        folder.rmdir()
