"""Sprint 5A cross-project acceptance tests."""
from contextlib import nullcontext
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import cv2
import numpy as np
from PIL import Image
import pytest

from wt_live2d.orchestrator.pipeline import run_refine_pipeline
from wt_live2d.postprocess.pixel_restorer import Layer, layer_error_diagnostics, quality
from wt_live2d.qa.pre_rig_audit import audit_layers_pre_rig
from wt_live2d.rigging import auto_rigger, export_checks
from wt_live2d.rigging.export_checks import (
    artifact_errors, inspect_moc3_runtime_warnings, scan_export_secret_errors,
)
from wt_live2d.schema.project import LayerSpec, PostprocessReport
from wt_live2d.schema.rig import ExportTargetReport, RigConfig
from wt_live2d.splitters import base


def layer(key, shape=(120, 200), z=0, **kw):
    spec = LayerSpec(id=key, name=key, z_index=z, image_path="a.png", **kw)
    return Layer(spec, np.zeros((*shape, 4), np.uint8))


def test_shift_against_direct_translation(tmp_path):
    hair = layer("03_side_hair_l")
    hair.rgba[10:100, 20:160] = 255
    under = layer("torso_base", z=-1)
    under.rgba[30:90, :70] = 255
    result = audit_layers_pre_rig([hair, under], face_width=335, out_dir=str(tmp_path))
    mask = hair.rgba[..., 3]
    other = under.rgba[..., 3]
    inside = cv2.erode(mask | other, np.ones((5, 5), np.uint8))
    hole = np.zeros_like(mask)
    for dx, dy in ((24, 0), (-24, 0), (0, 6), (0, -6)):
        shifted = cv2.warpAffine(mask, np.float32([[1, 0, dx], [0, 1, dy]]), (200, 120))
        hole |= inside & mask & ~other & ~shifted
    hole = cv2.morphologyEx(hole, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    assert result["total_exposed_pixels"] == np.count_nonzero(hole) > 20
    assert result["exposure_layers"][0]["shift"] == [24, 6]
    with Image.open(result["cyan_preview_path"]) as preview:
        assert preview.getpixel((0, 0)) == (78, 205, 235)
    with Image.open(result["exposure_map_path"]) as preview:
        assert np.array_equal(np.array(preview)[..., 1] < 100, hole > 0)
    under.rgba[:] = 255
    assert not audit_layers_pre_rig([under, hair])["exposure_layers"]


@pytest.mark.parametrize("key,role,shift", [
    ("bangs", "other", [14, 8]), ("unknown", "hair_back", [26, 8]),
    ("unknown", "eye", [10, 6]), ("mouth_lip", "other", [10, 6]),
    ("nose", "other", [12, 6]), ("arm_L", "other", [16, 8]),
    ("outer_front", "other", [14, 6]),
])
def test_face_scale_and_active_parts(key, role, shift):
    face = layer("01_face_base", (120, 500))
    face.rgba[10:100, :335, 3] = 128
    moving = layer(key, (120, 500), role=role)
    moving.rgba[10:100, 350:480, 3] = 128
    result = audit_layers_pre_rig([moving, face])
    assert result["scale"] == 1
    assert [r["shift"] for r in result["exposure_layers"]] == [shift]


def test_empty_and_filter(tmp_path):
    layers = [layer("hand", **kw) for kw in (
        dict(visible=False), dict(opacity=0.), dict(is_expression_alt=True), dict(blend_mode="screen"))]
    for item in layers:
        item.rgba[:] = 255
    assert audit_layers_pre_rig(layers, out_dir=tmp_path) == audit_layers_pre_rig([])
    assert not list(tmp_path.iterdir())
    with pytest.raises(ValueError):
        audit_layers_pre_rig([layer("hand")], face_width=0)


def test_stray_union_and_resize(tmp_path):
    layers = [layer(k, (120, 1600)) for k in ("01_lash_L", "brow_R", "neck", "body")]
    for item in layers:
        item.rgba[:60, :60, 3] = 255
        item.rgba[:10, 400:410, 3] = 49
        item.rgba[:5, 900:906, 3] = 255
        item.rgba[:5, 200:205, 3] = 255
        item.rgba[:10, 600:610, 3] = 48
    result = audit_layers_pre_rig(layers, out_dir=tmp_path)
    assert result["total_far_stray_pixels"] == 130
    assert [r["id"] for r in result["far_stray_chunks"]] == ["neck", "body"]
    assert result["far_stray_chunks"][0]["largest_chunk_pixels"] == 100
    assert result["far_stray_chunks"][0]["chunk_count"] == 2
    for filename in ("pre_rig_cyan.png", "pre_rig_exposure.png"):
        with Image.open(tmp_path / filename) as image:
            assert max(image.size) == 1280


def test_visible_error_ranking():
    low, high = layer("low", (1, 5)), layer("high", (1, 5), z=1, blend_mode="multiply")
    low.rgba[:, :3, 3] = 255
    high.rgba[:, :, 3] = [127, 128, 255, 0, 255]
    ref = np.zeros_like(low.rgba)
    ref[:, :4, 3] = 255
    image = ref.copy()
    image[0, :, :3] = [[8, 4, 0], [0, 0, 30], [9, 9, 9], [2, 2, 2], [255]*3]
    hidden = layer("hidden", (1, 5), z=2, visible=False)
    hidden.rgba[:] = 255
    d = layer_error_diagnostics([high, hidden, low], image, ref)
    assert d["p99_max_channel_diff"] == pytest.approx(29.37)
    assert d["pct_pixels_le8"] == 50
    assert d["unassigned_pixels"] == 1 and d["unassigned_mae"] == 2
    assert [(r["id"], r["visible_pixels"], r["mae"]) for r in d["visible_layers"]] == [
        ("high", 2, 9.5), ("low", 1, 4)]
    image[..., 3] = 0
    white = layer_error_diagnostics([], image, ref, white_background=True)
    assert white["unassigned_mae"] == quality(image, ref, white_background=True)[0] == 255
    empty = layer_error_diagnostics([], ref, image)
    assert empty["unassigned_mae"] is None and empty["p99_max_channel_diff"] == 0


def test_pipeline_margin_and_preview(tmp_path):
    item = layer("bangs", restore_policy="keep")
    item.rgba[20:90, 30:160] = 255
    Image.fromarray(item.rgba).save(tmp_path / "a.png")
    manifest = tmp_path / "manifest.json"
    base.write_json(manifest, dict(canvas_width=200, canvas_height=120, reference_image="a.png",
                                   layers=[item.spec.model_dump()]))
    report = run_refine_pipeline(manifest, tmp_path, canvas_margin=.1)
    assert report.layer_diagnostics["visible_layers"][0]["visible_pixels"] == 9100
    paths = [Path(report.pre_rig_audit[k]) for k in ("cyan_preview_path", "exposure_map_path")]
    assert any(report.canvas_margin_pixels)
    for path in paths:
        with Image.open(path) as image:
            assert image.size == (200, 120)
        path.write_bytes(b"preserved")
    preview = run_refine_pipeline(manifest, tmp_path, build_psd=False)
    assert preview.pre_rig_audit["cyan_preview_path"] is None
    assert preview.pre_rig_audit["total_exposed_pixels"] == report.pre_rig_audit["total_exposed_pixels"]
    assert all(p.read_bytes() == b"preserved" for p in paths)
    raw = json.loads((tmp_path / "preview_report.json").read_bytes())
    assert raw.pop("layer_diagnostics") == preview.layer_diagnostics
    raw.pop("pre_rig_audit")
    assert PostprocessReport.model_validate(raw).pre_rig_audit == {}


def model(folder):
    output = folder / "model.moc3"
    output.write_bytes(b"MOC3" + bytes(60))
    Image.new("RGBA", (2, 2)).save(folder / "a.png")
    base.write_json(folder / "model.model3.json", {
        "Groups": [{"Name": "EyeBlink", "Ids": []}],
        "FileReferences": {"Moc": output.name, "Textures": ["a.png"], "Physics": "a.physics3.json"}})
    base.write_json(folder / "a.physics3.json", {
        "Meta": dict(PhysicsSettingCount=1, TotalInputCount=1, TotalOutputCount=1, VertexCount=0),
        "PhysicsSettings": [{"Input": [{"Source": {"Id": "ParamA"}}],
                             "Output": [{"Destination": {"Id": "ParamB"}}], "Vertices": []}]})
    return ExportTargetReport(target="moc3", output_path=str(output))


def test_runtime(tmp_path):
    export = model(tmp_path)
    assert not artifact_errors(export)
    warnings = inspect_moc3_runtime_warnings(export)
    assert len(warnings) == 3
    assert "Unexpected moc3 version byte: 0" in warnings
    assert all(any(name in w for w in warnings) for name in ("EyeBlink", "LipSync"))
    entry = tmp_path / "model.model3.json"
    data = json.loads(entry.read_bytes())
    data["Groups"] = [dict(Name=k, Ids=["ParamA"]) for k in ("EyeBlink", "LipSync")]
    base.write_json(entry, data)
    output = Path(export.output_path)
    for present, absent in ((b"ParamA", "ParamB"), (b"ParamB", "ParamA")):
        output.write_bytes(b"MOC3\x06" + present + b"\0" + absent.encode() + b"X\0" + bytes(60))
        warnings = inspect_moc3_runtime_warnings(export)
        assert len(warnings) == 1 and absent in warnings[0] and "1" in warnings[0]
    output.write_bytes(b"MOC3\x01ParamA\0ParamB\0" + bytes(60))
    assert not inspect_moc3_runtime_warnings(export)
    entry.write_text("{", encoding="utf-8")
    assert inspect_moc3_runtime_warnings(export) and artifact_errors(export)
    output.unlink()
    assert not inspect_moc3_runtime_warnings(export)


@pytest.mark.parametrize("local", [r"C:\Users\Private", "/HOME/Private", "/users/Private"])
def test_runtime_privacy(tmp_path, local):
    export = model(tmp_path)
    base.write_json(tmp_path / "a.vtube.json", {"path": local})
    warnings = inspect_moc3_runtime_warnings(export)
    assert any("a.vtube.json" in w for w in warnings)
    assert "Private" not in str(warnings)
    export.target = "cmo3"
    assert not inspect_moc3_runtime_warnings(export)


@pytest.mark.parametrize("prefix", ["AIza", "sk-", "ghp_", "gho_", "xoxb-", "xoxp-"])
def test_secrets(tmp_path, prefix):
    export = model(tmp_path)
    folder = tmp_path / "nested"
    folder.mkdir()
    path = folder / "other.report.json"
    token = prefix.ljust(16, "Z")
    base.write_json(path, ["fa09" * 16, "a" + token, token[:-1]])
    assert not scan_export_secret_errors(export)
    path.write_bytes(b"\xff" + json.dumps([token]).encode())
    errors = scan_export_secret_errors(export)
    assert errors == artifact_errors(export) and len(errors) == 1
    assert path.name in errors[0] and prefix in errors[0] and "Z" not in errors[0]


@pytest.mark.parametrize("name", ["", "   ", "missing/model.moc3", "model.moc3"])
def test_missing_export_never_scans(tmp_path, monkeypatch, name):
    output = str(tmp_path / name) if name.strip() else name
    export = ExportTargetReport(target="moc3", output_path=output)

    def forbidden(*args, **kwargs):
        pytest.fail("Missing export must not trigger directory traversal")

    with monkeypatch.context() as patch:
        patch.setattr(export_checks, "_json_files", forbidden)
        patch.setattr(Path, "rglob", forbidden)
        if not name.strip():
            patch.setattr(export_checks, "Path", forbidden)
        assert scan_export_secret_errors(export) == []
        assert inspect_moc3_runtime_warnings(export) == []
        if name.strip():
            assert artifact_errors(export) == [f"Missing export: {Path(output).resolve()}"]
        else:
            assert artifact_errors(export) == ["Missing export: empty output path"]


def test_missing_export_unrelated_report(tmp_path, monkeypatch):
    report = tmp_path / "other" / "model.moc3.report.json"
    report.parent.mkdir()
    base.write_json(report, {})
    export = ExportTargetReport(target="moc3", output_path=str(tmp_path / "model.moc3"),
                                report_json_path=str(report))
    scan = Mock(side_effect=AssertionError("Unrelated report must not enable scanning"))
    monkeypatch.setattr(export_checks, "_json_files", scan)
    assert scan_export_secret_errors(export) == []
    scan.assert_not_called()


def test_missing_export_secret_report(tmp_path, monkeypatch):
    token = "sk-" + "Sensitive" * 4

    def export(client, method, target, output_directory):
        report = Path(output_directory) / "model.moc3.report.json"
        base.write_json(report, {"warnings": [token], "loss_summary": {"detail": token}})
        return {"files": ["model.moc3"]}

    monkeypatch.setattr(auto_rigger, "_write", export)
    parse = Mock(side_effect=AssertionError("Contaminated report reached parser"))
    monkeypatch.setattr(auto_rigger, "parse_export_loss_report", parse)
    result = auto_rigger.export_target_artifact(None, tmp_path, "moc3")
    assert not Path(result.output_path).exists()
    assert result.errors == ["Potential secret (sk-) in model.moc3.report.json"]
    assert not result.warnings and not result.loss_summary
    assert "Sensitive" not in result.model_dump_json()
    parse.assert_not_called()


@pytest.mark.parametrize("secret", [False, True])
def test_export_integration(tmp_path, monkeypatch, secret):
    def export(client, method, target, output_directory):
        folder = Path(output_directory)
        result = model(folder)
        Path(result.output_path).write_bytes(b"MOC3" + bytes(61))
        message = "sk-" + "Sensitive"*4 if secret else "Unexpected moc3 version byte: 0"
        base.write_json(folder / "model.moc3.report.json", {"warnings": [message]})
        return {"files": ["model.moc3"]}
    monkeypatch.setattr(auto_rigger, "_write", export)
    result = auto_rigger.export_target_artifact(None, tmp_path, "moc3")
    if secret:
        assert result.errors and "Sensitive" not in result.model_dump_json()
    else:
        assert not result.errors and len(result.warnings) == 4
        assert any("Physics IDs missing from moc3: 2" in w for w in result.warnings)
        assert result.warnings.count("Unexpected moc3 version byte: 0") == 1


@pytest.mark.parametrize("options,expected", [
    ({}, (.52, .53, True, "SIMULATION")),
    (dict(head_strength=0., body_strength=1.5, mouth_outline=False, back_hair_mode="CLASSIC"),
     (0., 1.5, False, "CLASSIC")),
])
def test_rig_import(tmp_path, monkeypatch, options, expected):
    psd = tmp_path / "model.psd"
    psd.touch()
    client = Mock()
    client.overview.return_value = SimpleNamespace(data={"state": "ready"})
    client.call.side_effect = RuntimeError("stop at import")
    monkeypatch.setattr(auto_rigger, "reconstruction_for", lambda p: {"parts": {}})
    monkeypatch.setattr(auto_rigger, "rig_connection", lambda cfg, c: nullcontext(client))
    with pytest.raises(RuntimeError, match="stop at import"):
        auto_rigger.run_auto_rig(psd, tmp_path, config=RigConfig(**options))
    method, request = client.call.call_args.args
    assert method == "project_import_psd"
    assert tuple(request["preset"][key] for key in (
        "headStrength", "bodyStrength", "mouthOutline", "backHair")) == expected


@pytest.mark.parametrize("options", [dict(head_strength=-.01), dict(body_strength=1.51),
                                      dict(mouth_outline=0), dict(head_strength=float("nan"))])
def test_invalid_rig(options):
    with pytest.raises(ValueError):
        RigConfig(**options)


@pytest.mark.parametrize("failures", [2, 3])
def test_replace_retry(tmp_path, monkeypatch, failures):
    path = tmp_path / "result.json"
    base.write_json(path, "old")
    replace = Path.replace
    attempts, sleeps = [], []
    error = PermissionError("busy")

    def locked(temp, target):
        attempts.append(temp)
        if len(attempts) <= failures:
            raise error
        return replace(temp, target)

    monkeypatch.setattr(Path, "replace", locked)
    monkeypatch.setattr(base.time, "sleep", sleeps.append)
    if failures == 3:
        with pytest.raises(PermissionError) as exc:
            base.write_json(path, "new", retries=2)
        assert exc.value is error
    else:
        base.write_json(path, "new")
    assert json.loads(path.read_bytes()) == ("old" if failures == 3 else "new")
    assert sleeps == [.02, .04] and len(attempts) == 3
    assert list(tmp_path.iterdir()) == [path]
