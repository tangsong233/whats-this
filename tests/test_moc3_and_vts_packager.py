import json
import re
from pathlib import Path
import struct
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image

from wt_live2d.cli import main
from wt_live2d.rigging.export_checks import artifact_errors, inspect_moc3_runtime_warnings
from wt_live2d.rigging.moc3_inspector import inspect_texture_bleed, parse_moc3
from wt_live2d.rigging.vts_packager import (
    build_vtube_config, dilate_transparent_rgb, package_vts_bundle,
    package_vts_bundle_atomic_replace, resolve_face_box,
)
from wt_live2d.schema.rig import ExportTargetReport


def binary(order="<", version=5, base=1984, **changes):
    data = bytearray(base + 1024)
    data[:6] = b"MOC3" + bytes([version, int(order == ">")])
    cursor = base

    def add(i, fmt, *values):
        nonlocal cursor
        struct.pack_into(order + "I", data, 64 + 4 * i, cursor)
        record = struct.Struct(order + fmt)
        record.pack_into(data, cursor, *changes.get(str(i), values))
        cursor += record.size

    add(0, "17I", 1, 1, 1, 0, 1, 2, *([0] * 9), 6, 3)
    add(1, "5fB", 100, 50, 100, 100, 200, 0)
    add(3, "64s", b"PartA")
    add(11, "64s", b"Warp")
    add(33, "64s", b"Mesh")
    for i, value in zip((39, 40, 41, 43, 44, 45, 46), (0, -1, 0, 3, 0, 0, 3)):
        add(i, "i", value)
    add(50, "64s64s", b"ParamAngleX", b"ParamEyeLOpen")
    add(51, "ff", 6, 1)
    add(52, "ff", -4, 0)
    add(53, "ff", 0, 1)
    # Deliberate decoy outside the parameter section.
    data[-10:] = b"ParamFake\0"
    return data


@pytest.mark.parametrize("order", ["<", ">"])
@pytest.mark.parametrize("version", range(1, 7))
def test_moc3(order, version):
    info = parse_moc3(bytes(binary(order, version)))
    assert info["errors"] == [] and not info["is_placeholder"]
    assert info["version"] == version and info["endian"] == (order == ">")
    assert info["canvas"]["height"] == 200 and info["counts"]["vertex_indices"] == 3
    assert info["part_ids"] == ["PartA"] and info["deformer_ids"] == ["Warp"]
    assert info["parameters"][0] == dict(id="ParamAngleX", min=-4, max=6, default=0)
    assert info["art_meshes"] == [dict(id="Mesh", part_index=0, deformer_index=-1,
                                       texture_no=0, vertex_count=3, index_count=3)]


@pytest.mark.parametrize("data, message", [
    (b"BAD!", "magic"), (b"MOC3", "Truncated"), (binary(version=7), "version"),
    (binary(base=2000), "1984"), (binary(**{"51": [float("nan"), 1]}), "NaN"),
    (binary(**{"52": [float("inf"), 0]}), "Inf"), (binary(**{"52": [9, 0]}), "min > max"),
    (binary(**{"53": [8, 1]}), "default"), (binary(**{"46": [2]}), "index_count"),
    (binary(**{"50": [b"A", b"A"]}), "Duplicate"), (binary(**{"44": [1]}), "UV"),
])
def test_malformed(data, message):
    info = parse_moc3(data)
    assert message in str(info["errors"])
    json.dumps(info, allow_nan=False)


def test_placeholder_and_bounds():
    stub = parse_moc3(b"MOC3" + bytes(60))
    assert stub["is_placeholder"] and not stub["errors"]
    for index in (0, 1, 33, 50, 53):
        data = binary()
        struct.pack_into("<I", data, 64 + 4 * index, 0xFFFFFFFF)
        assert "out of bounds" in str(parse_moc3(data)["errors"])


def write(path, data):
    path.write_text(json.dumps(data), encoding="utf-8")


@pytest.fixture
def source(tmp_path):
    root = tmp_path / "input"
    root.mkdir()
    (root / "model.moc3").write_bytes(binary())
    tex = np.zeros((40, 40, 4), np.uint8)
    tex[12:28, 10:30] = [20, 45, 80, 255]
    Image.fromarray(tex).save(root / "map.png")
    refs = dict(Moc="model.moc3", Textures=["map.png"], Physics="model.physics3.json",
                DisplayInfo="model.cdi3.json", Pose="pose.json", UserData="user.json",
                Expressions=[dict(File="a.exp3.json")],
                Motions=dict(Idle=[dict(File="idle.motion3.json", Sound="sounds/a.wav")]))
    for file in ("model.cdi3.json", "pose.json", "user.json", "x.report.json", "extra.vtube.json"):
        write(root / file, {})
    (root / "sounds").mkdir()
    (root / "sounds/a.wav").write_bytes(b"audio")
    (root / "x.bak").write_bytes(b"old")
    (root / "_qa").mkdir()
    (root / "_qa/log.txt").write_bytes(b"debug")
    write(root / "idle.motion3.json", dict(Curves=[], Meta=dict(
        CurveCount=0, TotalSegmentCount=0, TotalPointCount=0)))
    write(root / "a.exp3.json", dict(Parameters=[dict(Id="ParamAngleX", Value=1)]))
    write(root / "model.physics3.json", dict(
        Meta=dict(PhysicsSettingCount=1, TotalInputCount=1, TotalOutputCount=1, VertexCount=0),
        PhysicsSettings=[dict(Input=[dict(Source=dict(Id="PartA", Target="Part"))],
                              Output=[dict(Destination=dict(Id="ParamAngleX"))], Vertices=[])]))
    groups = [dict(Name=n, Ids=["ParamEyeLOpen"]) for n in ("EyeBlink", "LipSync")]
    write(root / "model.model3.json", dict(FileReferences=refs, Groups=groups))
    return root


def test_exact_runtime_ids(source):
    export = ExportTargetReport(target="moc3", output_path=str(source / "model.moc3"))
    assert not artifact_errors(export)
    warnings = inspect_moc3_runtime_warnings(export)
    assert len(warnings) == 1 and "color-bleed" in warnings[0]
    (source / "model.moc3").write_bytes(binary(**{"41": [1], "53": [7, 0]}))
    for file, old, new in (("model.physics3.json", "ParamAngleX", "ParamFake"),
                           ("a.exp3.json", "ParamAngleX", "MissingExp"),
                           ("model.model3.json", "ParamEyeLOpen", "MissingGroup")):
        path = source / file
        path.write_text(path.read_text().replace(old, new))
    warnings = str(inspect_moc3_runtime_warnings(export))
    for expected in ("Physics IDs", "ParamFake", "MissingExp", "MissingGroup", "EyeBlink",
                     "LipSync", "texture_no", "default"):
        assert expected in warnings


@pytest.mark.parametrize("alpha,size", [(255, 40), (0, 40), (0, 3)])
def test_no_false_rim(source, alpha, size):
    image = Image.new("RGBA", (size, size), (0, 0, 0, alpha))
    if size == 3:
        image.putpixel((1, 1), (20, 20, 20, 255))
    image.save(source / "map.png")
    export = ExportTargetReport(target="moc3", output_path=str(source / "model.moc3"))
    assert not inspect_moc3_runtime_warnings(export)
    assert inspect_texture_bleed(source / "map.png", rim_radius=0)["rim_pixels"] == 0


@pytest.mark.parametrize("alpha", [2, 16, 255])
def test_bleed(alpha):
    image = np.zeros((32, 40, 4), np.uint8)
    image[2, 2] = [255, 2, 3, alpha]
    image[8, 8] = [0, 0, 0, alpha]
    image[6, 6] = [1, 1, 200, 1]
    original = image.copy()
    out, stats = dilate_transparent_rgb(image)
    np.testing.assert_array_equal(image, original)
    np.testing.assert_array_equal(out[:, :, 3], image[:, :, 3])
    visible = image[:, :, 3] > 0
    np.testing.assert_array_equal(out[visible], image[visible])
    if alpha >= 16:
        assert (out[~visible, :3] == [255, 2, 3]).all()
    for key in ("a0_nonblack_pct", "rim_nonblack_pct"):
        assert stats["before"][key] == 0 and stats["after"][key] == 100
    image[:, :, :3] = 0
    np.testing.assert_array_equal(dilate_transparent_rgb(image)[0], image)


@pytest.mark.parametrize("mode", ["face", "mouse"])
def test_config(mode):
    info = parse_moc3(binary())
    for suffix in ("AngleY", "AngleZ", "BodyAngleX", "BodyAngleY", "BodyAngleZ", "EyeBallX",
                   "EyeBallY", "BrowLY", "BrowRY", "Breath", "BodyLeanZ"):
        info["parameters"].append(dict(id="Param" + suffix, min=-1, max=1, default=0))
    files = ["z.exp3.json", "a.exp3.json"]
    cfg = build_vtube_config(info, "m.model3.json", "M", mode=mode, expression_files=files)
    assert cfg == build_vtube_config(info, "m.model3.json", "M", mode=mode, expression_files=files[::-1])
    assert cfg["ModelPositionMovement"]["Z"] == 0 and cfg["ModelPosition"]["Scale"] > 0
    assert cfg["Live2DPhysicsFPS"] == 3 and cfg["UseLegacyPhysics"] is False
    assert [h["File"] for h in cfg["Hotkeys"]] == files[::-1]
    ids = {cfg["ModelID"]} | {h["HotkeyID"] for h in cfg["Hotkeys"]}
    assert len(ids) == 3 and all(re.fullmatch("[a-f0-9]{32}", i) for i in ids)
    rows = {r["Output"]: r for r in cfg["ParameterSettings"]}
    assert "ParamEyeROpen" not in rows
    assert rows["ParamAngleX"]["OutputRangeLower"] == -4
    assert rows["ParamAngleX"]["OutputRangeUpper"] == 6
    for key, row in rows.items():
        assert row["UseBlinking"] == (key == "ParamEyeLOpen")
        assert row["UseBreathing"] == (key == "ParamBreath")
        if key != "ParamAngleX":
            assert all(-1 <= row[k] <= 1 for k in ("OutputRangeLower", "OutputRangeUpper"))
    if mode == "face":
        lean = rows["ParamBodyLeanZ"]
        assert (lean["Input"], lean["InputRangeLower"], lean["InputRangeUpper"]) == ("FacePositionZ", 10, -10)
    else:
        assert len([r for r in rows.values() if r["Input"].startswith("MousePosition")]) == 10
        for target in ("ParamAngleZ", "ParamBodyAngleZ"):
            assert rows[target]["OutputRangeLower"] > rows[target]["OutputRangeUpper"]
    with pytest.raises(ValueError):
        build_vtube_config(info, "m.model3.json", "M", mode="bad")


def test_bundle(source, tmp_path):
    before = {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}
    out = tmp_path / "out"
    report = package_vts_bundle(source, out, model_name="M", mode="mouse", pack_zip=True,
                                face_box=[12, 12, 26, 25])
    assert report == json.loads((out / "_vts_build_report.json").read_bytes())
    assert not report["warnings"] and not report["artifact_errors"]
    assert report["textures"]["map.png"]["after"]["rim_nonblack_pct"] == 100
    folder = out / "M"
    with Image.open(folder / "icon.png") as icon:
        assert icon.size == (512, 512)
    assert list(folder.glob("*.vtube.json")) == [folder / "M.vtube.json"]
    assert (folder / "M.vtube.json").read_bytes() == (out / "_presets/M.mouse.vtube.json").read_bytes()
    with ZipFile(report["zip_path"]) as bundle:
        assert bundle.testzip() is None and report["zip_crc_ok"]
        assert set(bundle.namelist()) == {
            "_presets/M.mouse.vtube.json", "_presets/M.face.vtube.json", "M/M.vtube.json",
            "M/icon.png", "M/map.png", "M/model.moc3", "M/model.model3.json", "M/model.cdi3.json",
            "M/a.exp3.json", "M/model.physics3.json", "M/pose.json", "M/user.json",
            "M/idle.motion3.json", "M/sounds/a.wav",
        }
    with pytest.raises(ValueError, match="already exists"):
        package_vts_bundle(source, out)
    assert before == {p: p.read_bytes() for p in source.rglob("*") if p.is_file()}


@pytest.mark.parametrize("case", ["secret", "traversal", "missing", "name", "source", "invalid"])
def test_reject(source, tmp_path, case):
    out = tmp_path / "out"
    if case == "secret":
        write(source / "x.report.json", ["sk-" + "Q" * 20])
    if case == "traversal":
        entry = source / "model.model3.json"
        entry.write_text(entry.read_text().replace("sounds/a.wav", "../a.wav"))
        (tmp_path / "a.wav").write_bytes(b"audio")
    if case == "missing":
        (source / "map.png").unlink()
    if case == "invalid":
        (source / "model.moc3").write_bytes(binary(**{"46": [1]}))
    with pytest.raises(ValueError) as exc:
        package_vts_bundle(source, source / "out" if case == "source" else out,
                           model_name="../escape" if case == "name" else None)
    if case == "secret":
        assert "secret" in str(exc.value) and "QQQQ" not in str(exc.value)
    assert not out.exists() and not (source / "out").exists()


def test_cli(source, tmp_path, capsys):
    out = tmp_path / "out"
    argv = ["package-vts", "--moc-dir", str(source), "--out", str(out), "--name", "Test",
            "--mode", "face", "--reference", str(source / "map.png"), "--pack-zip", "--no-bleed"]
    assert main(argv) == 0
    summary = json.loads(capsys.readouterr().out)
    assert summary["mode"] == "face" and "color-bleed" in str(summary["warnings"])
    assert (out / "Test/map.png").read_bytes() == (source / "map.png").read_bytes()
    with ZipFile(summary["zip_path"]) as bundle:
        assert bundle.testzip() is None and "Test/icon.png" in bundle.namelist()
    assert main(argv) == 1 and "already exists" in capsys.readouterr().err
    assert main(argv + ["--mode", "bad"]) == 1


def test_nested_moc_and_root_scan(source, tmp_path):
    entry = source / "model.model3.json"
    (source / "data").mkdir()
    (source / "model.moc3").rename(source / "data/rig.moc3")
    entry.write_text(entry.read_text().replace("model.moc3", "data/rig.moc3"))
    write(source / "x.report.json", ["ghp_" + "Z" * 20])
    with pytest.raises(ValueError, match="secret"):
        package_vts_bundle(source, tmp_path / "out")
    write(source / "x.report.json", {})
    report = package_vts_bundle(source, tmp_path / "out", bleed_textures=False)
    assert "model/data/rig.moc3" in report["files"]
    assert "color-bleed" in str(report["warnings"])


def test_crc_failure_leaves_no_package(source, tmp_path, monkeypatch):
    out = tmp_path / "out"
    monkeypatch.setattr(ZipFile, "testzip", lambda self: "model/map.png")
    with pytest.raises(ValueError, match="CRC"):
        package_vts_bundle(source, out, pack_zip=True)
    assert not list(out.iterdir())


def test_bad_crop_leaves_no_package(source, tmp_path):
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="face_box"):
        package_vts_bundle(source, out, face_box=[10, 20, 0, 40])
    assert not list(out.iterdir())


def test_icon_without_face_keeps_opaque_edges(workspace):
    from wt_live2d.rigging.vts_packager import _icon

    source = workspace / "full.png"
    dest = workspace / "icon.png"
    for size in ((320, 640), (640, 320), (321, 321)):
        Image.new("RGBA", size, "blue").save(source)
        _icon(source, None, dest)
        with Image.open(dest) as icon:
            assert icon.size == (512, 512)
            assert icon.getchannel("A").getextrema() == (255, 255)


def test_face_box_and_cli(source, tmp_path):
    ref = source / "map.png"
    assert resolve_face_box(ref, [0, 0, 40, 40]) == (0, 0, 40, 40)
    assert resolve_face_box(tmp_path / "missing", (0, 0, 40, 40)) is None
    for box in (None, 1, [0, 1], "1234", [False, 0, 2, 2], [0., 0, 2, 2],
                [0, 0, 0, 1], [0, 0, 40, 41], [-1, 0, 2, 2]):
        assert resolve_face_box(ref, box) is None
    rig = tmp_path / "rig.json"
    write(rig, dict(regions=dict(face=[10, 12, 16, 18])))
    args = ["package-vts", "--moc-dir", str(source), "--reference", str(ref), "--rig-report", str(rig), "--out"]
    for box in ("1,2,3", "0,0,2.0,4", "0,0,41,2"):
        assert main(args + [str(tmp_path / "bad"), "--face-box", box]) == 1
    assert main(args + [str(tmp_path / "auto")]) == 0
    assert main(args + [str(tmp_path / "explicit"), "--face-box", "0,0,4,4"]) == 0
    with Image.open(tmp_path / "auto/model/icon.png") as icon:
        assert icon.getpixel((256, 256))[3] == 255
    with Image.open(tmp_path / "explicit/model/icon.png") as icon:
        assert icon.getpixel((256, 256))[3] == 0


def test_atomic_repackage(source, tmp_path, monkeypatch):
    out = tmp_path / "vts"
    package_vts_bundle_atomic_replace(source, out, model_name="old")
    report = package_vts_bundle_atomic_replace(source, out, mode="mouse", pack_zip=True)
    assert not (out / "old").exists()
    assert Path(report["model_dir"]) == out / "model"
    assert Path(report["zip_path"]).parent == out
    assert json.loads((out / "_vts_build_report.json").read_bytes()) == report
    previous = Path(report["zip_path"]).read_bytes()
    with pytest.raises(ValueError):
        package_vts_bundle_atomic_replace(source, out, mode="bad")
    rename = Path.rename

    def fail_publish(self, target):
        if self.name.startswith(".vts_stage_") and target == out:
            raise OSError("publish failed")
        return rename(self, target)

    monkeypatch.setattr(Path, "rename", fail_publish)
    with pytest.raises(OSError, match="publish failed"):
        package_vts_bundle_atomic_replace(source, out)
    assert Path(report["zip_path"]).read_bytes() == previous
    assert not list(tmp_path.glob(".vts_*"))


def test_partial_cleanup_restores_previous_tree(source, tmp_path, monkeypatch):
    import shutil

    out = tmp_path / "vts"
    package_vts_bundle_atomic_replace(source, out, model_name="Demo", pack_zip=True)
    previous = {path.relative_to(out): path.read_bytes() for path in out.rglob("*") if path.is_file()}
    remove = shutil.rmtree

    def interrupted(directory, *args, **kwargs):
        if Path(directory).name.startswith(".vts_old_"):
            (directory / "Demo_VTS_share.zip").unlink()
            remove(directory / "Demo")
            raise PermissionError("locked preset")
        return remove(directory, *args, **kwargs)

    monkeypatch.setattr(shutil, "rmtree", interrupted)
    with pytest.raises(PermissionError, match="locked preset"):
        package_vts_bundle_atomic_replace(source, out, mode="mouse")
    assert previous == {path.relative_to(out): path.read_bytes() for path in out.rglob("*") if path.is_file()}
    assert not list(tmp_path.glob(".vts_*"))


def test_rig_packages_current_export(source, tmp_path, monkeypatch):
    from types import SimpleNamespace
    from wt_live2d.orchestrator.pipeline import run_rig_stage

    rig = SimpleNamespace(exports=[ExportTargetReport(target="moc3", output_path=str(source / "model.moc3"))],
                          regions={"face": [0, 0, 4, 4]})
    monkeypatch.setattr("wt_live2d.rigging.auto_rigger.run_auto_rig", lambda *a, **kw: rig)
    (tmp_path / "model_reference.png").write_bytes((source / "map.png").read_bytes())
    out = tmp_path / "exports/vts"
    psd = tmp_path / "model.psd"
    run_rig_stage(psd, tmp_path)
    assert not out.exists()
    rig.exports[0].errors.append("failed")
    run_rig_stage(psd, tmp_path, package_vts=True)
    assert not out.exists()
    rig.exports[0].errors.clear()
    run_rig_stage(psd, tmp_path, package_vts=True, vts_mode="mouse", vts_pack_zip=True, vts_name="Demo")
    with ZipFile(out / "Demo_VTS_share.zip") as archive:
        assert archive.read("Demo/Demo.vtube.json") == archive.read("_presets/Demo.mouse.vtube.json")
    with Image.open(out / "Demo/icon.png") as icon:
        assert icon.getpixel((256, 256))[3] == 0
