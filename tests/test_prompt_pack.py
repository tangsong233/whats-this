import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest
from PIL import Image

from wt_live2d.cli import main
from wt_live2d.orchestrator.pipeline import run_refine_pipeline
from wt_live2d.splitters.nb3_splitter import build_preset_plan, generate_nine_view_sheet
from wt_live2d.splitters.prompt_pack import (
    build_nine_view_entries, import_nine_view_image, match_nine_view_key,
    build_prompt_entries, export_prompt_pack, import_layer_image, match_part_id,
)


@pytest.fixture
def drawing(workspace):
    source = workspace / "source.png"
    Image.new("RGBA", (80, 120), "red").save(source)
    plan = build_preset_plan(source)
    first = plan.layers_front_to_back[0]
    plan.layers_front_to_back = [
        first.model_copy(update=dict(id=key, role=role, crop_source=crop, blend_mode=blend))
        for key, role, crop, blend in [
            ("bang", "hair_front", "head_crop", "normal"),
            ("eye", "eye", "head_crop", "normal"),
            ("eye_l", "eye", "head_crop", "normal"),
            ("dim", "shadow", "full_body", "multiply"),
            ("lit", "highlight", "full_body", "linear_dodge"),
            ("back", "hair_back", "full_body", "normal")]]
    plan.recommended_crops.head_crop.x_norm = .5
    plan.recommended_crops.head_crop.y_norm = .25
    plan.recommended_crops.head_crop.size_norm = .5
    return source, plan, workspace


def encode(image, fmt="PNG"):
    buf = BytesIO()
    image.save(buf, fmt, **({"lossless": True} if fmt == "WEBP" else {}))
    return buf.getvalue()


def test_pack_and_cli(drawing, capsys):
    source, plan, root = drawing
    args = ["--image", str(source), "--out", str(root), "--plan", str(root / "plan.json")]
    (root / "plan.json").write_bytes(plan.model_dump_json().encode())
    assert main(["export-prompt-pack", *args, "--layers", "eye,eye_l"]) == 0
    pack = json.loads(capsys.readouterr().out)
    assert len(pack["references"]) == 5
    assert [i["id"] for i in pack["items"]] == ["eye", "eye_l"]
    assert all(i["ref_key"] == "head_crop" for i in pack["items"])
    front = root / "Flow-BANG.1.png"
    Image.new("RGB", (80, 120), "blue").save(front)
    assert main(["import-layer", *args, "--file", str(front)]) == 0
    assert json.loads(capsys.readouterr().out)["part_id"] == "bang"
    data = export_prompt_pack(*drawing, chroma_key_hex="#FF00FF")
    assert data["items"][-1]["ref_key"] == "rear_hair_ref"
    assert "#FF00FF" in data["items"][0]["prompt_chroma"]
    assert "transparent" in data["items"][0]["prompt_transparent"]
    with ZipFile(root / data["zip_path"]) as z:
        assert z.testzip() is None
        assert set(z.namelist()) == {"README.txt", "prompts.md", "prompt_pack.json",
                                     *data["references"].values()}
        assert all(name.startswith("refs/") and "\\" not in name and ".." not in name
                   for name in data["references"].values())
        assert json.loads(z.read("prompt_pack.json")) == data
        assert b"back.png" in z.read("prompts.md")
        assert Image.open(BytesIO(z.read("refs/head_crop.png"))).size == (60, 60)
        assert Image.open(BytesIO(z.read("refs/rear_hair_ref.png"))).getpixel((40, 60)) == (255, 0, 255, 255)
    for ids in ([], ["wrong"]):
        with pytest.raises(ValueError):
            export_prompt_pack(*drawing, layer_ids=ids)


def test_crop_refine_and_report(drawing):
    source, plan, root = drawing
    assert build_prompt_entries(plan, 80, 120)[0]["box"] == [10, 0, 60]
    image = Image.new("RGB", (120, 120), "#00FF00")
    image.paste("red", (20, 40, 80, 80))
    info = import_layer_image(encode(image), *drawing, filename="out.eye_L-2.png")
    assert (info["placement"], info["matte_applied"]) == ("crop", "chroma")
    pixels = np.array(Image.open(root / info["layer_path"]))
    assert pixels.shape == (120, 80, 4)
    assert pixels[30, 25, 3] == 255 and pixels[30, 15, 3] == pixels[65, 30, 3] == 0
    assert json.loads(Path(info["manifest_path"]).read_bytes())["reference_image"] == str(source.resolve())
    result = run_refine_pipeline(info["manifest_path"], root)
    assert len(result.layers) == 1 and Path(result.psd_path).is_file()
    report = root / "split_report.json"
    old = json.loads(report.read_bytes())
    assert old["backend"] == "manual"
    old.update(backend="nb3", failed_layers={"bang": "retry", "dim": "error"})
    report.write_bytes(json.dumps(old).encode())
    image = Image.new("RGBA", (80, 120))
    image.putpixel((1, 111), (50, 20, 60, 128))
    for _ in range(2):
        info = import_layer_image(encode(image), *drawing, part_id="bang")
    assert info["ready_count"] == 2 and info["total_count"] == 6
    assert (info["placement"], info["matte_applied"]) == ("canvas", "alpha")
    assert Image.open(root / info["layer_path"]).getpixel((1, 111))[3] == 128
    new = json.loads(report.read_bytes())
    assert new["backend"] == "nb3" and new["generated_layers"] == ["eye_l", "bang"]
    assert new["failed_layers"] == {"dim": "error"}


@pytest.mark.parametrize("key,bg,fg", [("dim", "white", "black"), ("lit", "black", "white")])
def test_special_blends(drawing, key, bg, fg):
    image = Image.new("RGB", (80, 120), bg)
    image.paste(fg, (10, 10, 40, 40))
    info = import_layer_image(encode(image), *drawing, part_id=key, placement="crop")
    assert info["placement"] == "canvas"
    out = Image.open(drawing[2] / info["layer_path"])
    assert out.getpixel((0, 0))[3] == 0 and out.getpixel((20, 20))[3] == 255
    image = Image.new("RGBA", (80, 120), (25, 30, 35, 80))
    for mode in ("alpha", "raw"):
        info = import_layer_image(encode(image), *drawing, part_id=key, matte_mode=mode)
        assert info["matte_applied"] == mode
        assert Image.open(drawing[2] / info["layer_path"]).getpixel((0, 0))[3] == 80


def test_invalid_import_and_matching(drawing):
    _, plan, root = drawing
    assert match_part_id("eye_L.PNG", plan) == "eye_l"
    assert match_part_id("Flow_eye_l-1.PNG", plan) == "eye_l"
    for filename in ("eye-dim.png", "something.png", "eyes.png", ""):
        with pytest.raises(ValueError):
            match_part_id(filename, plan)
    for options in (dict(part_id="missing"), dict(placement="tile"), dict(matte_mode="other"),
                    dict(chroma_key_hex="#FFFFFF"), {}):
        with pytest.raises(ValueError):
            import_layer_image(b"invalid", *drawing, filename="eye.png", **options)
    with pytest.raises(ValueError):
        import_layer_image(encode(Image.new("RGB", (1, 1)), "BMP"), *drawing, part_id="eye")
    assert not (root / "layers").exists()


@pytest.mark.parametrize("fmt", ["JPEG", "WEBP"])
def test_non_square_canvas_and_overlay(drawing, fmt):
    _, plan, root = drawing
    plan.layers_front_to_back[0].blend_mode = "overlay"
    image = Image.new("RGB", (40, 60), "#FF00FF")
    image.paste("blue", (10, 10, 30, 40))
    info = import_layer_image(encode(image, fmt), *drawing, part_id="bang", chroma_key_hex="#FF00FF")
    assert (info["placement"], info["matte_applied"]) == ("canvas", "chroma")
    pixels = np.array(Image.open(root / info["layer_path"]))
    assert pixels[0, 0, 3] < 10 and pixels[50, 40, 3] == 255


def test_pixel_limit_and_corruption(drawing):
    from zlib import crc32

    # Patch the PNG header and its checksum without allocating a large raster.
    data = bytearray(encode(Image.new("RGB", (1, 1))))
    data[16:24] = (8001).to_bytes(4, "big") + (8000).to_bytes(4, "big")
    data[29:33] = crc32(data[12:29]).to_bytes(4, "big")
    with pytest.raises(ValueError, match="64 million"):
        import_layer_image(bytes(data), *drawing, part_id="bang")
    broken = encode(Image.new("RGB", (20, 20)))[:-16]
    with pytest.raises(ValueError):
        import_layer_image(broken, *drawing, part_id="bang")
    assert not (drawing[2] / "layers").exists()


def test_preset_rear_reference_uses_head_crop(drawing):
    source, _, root = drawing
    plan = build_preset_plan(source)
    import_layer_image(source.read_bytes(), source, plan, root, part_id="001_hat", matte_mode="raw")
    data = export_prompt_pack(source, plan, root, layer_ids=["057_hair_back"])
    rear = data["items"][0]
    assert rear["ref_key"] == "rear_hair_ref"
    with Image.open(root / "prompt_pack" / data["references"][rear["ref_key"]]) as image:
        assert image.size == (rear["box"][2],) * 2
        assert image.getpixel((image.width // 2, image.height // 2)) == (0, 255, 0, 255)


def test_nine_prompt_pack(drawing):
    source, plan, root = drawing
    entries = build_nine_view_entries(plan, 80, 120)
    assert [i["key"] for i in entries] == "l r u d ul ur dl dr".split()
    assert entries[0]["parents"] == ["c"] and entries[4]["parents"] == ["c", "l", "u"]

    class Recorder:
        calls = []

        def generate_image(self, model, prompt, refs, **options):
            self.calls.append((prompt, refs, options["image_size"]))
            return encode(Image.new("RGB", (60, 60), (len(self.calls), 0, 0)))

    client = Recorder()
    report = generate_nine_view_sheet(client, source, plan.recommended_crops, root / "auto",
                                      chroma_key_hex=plan.chroma_key_hex, cell_size=64)
    for item, (prompt, refs, size) in zip(entries, client.calls, strict=True):
        assert item["prompt"] == prompt and item["recommended_size"] == size
        assert refs == [Path(report.views[key]).read_bytes() for key in item["parents"]]
    assert all(i["aspect_ratio"] == "1:1" and i["recommended_size"] and i["ref_key"] == "head_crop"
               and "refs/head_crop.png" in i["notes"] for i in entries)
    data = export_prompt_pack(source, plan, root, layer_ids=["bang"])
    assert data["nine_view"] == dict(angle_x=30, angle_y=20, ref_key="head_crop", items=entries)
    with ZipFile(root / data["zip_path"]) as z:
        md = z.read("prompts.md").decode()
        assert "## 九向头部参考（3×3）" in md
        assert json.loads(z.read("prompt_pack.json"))["nine_view"] == data["nine_view"]
        for item in entries:
            assert item["prompt"].strip() in md and item["expected_filename"] in md


def test_nine_filenames():
    for name, key in [("nine_view_sheet.PNG", "sheet"), ("nine_sheet.png", "sheet"), ("sheet.jpg", "sheet"),
                      ("flow3X3.png", "sheet"), ("UL.png", "ul"), ("flow-nine_DR-2.jpg", "dr"), ("c.webp", "c")]:
        assert match_nine_view_key(name) == key
    for name in ("", "girl.png", "nine_ul-r.png", "u-d.png", "nine_ul2.png"):
        with pytest.raises(ValueError):
            match_nine_view_key(name)


def test_nine_progress(drawing):
    from wt_live2d.schema.split import SplitRunReport

    source, plan, root = drawing
    raw = encode(Image.new("RGB", (30, 50), "blue"))
    for options in (dict(view_key="../x"), dict(view_key="l", cell_size=63), dict(filename="unknown.png")):
        with pytest.raises(ValueError):
            import_nine_view_image(raw, *drawing, **options)
    with pytest.raises(ValueError):
        import_nine_view_image(b"bad", *drawing, view_key="l")
    assert not (root / "nine_view").exists()
    report = root / "split_report.json"
    for index, key in enumerate("l r u d ul ur dl dr".split(), 1):
        result = import_nine_view_image(raw, *drawing, filename=f"nine_{key}.png", cell_size=64)
        assert result["complete"] == (index == 8)
        assert len(result["missing_views"]) == 8 - index
        assert result["saved_path"] == f"nine_view/{key}.png"
        state = SplitRunReport.model_validate_json(report.read_bytes())
        assert state.backend == "manual" and list(state.nine_view.views) == result["completed_views"]
        if index == 1:
            with Image.open(root / result["sheet_path"]) as sheet:
                assert sheet.size == (192, 192)
                assert sheet.getpixel((32, 96)) == (0, 0, 255, 255)
                assert sheet.getpixel((96, 96))[3] == 255 and sheet.getpixel((160, 96))[3] == 0
            state.generated_layers = ["bang"]
            state.skipped_cached_layers = ["eye"]
            state.failed_layers = {"dim": "error"}
            report.write_bytes(state.model_dump_json().encode())
    assert state.generated_layers == ["bang"] and state.skipped_cached_layers == ["eye"]
    assert state.failed_layers == {"dim": "error"} and len(state.nine_view.views) == 9


def test_nine_sheet_cli(drawing, capsys):
    source, plan, root = drawing
    file = root / "custom.webp"
    file.write_bytes(encode(Image.new("RGBA", (93, 96), (1, 2, 3, 70)), "WEBP"))
    (root / "plan.json").write_bytes(plan.model_dump_json().encode())
    assert main(["import-nine-view", "--image", str(source), "--out", str(root), "--plan", str(root / "plan.json"),
                 "--file", str(file), "--view", "sheet"]) == 0
    result = json.loads(capsys.readouterr().out)
    assert result["complete"] and result["completed_views"] == ["c"] and len(result["missing_views"]) == 8
    assert result["saved_path"] == result["sheet_path"] == "nine_view/nine_view_sheet.png"
    with Image.open(root / result["sheet_path"]) as sheet:
        assert sheet.size == (93, 96) and sheet.mode == "RGBA" and sheet.getpixel((0, 0))[3] == 70
    nine = json.loads((root / "split_report.json").read_bytes())["nine_view"]
    assert Path(nine["center_path"]).is_file() and Path(nine["sheet_path"]) == root / result["sheet_path"]
