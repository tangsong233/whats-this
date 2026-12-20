from io import BytesIO
import json
from pathlib import Path
import sys
from zipfile import ZipFile

from PIL import Image, ImageDraw
from psd_tools import PSDImage
from psd_tools.constants import BlendMode
import pytest

from wt_live2d.cli import main
from wt_live2d.orchestrator.pipeline import read_manifest, run_refine_pipeline, run_split_stage
from wt_live2d.splitters.grid_pack import (
    build_grid_sheets, export_grid_pack, import_grid_sheet_image, match_grid_sheet_id, select_grid_parts,
)
from wt_live2d.splitters.nb3_splitter import build_preset_plan
from wt_live2d.splitters.prompt_pack import import_layer_image
from wt_live2d.splitters.seethrough_adapter import _role, run_seethrough_split, unpack_seethrough_psd


@pytest.fixture
def project(scene, workspace):
    source = workspace / "ref.png"
    return source, build_preset_plan(source), workspace / "out"


@pytest.mark.parametrize("preset,limit,count", [("core_face", 5, 24), ("essential", 6, 24), ("full", 14, 59)])
def test_pack(project, preset, limit, count):
    source, plan, root = project
    pack = export_grid_pack(source, plan, root, preset=preset)
    sheets = pack["sheets"]
    parts = {p.id: p for p in select_grid_parts(plan, preset=preset)}
    assert len(parts) == count
    assert len({s["sheet_id"] for s in sheets}) == len(sheets) <= limit
    assert sorted(c["id"] for s in sheets for c in s["cells"]) == sorted(parts)
    for s in sheets:
        capacity = {"face_zoom": 9, "full_body": 4}.get(s["ref_key"], 6)
        assert len(s["cells"]) <= s["rows"] * s["cols"] <= capacity
        for i, c in enumerate(s["cells"]):
            p = parts[c["id"]]
            assert (p.crop_source, p.blend_mode) == (s["ref_key"], s["blend_mode"])
            assert (c["row"], c["col"]) == divmod(i, s["cols"])
            assert f"Row {c['row']+1}, Col {c['col']+1} [{p.id}]: {p.part_task}" in s["prompt"]
            assert p.inpaint_instruction in s["prompt"]
        if len(s["cells"]) < s["rows"] * s["cols"]:
            assert "Leave empty" in s["prompt"]
    assert pack["nine_view_sheet_prompt"]["prompt"].count("Row ") == 9
    with ZipFile(root / pack["zip_path"]) as archive:
        assert set(archive.namelist()) == {"README.txt", "grid_prompts.md", "grid_pack.json",
                                          *pack["references"].values()}
        assert json.loads(archive.read("grid_pack.json")) == pack


def test_selection_and_matching(project):
    source, plan, root = project
    for ids in ([], ["unknown"]):
        with pytest.raises(ValueError):
            select_grid_parts(plan, layer_ids=ids)
    with pytest.raises(ValueError):
        select_grid_parts(plan, preset="bad")
    assert [p.id for p in select_grid_parts(plan, layer_ids=["002_hairpins", "001_hat"])] == [
        "001_hat", "002_hairpins"]
    custom = plan.model_copy(update={"layers_front_to_back": plan.layers_front_to_back[:1]})
    assert select_grid_parts(custom, preset="essential") == custom.layers_front_to_back
    sheets = build_grid_sheets(plan, 112, 96)
    a, b = [s["sheet_id"] for s in sheets[:2]]
    assert match_grid_sheet_id(f"copy_{a.upper()} (1).png", sheets) == a
    for name in (a + "x.png", "x" + a, a + "-" + b):
        with pytest.raises(ValueError):
            match_grid_sheet_id(name, sheets)
    for args in (dict(margin_ratio=.11), dict(margin_ratio=-.01), dict(matte_mode="bad"), {}):
        with pytest.raises(ValueError):
            import_grid_sheet_image(b"bad", source, plan, root, sheet_id=a, **args)


def sprite(rows=1, cols=1, bg="#00FF00"):
    image = Image.new("RGB", (80 * cols + 1, 80 * rows + 1), bg)
    draw = ImageDraw.Draw(image)
    for i in range(rows * cols):
        r, c = divmod(i, cols)
        x, y = c * 80, r * 80
        draw.rectangle((x, y, (c+1)*image.width//cols-1, (r+1)*image.height//rows-1), outline="red")
        draw.rectangle((x+24, y+24, x+55, y+55), fill=(30 + 20*i, 40, 140))
    stream = BytesIO()
    image.save(stream, "PNG")
    return stream.getvalue()


def test_slice_and_refine(project):
    source, plan, root = project
    ids = ["009_brow_l", "010_brow_r", "011_crease_l", "032_blush", "017_eye_hl_l"]
    pack = export_grid_pack(source, plan, root, layer_ids=ids)
    for sheet in pack["sheets"]:
        bg, mode = {"normal": ("#00FF00", "chroma"), "multiply": ("#FFFFFF", "white_bg_shadow"),
                    "linear_dodge": ("#000000", "black_bg_highlight")}[sheet["blend_mode"]]
        assert bg in sheet["prompt"]
        data = sprite(sheet["rows"], sheet["cols"], bg)
        result = import_grid_sheet_image(data, source, plan, root, filename=sheet["expected_filename"])
        assert not result["hybrid_merged"]
        x, y, size = sheet["box"]
        for i, pid in enumerate(result["imported_layers"]):
            assert result["matte_applied"][pid] == mode
            with Image.open(root / "layers" / f"{pid}.png") as layer:
                assert layer.mode == "RGBA" and layer.size == (112, 96)
                center = layer.getpixel((x + size//2, y + size//2))
                assert center[3] > 0
                if mode == "chroma":
                    assert center[0] == pytest.approx(30 + 20*i, abs=2)
                left, top, right, bottom = layer.getbbox()
                assert left > x and top > y and right < x + size and bottom < y + size
    report = json.loads((root / "split_report.json").read_bytes())
    assert sorted(report["generated_layers"]) == sorted(ids)
    assert report["backend"] == "grid"
    run_refine_pipeline(root / "manifest.json", root)
    assert (root / "model.psd").is_file()


def test_cache_and_failure(project):
    source, plan, root = project
    calls = []

    class Client:
        def generate_image(self, model, prompt, refs, **opts):
            calls.append((model, prompt, refs, opts))
            return sprite(1, 2)

    def run(**kwargs):
        return run_split_stage(Client(), source, plan, root, backend="nb3-grid",
                               layer_ids=["009_brow_l", "010_brow_r"], **kwargs)

    first = run()
    assert first.generated_layers == ["009_brow_l", "010_brow_r"]
    layer = root / "layers/009_brow_l.png"
    layer.unlink()
    assert run().skipped_cached_layers == first.generated_layers
    assert layer.is_file() and len(calls) == 1
    assert calls[0][-1] == dict(aspect_ratio="2:1", image_size="2K", transparent=False)
    next((root / "grid_pack/generated").glob("*.png")).write_bytes(b"corrupt")
    run()
    run(force=True)
    assert len(calls) == 3
    with pytest.raises(RuntimeError, match="grid split failed"):
        run_split_stage(None, source, plan, root, backend="nb3-grid", strict_fail=True)
    assert json.loads((root / "split_report.json").read_bytes())["failed_layers"]


@pytest.mark.parametrize("method", ["grid", "single", "fine_first"])
def test_hybrid(project, scene, method):
    source, plan, root = project
    run_refine_pipeline(scene, source.parent)
    psd = source.with_name("model.psd")
    original = unpack_seethrough_psd(psd, source, source.parent / "original")
    assert original.backend == "seethrough"
    large = source.with_name("large.png")
    with Image.open(source) as image:
        image.resize((224, 192)).save(large)
    with pytest.raises(ValueError, match="dimensions differ"):
        unpack_seethrough_psd(psd, large, root, plan, allow_proportional_rescale=False)
    if method == "fine_first":
        import_layer_image(sprite(), large, plan, root, part_id="009_brow_l")
    report = unpack_seethrough_psd(psd, large, root, plan)
    assert (root / "seethrough_layers").is_dir()
    base = read_manifest(root / "seethrough_manifest.json")
    assert (base.canvas_width, base.canvas_height) == (224, 192)
    for a, b in zip(read_manifest(original.manifest_path).layers, base.layers, strict=True):
        assert (b.left, b.top) == (2*a.left, 2*a.top)
        with Image.open(Path(original.manifest_path).parent / a.image_path) as before, \
                Image.open(root / b.image_path) as after:
            assert after.size == (2*before.width, 2*before.height)
    if method == "grid":
        s = export_grid_pack(large, plan, root, layer_ids=["009_brow_l"])["sheets"][0]
        assert import_grid_sheet_image(sprite(), large, plan, root, sheet_id=s["sheet_id"])["hybrid_merged"]
    elif method == "single":
        assert import_layer_image(sprite(), large, plan, root, part_id="009_brow_l")["hybrid_merged"]
    else:
        assert report.backend == "hybrid"
    assert json.loads((root / "split_report.json").read_bytes())["backend"] == "hybrid"
    layers = read_manifest(report.manifest_path).layers
    assert [s.id for s in layers if s.role == "eye"] == ["009_brow_l"]
    assert any("seethrough_layers" in s.image_path for s in layers)
    assert all((root / s.image_path).resolve().is_relative_to(root.resolve()) for s in layers)
    run_refine_pipeline(report.manifest_path, root)
    assert (root / "model.psd").exists()
    Image.new("RGB", (128, 192)).save(large)
    with pytest.raises(ValueError, match="dimensions differ"):
        unpack_seethrough_psd(psd, large, root)


def test_cli_and_upstream(project, scene, monkeypatch):
    source, plan, root = project
    run_refine_pipeline(scene, source.parent)
    psd = source.with_name("model.psd")
    path = source.with_name("plan.json")
    path.write_bytes(plan.model_dump_json().encode())
    common = ["--image", str(source), "--out", str(root)]
    assert main(["unpack-seethrough-psd", *common, "--psd", str(psd)]) == 0
    common.extend(["--plan", str(path)])
    assert main(["export-grid-pack", *common, "--layers", "009_brow_l"]) == 0
    meta = json.loads((root / "grid_pack/grid_pack.json").read_bytes())
    file = root / meta["sheets"][0]["expected_filename"]
    file.write_bytes(sprite())
    assert main(["import-grid", *common, "--file", str(file)]) == 0
    assert (root / "fine_manifest.json").exists()
    script = source.parent / "inference/scripts/inference_psd.py"
    script.parent.mkdir(parents=True)
    (source.parent / ".hf_cache").mkdir()
    monkeypatch.delenv("HF_HOME", raising=False)
    monkeypatch.delenv("SEETHROUGH_ARGS", raising=False)
    script.write_bytes(b"""import sys, shutil, pathlib, os
assert sys.argv[1] == '--srcp' and sys.argv[3] == '--save_dir'
assert sys.argv[5:] == ['--resolution','1024','--save_to_psd','--tblr_split',
                        '--group_offload','--disable_progressbar']
assert pathlib.Path(os.environ['HF_HOME']) == pathlib.Path.cwd() / '.hf_cache'
shutil.copyfile('model.psd', pathlib.Path(sys.argv[4]) / 'demo.psd')
(pathlib.Path(sys.argv[4]) / 'demo_depth.psd').write_bytes(b'depth')
""")
    report = run_seethrough_split(source, plan, root, python_exe=sys.executable, repo_dir=source.parent)
    assert report.backend == "hybrid"
    assert (root / "seethrough_raw.psd").read_bytes() == psd.read_bytes()
    assert not list(root.glob(".wt-*"))


@pytest.mark.parametrize("count", [0, 1, 2])
def test_upstream_rejects_invalid_output(project, monkeypatch, count):
    source, plan, root = project
    PSDImage.new("RGB", (12, 20)).save(source.with_suffix(".psd"))
    script = source.parent / "inference/scripts/inference_psd.py"
    script.parent.mkdir(parents=True)
    script.write_bytes(b"""import pathlib, shutil, sys
# --srcp --save_dir
assert len(sys.argv) == 3
out = pathlib.Path(sys.argv[1])
(out / 'demo_depth.psd').touch()
for i in range(int(sys.argv[2])):
    shutil.copyfile('ref.psd', out / f'{i}.psd')
""")
    monkeypatch.setenv("SEETHROUGH_ARGS", '["{out_dir}", "0"]')
    args = ["{out_dir}", str(count)] if count else None
    if count == 1:
        error = pytest.raises(ValueError, match="dimensions differ")
    else:
        error = pytest.raises(RuntimeError, match=rf"found {count}.*Check SEETHROUGH_ARGS")
    with error:
        run_seethrough_split(source, plan, root, python_exe=sys.executable,
                             repo_dir=source.parent, extra_args=args)
    assert not (root / "seethrough_raw.psd").exists()
    assert not list(root.glob(".wt-*"))


@pytest.mark.parametrize("size,side,position,extent", [
    ((96, 128), 64, (10, 40), (18, 14)),
    ((128, 95), 128, (13, 4), (9, 7)),
    ((100, 105), 100, (13, 21), (9, 7)),  # Exactly 5% uses proportional rescaling.
])
def test_square_canvas(project, size, side, position, extent):
    source, plan, root = project
    Image.new("RGB", size, "white").save(source)
    path = source.with_suffix(".psd")
    psd = PSDImage.new("RGB", (side, side))
    for name in ("irides-l", "eyewear"):
        psd.create_pixel_layer(Image.new("RGBA", (9, 7), "red"), name=name, left=13, top=20)
    psd.save(path)
    with pytest.raises(ValueError, match="dimensions differ"):
        unpack_seethrough_psd(path, source, root, allow_proportional_rescale=False)
    report = unpack_seethrough_psd(path, source, root, plan)
    manifest = read_manifest(report.manifest_path)
    assert (manifest.canvas_width, manifest.canvas_height) == size
    assert len(manifest.layers) == 2
    for layer in manifest.layers:
        assert (layer.left, layer.top) == position
        with Image.open(root / layer.image_path) as pixels:
            assert pixels.size == extent
    if size == (96, 128):
        assert import_layer_image(sprite(), source, plan, root, part_id="009_brow_l")["hybrid_merged"]
        layers = read_manifest(report.manifest_path).layers
        assert {s.id: s.role for s in layers} == {"009_brow_l": "eye", "eyewear": "accessory"}
        run_refine_pipeline(report.manifest_path, root)
        assert PSDImage.open(root / "model.psd").size == size


@pytest.mark.parametrize("role,names", [
    ("accessory", "eyewear headwear earwear neckwear objects"),
    ("eye", "iris irides irides-l irides-r eyewhite-l eyewhite-r eyelash-l eyelash-r "
            "eyebrow-l eyebrow-r eyer eyel browr browl eyes"),
    ("hair_front", "hairf front_hair"),
    ("hair_back", "hairb back_hair"),
    ("mouth", "mouth lip"),
    ("face", "face"),
    ("body", "body torso neck topwear bottomwear legwear footwear handwear handwear-l"),
])
def test_upstream_roles(role, names):
    for token in names.split():
        name = token.replace("_", " ")
        assert _role(name) == role, name


@pytest.mark.parametrize("kind", ["empty", "mixed", "missing_pixels", "unsupported_mode"])
def test_upstream_pixel_layers(project, monkeypatch, kind):
    source, plan, root = project
    with Image.open(source) as image:
        psd = PSDImage.new("RGB", image.size)
    pixels = Image.new("RGBA", (4, 4), "blue")
    layer = psd.create_pixel_layer(pixels, name="test")
    if kind == "unsupported_mode":
        layer.blend_mode = BlendMode.DARKEN
    else:
        monkeypatch.setattr(layer, "topil", lambda: None)
        if kind in ("empty", "mixed"):
            monkeypatch.setattr(type(layer), "width", property(lambda s: 0 if s is layer else 4))
            monkeypatch.setattr(type(layer), "height", property(lambda s: 0 if s is layer else 4))
    monkeypatch.setattr(PSDImage, "open", lambda path: psd)
    if kind == "mixed":
        psd.create_pixel_layer(pixels, name="face")
        assert unpack_seethrough_psd("test.psd", source, root, plan).generated_layers == ["face"]
    else:
        message = "no valid pixel layers" if kind == "empty" else "Unsupported PSD layer: test"
        with pytest.raises(RuntimeError, match=message):
            unpack_seethrough_psd("test.psd", source, root, plan)


def test_full_body_edges_and_report(project):
    source, plan, root = project
    part = "058_back_acc"
    sheet = build_grid_sheets(plan, 112, 96, layer_ids=[part])[0]
    assert sheet["box"] is None
    root.mkdir()
    report = root / "split_report.json"
    report.write_bytes(json.dumps(dict(backend="manual", generated_layers=[part],
                                       failed_layers={part: "old", "other": "pending"})).encode())
    image = Image.new("RGBA", (112, 96), (9, 8, 7, 100))
    image.putpixel((111, 95), (100, 30, 80, 255))
    buf = BytesIO()
    image.save(buf, "PNG")
    result = import_grid_sheet_image(buf.getvalue(), source, plan, root, layer_ids=[part],
                                     filename=sheet["expected_filename"], matte_mode="raw", margin_ratio=0)
    with Image.open(root / "layers" / f"{part}.png") as output:
        assert output.tobytes() == image.tobytes()
    assert result["ready_count"] == 1
    status = json.loads(report.read_bytes())
    assert status["generated_layers"] == [part] and status["failed_layers"] == {"other": "pending"}
    assert status["backend"] == "manual"


def test_cli_grid_api(project, monkeypatch):
    source, plan, root = project
    path = source.with_name("plan.json")
    path.write_bytes(plan.model_dump_json().encode())
    calls = []

    class Client:
        def generate_image(self, model, prompt, refs, **opts):
            calls.append(prompt)
            return sprite(3, 3, next(bg for bg in ("#00FF00", "#000000", "#FFFFFF") if bg in prompt))

    monkeypatch.setattr("wt_live2d.splitters.gemini_client.GoogleGenAIAdapter", Client)
    assert main(["split", "--backend", "nb3-grid", "--grid-preset", "essential", "--image", str(source),
                 "--plan", str(path), "--out", str(root)]) == 0
    assert len(calls) == 6
    assert {s.id for s in read_manifest(root / "manifest.json").layers} == {
        p.id for p in select_grid_parts(plan, preset="essential")}


def test_hybrid_rejects_external_layer(project, scene):
    source, plan, root = project
    run_refine_pipeline(scene, source.parent)
    unpack_seethrough_psd(source.with_name("model.psd"), source, root)
    path = root / "seethrough_manifest.json"
    data = json.loads(path.read_bytes())
    data["layers"][0]["image_path"] = "../ref.png"
    path.write_bytes(json.dumps(data).encode())
    with pytest.raises(ValueError, match="outside project"):
        import_layer_image(sprite(), source, plan, root, part_id="009_brow_l")


def _square_parts(tmp_path, reference, size=(40, 80)):
    source = tmp_path / "ref.png"
    reference.save(source)
    path = tmp_path / "parts.psd"
    psd = PSDImage.new("RGB", (160, 160))
    for i in range(2):
        tile = Image.new("RGBA", (size[0], size[1] // 2), "navy")
        psd.create_pixel_layer(tile, name=f"piece{i}", left=60, top=40+i*tile.height)
    hidden = psd.create_pixel_layer(Image.new("RGBA", (160, 160), "red"), name="hidden")
    hidden.visible = False
    psd.save(path)
    out = tmp_path / "out"
    report = unpack_seethrough_psd(path, source, out)
    result = Image.new("L", reference.size)
    for spec in read_manifest(report.manifest_path).layers:
        if spec.visible:
            with Image.open(out / spec.image_path) as tile:
                result.paste(tile.getchannel("A"), (spec.left, spec.top))
    return result


@pytest.mark.parametrize("background", ["white", None])
def test_square_margin_alignment(tmp_path, background):
    import numpy as np

    ref = Image.new("RGBA", (240, 320), background)
    box = (32, 45, 142, 265)
    ref.paste("navy", box)
    result = _square_parts(tmp_path, ref)
    assert max(abs(a-b) for a, b in zip(result.getbbox(), box)) <= 3
    expected = np.zeros((320, 240), bool)
    expected[45:265, 32:142] = True
    default = np.zeros_like(expected)
    default[80:240, 80:160] = True

    def iou(mask):
        return (mask & expected).sum() / (mask | expected).sum()

    score = iou(np.asarray(result) >= 16)
    assert score > .95 and score > iou(default) + .4


@pytest.mark.parametrize("box", [
    (80, 80, 160, 240), (82, 81, 162, 241),  # already aligned / high IoU
    None, (10, 20, 20, 40), (0, 0, 239, 319), (10, 10, 130, 170),
])
def test_square_alignment_guards(tmp_path, box):
    ref = Image.new("RGBA", (240, 320))
    if box:
        ref.paste("navy", box)
    # Keep the near-full case aspect-compatible so only the area guard rejects it.
    size = (60, 80) if box == (0, 0, 239, 319) else (40, 80)
    result = _square_parts(tmp_path, ref, size)
    default = Image.new("L", ref.size)
    default.paste(255, (80, 80, 80 + size[0]*2, 240))
    assert result.tobytes() == default.tobytes()


@pytest.mark.parametrize("case", ["empty", "low_overlap", "small_gain"])
def test_square_rejects_unreliable_fit(case):
    import numpy as np
    from wt_live2d.splitters.seethrough_adapter import _align_square

    alpha = Image.new("L", (200, 200))
    if case != "empty":
        alpha.paste(255, (60, 50, 140, 150))
    target = np.zeros((200, 160), np.uint8)
    target[50:150, 40:120] = 1
    if case == "low_overlap":
        target[55:145, 45:115] = 0
    elif case == "small_gain":
        # An offset correction cannot recover the missing interior.
        target[80:120, 65:95] = 0
        target = np.roll(target, 1, axis=1)
    default = (1., 1., 20, 0)
    assert _align_square(alpha, target, (160, 200), default) == default
