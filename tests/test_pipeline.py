import json
import subprocess
import sys

import numpy as np
from PIL import Image
from psd_tools import PSDImage
from psd_tools.constants import BlendMode, SectionDivider, Tag

from wt_live2d.schema.project import PostprocessReport


def cli(scene, *args):
    return subprocess.run([sys.executable, "-m", "wt_live2d.cli", *args, "--manifest", scene],
                          capture_output=True, text=True)


def test_refine(scene, workspace):
    out = workspace / "result"
    proc = cli(scene, "refine", "--out", out)
    assert proc.returncode == 0, proc.stderr
    assert {p.name for p in out.iterdir()} == {
        "model.psd", "postprocess_report.json", "heatmap_before.png", "heatmap_after.png"}
    report = PostprocessReport.model_validate_json((out / "postprocess_report.json").read_bytes())
    assert report.mae_after < report.mae_before
    assert report.mae_after < 0.7624  # Previous result with double shading.
    print(proc.stdout)
    rows = {row.id: row for row in report.layers}
    bangs = rows["bangs"]
    assert bangs.aligned and (bangs.dx, bangs.dy) == (-2, 1)
    assert bangs.restored_pixels > 1500
    assert report.edge_removed_pixels["bangs"] == 9
    assert rows["face"].occluded_protected_pixels > 1000
    for key, reason in (("smile", "expression_alt"), ("shadow", "multiply")):
        assert rows[key].skipped_reason == reason and not rows[key].restored_pixels

    psd = PSDImage.open(report.psd_path)
    assert psd.size == (112, 96)
    assert [l.name for l in psd] == ["後ろ髪", "Head", "影"]
    head = psd[1]
    for group in (head, head[1]):
        divider = group.tagged_blocks.get_data(Tag.SECTION_DIVIDER_SETTING)
        assert divider.kind == SectionDivider.OPEN_FOLDER
    assert [l.name for l in head] == ["脸", "Eyes", "刘海"]
    assert [l.name for l in head[1]] == ["左目", "오른눈", "笑眼"]
    assert not head[1][2].visible and head[1][1].visible
    assert head[1][0].bbox == (29, 42, 43, 55)
    assert psd[2].blend_mode == BlendMode.MULTIPLY and psd[2].opacity == 128

    def pixels(layer):
        canvas = Image.new("RGBA", psd.size)
        canvas.paste(layer.topil(), layer.offset)
        return np.array(canvas)

    def original(key):
        with Image.open(workspace / (key + ".png")) as im:
            return np.array(im)

    face = pixels(head[0])
    np.testing.assert_array_equal(face[15:36, 17:95], original("face")[15:36, 17:95])
    np.testing.assert_array_equal(face[61:73, 24:41], original("face")[61:73, 24:41])
    np.testing.assert_array_equal(face[..., 3], original("face")[..., 3])
    assert face[75, 49:65, 0].min() > 210
    for x in (29, 69):
        assert face[42:55, x:x+14, 0].min() > 205
    np.testing.assert_array_equal(pixels(head[1][2]), original("smile"))
    np.testing.assert_array_equal(pixels(psd[2]), original("shadow"))
    ref = original("ref")
    np.testing.assert_array_equal(pixels(head[2])[9:35, 18:94], ref[9:35, 18:94])
    preview = np.array(psd.topil().convert("RGBA"))
    np.testing.assert_array_equal(preview[9:35, 18:94], ref[9:35, 18:94])
    np.testing.assert_array_equal(preview[82, 45], ref[82, 45])
    np.testing.assert_array_equal(face[82, 60], [220, 170, 150, 255])
    np.testing.assert_array_equal(preview[82, 60], ref[82, 60])
    with Image.open(report.heatmap_after_path) as heat:
        assert heat.size == psd.size and heat.mode == "RGB"
        assert heat.getpixel((17, 8)) == (60, 60, 60)


def test_cli_flags_and_errors(scene, workspace):
    out = workspace / "quality"
    assert cli(scene, "validate-manifest").returncode == 0
    proc = cli(scene, "refine", "--out", out, "--no-psd", "--no-face-clean",
               "--no-edge-refine", "--max-shift", "0")
    assert proc.returncode == 0, proc.stderr
    report = json.loads((out / "postprocess_report.json").read_bytes())
    assert report["psd_path"] is None and not (out / "model.psd").exists()
    assert report["edge_removed_pixels"] == report["face_clean_stats"] == {}
    assert not any(l["aligned"] for l in report["layers"])
    scene.write_text("{}", encoding="utf-8")
    for args in [("validate-manifest",), ("refine", "--out", out)]:
        proc = cli(scene, *args)
        assert proc.returncode != 0 and "invalid manifest" in proc.stderr and "layers" in proc.stderr
