"""Read the public runtime metadata directly from Cubism MOC3 section arrays."""

import math
import struct
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


_COUNTS = (
    "parts deformers warp_deformers rotation_deformers art_meshes parameters "
    "part_keyforms warp_keyforms rot_keyforms art_mesh_keyforms keyform_positions "
    "param_index_tables keyform_bindings keys draw_order_groups uvs vertex_indices"
).split()
TABLE_END = 64 + 54 * 4


def parse_moc3(source: bytes | bytearray | Path | str) -> dict:
    data = source if isinstance(source, (bytes, bytearray)) else Path(source).read_bytes()
    size = len(data)
    version = data[4] if size > 4 else None
    endian = data[5] if size > 5 else None
    errors = []
    result = dict(version=version, endian=endian, size_bytes=size,
                  is_placeholder=data == b"MOC3" + bytes(60), data_base=None,
                  counts={}, canvas={}, part_ids=[], deformer_ids=[], art_mesh_ids=[],
                  parameter_ids=[], parameters=[], art_meshes=[], errors=errors, warnings=[])
    if result["is_placeholder"]:
        return result
    if data[:4] != b"MOC3":
        errors.append("Invalid moc3 magic")
    if version not in range(1, 7):
        errors.append(f"Unexpected moc3 version byte: {version}")
    if endian not in (0, 1):
        errors.append("Invalid moc3 endian flag")
    if size < TABLE_END:
        errors.append("Truncated moc3 header or section table")
    if errors:
        return result

    order = "<" if endian == 0 else ">"
    offsets = struct.unpack_from(order + "54I", data, 64)
    base = result["data_base"] = offsets[0]
    if version == 5 and base != 1984:
        errors.append(f"Unexpected v5 data base sec[0]={base}, expected 1984 (0x7C0)")
    if not TABLE_END <= base <= size - 68:
        errors.append("CountInfo offset sec[0] out of bounds")
        return result
    counts = result["counts"] = dict(zip(_COUNTS, struct.unpack_from(order + "17I", data, base)))
    spans = [(base, base + 68, 0)]

    def section(index, count, fmt):
        record = struct.Struct(order + fmt)
        start = offsets[index]
        end = start + record.size * count
        if not count:
            return []
        if start < base or end > size:
            raise ValueError(f"moc3 section offset/length sec[{index}] out of bounds")
        for left, right, other in spans:
            if start < right and left < end:
                raise ValueError(f"Overlapping moc3 sections sec[{index}] and sec[{other}]")
        spans.append((start, end, index))
        return record.iter_unpack(memoryview(data)[start:end])

    try:
        canvas = next(section(1, 1, "5fB"))
        for name, value in zip("ppu origin_x origin_y width height flags".split(), canvas):
            if not math.isfinite(value) or (name in ("ppu", "width", "height") and value <= 0):
                errors.append(f"Invalid canvas {name}: {value}")
            result["canvas"][name] = value if math.isfinite(value) else None

        for index, kind in ((3, "part"), (11, "deformer"), (33, "art_mesh"), (50, "parameter")):
            ids = result[kind + "_ids"]
            seen = set()
            count = counts["art_meshes" if kind == "art_mesh" else kind + "s"]
            for row, (raw,) in enumerate(section(index, count, "64s")):
                name, nul, _ = raw.partition(b"\0")
                if not nul or not name:
                    errors.append(f"Invalid {kind} ID at row {row} (empty or missing NUL)")
                ident = name.decode("utf-8")
                if ident in seen:
                    errors.append(f"Duplicate {kind} ID at row {row}")
                seen.add(ident)
                ids.append(ident)

        ranges = [section(i, counts["parameters"], "f") for i in (51, 52, 53)]
        for ident, (high,), (low,), (default,) in zip(result["parameter_ids"], *ranges):
            if not all(map(math.isfinite, (low, high, default))):
                errors.append(f"Non-finite parameter range (NaN/Inf): {ident}")
                continue
            if low > high:
                errors.append(f"Parameter min > max: {ident}")
            elif not low <= default <= high:
                errors.append(f"Parameter default out of range: {ident}")
            result["parameters"].append(dict(id=ident, min=low, max=high, default=default))

        arrays = [section(i, counts["art_meshes"], "i") for i in (39, 40, 41, 43, 44, 45, 46)]
        for ident, *columns in zip(result["art_mesh_ids"], *arrays):
            part, deform, tex, vertices, uv, start, n = (col[0] for col in columns)
            if not -1 <= part < counts["parts"] or not -1 <= deform < counts["deformers"]:
                errors.append(f"ArtMesh parent index out of bounds: {ident}")
            if tex < 0:
                errors.append(f"Negative texture_no: {ident}")
            if vertices < 0 or uv < 0 or uv + 2 * vertices > counts["uvs"]:
                errors.append(f"ArtMesh UV range out of bounds: {ident}")
            if n < 0 or start < 0 or start + n > counts["vertex_indices"]:
                errors.append(f"ArtMesh index range out of bounds: {ident}")
            if n % 3:
                errors.append(f"ArtMesh index_count not divisible by 3: {ident}")
            result["art_meshes"].append(dict(id=ident, part_index=part, deformer_index=deform,
                                             texture_no=tex, vertex_count=vertices, index_count=n))
    except ValueError as exc:
        errors.append(str(exc))
    return result


def _bleed_stats(rgba, rim_radius=4):
    if not isinstance(rim_radius, int) or rim_radius < 0:
        raise ValueError("rim_radius must be a nonnegative integer")
    visible = (rgba[:, :, 3] > 0).astype(np.uint8)
    transparent = visible == 0
    # A square dilation measures Chebyshev distance, including diagonal neighbours.
    rim = transparent & (cv2.dilate(visible, np.ones((3, 3), np.uint8),
                                    iterations=min(rim_radius, max(visible.shape))) != 0)
    nonblack = cv2.inRange(rgba, (0, 0, 0, 0), (0, 0, 0, 255)) == 0

    def percentage(mask):
        total = int(np.count_nonzero(mask))
        return round(100 * int(np.count_nonzero(nonblack & mask)) / total, 2) if total else 0.0

    return dict(transparent_pixels=int(np.count_nonzero(transparent)), rim_pixels=int(np.count_nonzero(rim)),
                a0_nonblack_pct=percentage(transparent), rim_nonblack_pct=percentage(rim))


def inspect_texture_bleed(image_path: Path | str, *, rim_radius: int = 4) -> dict:
    with Image.open(image_path) as image:
        return _bleed_stats(np.asarray(image.convert("RGBA")), rim_radius)
