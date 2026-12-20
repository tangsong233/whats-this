"""Offline probe for a trusted Cubism Core DLL and one local model3.json."""
import argparse
import ctypes as c
import json
from pathlib import Path

import numpy as np


def _aligned(size):
    owner = c.create_string_buffer(size + 64)
    return owner, (c.addressof(owner) + 63) & ~63


class Core:
    def __init__(self, dll, path):
        lib = self.lib = c.CDLL(str(dll.resolve()))
        ptr, integer, real = c.c_void_p, c.c_int, c.c_float

        def bind(name, result, *args):
            func = getattr(lib, "csm" + name)
            func.restype, func.argtypes = result, args
            return func

        raw = path.read_bytes()
        if not raw.startswith(b"MOC3") or not 64 <= len(raw) < 2**31:
            raise ValueError("Invalid MOC3 header or length")
        self.data, address = _aligned(len(raw))
        c.memmove(address, raw, len(raw))
        if hasattr(lib, "csmHasMocConsistency"):
            if not bind("HasMocConsistency", integer, ptr, integer)(address, len(raw)):
                raise ValueError("Core rejected MOC3 consistency")
        moc = bind("ReviveMocInPlace", ptr, ptr, integer)(address, len(raw))
        if not moc:
            raise ValueError("Cannot load MOC3")
        size = bind("GetSizeofModel", c.c_uint, ptr)(moc)
        self.storage, address = _aligned(size)
        self.model = bind("InitializeModelInPlace", ptr, ptr, ptr, c.c_uint)(moc, address, size)
        if not self.model:
            raise ValueError("Cannot initialize Cubism model")

        def get(key, result):
            return bind("Get" + key, result, ptr)(self.model)

        def vector(key, n):
            return np.ctypeslib.as_array(get(key, c.POINTER(real)), (n,))

        self.version = hex(bind("GetVersion", c.c_uint)())
        self.update = bind("UpdateModel", None, ptr)
        n = get("ParameterCount", integer)
        ids = get("ParameterIds", c.POINTER(c.c_char_p))
        self.index = {ids[i].decode(): i for i in range(n)}
        if len(self.index) != n:
            raise ValueError("Duplicate parameter IDs")
        self.values = vector("ParameterValues", n)
        self.default = vector("ParameterDefaultValues", n).copy()
        self.low = vector("ParameterMinimumValues", n)
        self.high = vector("ParameterMaximumValues", n)
        count = get("DrawableCount", integer)
        self.opacity = vector("DrawableOpacities", count)
        self.counts = get("DrawableVertexCounts", c.POINTER(integer))
        self.vertices = get("DrawableVertexPositions", c.POINTER(c.POINTER(real)))

    def sample(self, values):
        self.values[:] = np.clip(values, self.low, self.high)
        self.update(self.model)
        vertices = [np.ctypeslib.as_array(self.vertices[i], (2 * self.counts[i],))
                    for i in range(len(self.opacity)) if self.counts[i]]
        state = np.concatenate([self.opacity, *vertices])
        if not np.isfinite(state).all():
            raise ValueError("Non-finite model output")
        return state


def sample_curve(seq, time):
    start, initial = seq[:2]
    i = 2
    while i < len(seq):
        kind = seq[i]
        stop = i + (7 if kind == 1 else 3)
        end, dest = seq[stop - 2:stop]
        if time < end:
            u = max(0, (time - start) / (end - start))
            if kind == 0:
                return initial * (1 - u) + dest * u
            if kind == 1:
                return (initial * (1 - u)**3 + 3 * seq[i + 2] * u * (1 - u)**2
                        + 3 * seq[i + 4] * u**2 * (1 - u) + dest * u**3)
            if kind in (2, 3):
                return initial if kind == 2 else dest
            raise ValueError("Unsupported segment")
        start, initial, i = end, dest, stop
    return initial


def probe(entry, dll):
    root = entry.resolve().parent
    refs = json.loads(entry.read_bytes())["FileReferences"]

    def local(name):
        path = (root / name).resolve()
        if not path.is_relative_to(root):
            raise ValueError("File outside model directory")
        return path

    def read(name):
        return json.loads(local(name).read_bytes())

    core = Core(dll, local(refs["Moc"]))
    neutral = core.sample(core.default)
    result = dict(core=core.version, parameters=len(core.index), drawables=len(core.opacity),
                  motions={}, expressions={}, physics={}, warnings=[])

    def responds(x, baseline=neutral):
        return bool(np.max(np.abs(core.sample(x) - baseline)) > 1e-5)

    for group in refs.get("Motions", {}).values():
        for item in group:
            name = item["File"]
            motion = read(name)
            meta = motion["Meta"]
            if not meta.get("AreBeziersRestricted"):
                raise ValueError(f"Only restricted Beziers supported: {name}")
            curves = {}
            for curve in motion["Curves"]:
                if curve["Target"] != "Parameter":
                    raise ValueError(f"Unsupported target in {name}")
                seq = curve["Segments"]
                curves[core.index[curve["Id"]]] = seq
                i = 2
                while i < len(seq):
                    j = i + (7 if seq[i] == 1 else 3)
                    if seq[j - 2] <= seq[i - 2]:
                        result["warnings"].append(f"{name} {curve['Id']} at {seq[j - 2]}")
                    i = j
            count = int(np.ceil(meta["Duration"] * meta["Fps"])) + 1
            active = 0
            for time in np.linspace(0, meta["Duration"], count):
                x = core.default.copy()
                for index, seq in curves.items():
                    x[index] = sample_curve(seq, time)
                active += responds(x)
            result["motions"][name] = dict(samples=count, changed=active)
            if not active:
                result["warnings"].append(f"No motion response: {name}")

    for item in refs.get("Expressions", []):
        x = core.default.copy()
        for row in read(item["File"])["Parameters"]:
            i, v = core.index[row["Id"]], row["Value"]
            x[i] = {"Add": x[i] + v, "Multiply": x[i] * v, "Overwrite": v}[row.get("Blend", "Add")]
        result["expressions"][item["File"]] = responds(x)
        if not result["expressions"][item["File"]]:
            result["warnings"].append(f"No expression response: {item['File']}")

    if refs.get("Physics"):
        settings = read(refs["Physics"])["PhysicsSettings"]
        ids = sorted({o["Destination"]["Id"] for s in settings for o in s["Output"]})
        rng = np.random.default_rng(20261216)
        poses = [core.default] + [rng.uniform(core.low, core.high).astype("f") for _ in range(32)]
        for key in ids:
            index = core.index[key]
            hits = 0
            for pose in poses:
                x = pose.copy()
                x[index] = core.low[index]
                baseline = core.sample(x)
                x[index] = core.high[index]
                hits += responds(x, baseline)
            result["physics"][key] = hits
            if not hits:
                result["warnings"].append(f"No response in 33 poses: {key}")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("entry", type=Path)
    parser.add_argument("--core", required=True, type=Path, help="Trusted Live2DCubismCore.dll")
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()
    report = probe(args.entry, args.core)
    print(json.dumps(report, indent=2))
    raise SystemExit(int(args.strict and bool(report["warnings"])))
