"""Offline diagnostics for sampled meshes and named contact measurements."""
import hashlib
import json
import math

import numpy as np


def _number(value, label):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be numeric")
    try:
        if math.isfinite(value):
            return float(value)
    except OverflowError:
        pass
    raise ValueError(f"{label} must be finite")


def _array(value, label):
    try:
        a = np.asarray(value)
        if isinstance(value, (tuple, list)) and any(isinstance(v, bool)
                                                  for v in np.asarray(value, dtype=object).flat):
            raise ValueError("unexpected boolean")
        if a.dtype.kind in "iuf" and np.isfinite(a).all():
            return a.astype(np.float64, copy=False)
    except (TypeError, ValueError, OverflowError):
        pass
    raise ValueError(f"invalid numeric array for {label}")


def _mapping(value, label):
    if not isinstance(value, dict):
        raise ValueError(f"{label} must be an object")
    return value


def audit_mesh_trace(data: dict, *, min_rest_double_area: float = 1.0,
                     collapse_ratio: float = 0.05) -> dict:
    fps = _number(_mapping(data, "trace").get("fps"), "fps")
    threshold = _number(min_rest_double_area, "min_rest_double_area")
    collapse = _number(collapse_ratio, "collapse_ratio")
    if not 0 < fps <= 1000 or not 0 < collapse <= 1:
        raise ValueError("invalid fps or collapse ratio")
    raw = data.get("triangles")
    triangles = np.asarray(raw)
    if isinstance(raw, list) and any(type(i) is not int for i in np.asarray(raw, dtype=object).flat):
        raise ValueError("triangle indices must be integers")
    if triangles.dtype.kind not in "iu" or not triangles.size or triangles.size % 3:
        raise ValueError("triangles must contain integer triples")
    triangles = triangles.reshape(-1, 3)
    frames = data.get("frames")
    if not isinstance(frames, list) or len(frames) < 2:
        raise ValueError("at least two frames required")
    inverted, collapsed = [], []
    run = longest = 0
    travel = 0.
    total = len(triangles)
    for i, frame in enumerate(frames):
        vertices = _array(_mapping(frame, "frame").get("vertices"), "vertices")
        if vertices.ndim == 1 and vertices.size % 2 == 0:
            vertices = vertices.reshape(-1, 2)
        if vertices.ndim != 2 or vertices.shape[1] != 2 or (i and vertices.shape != rest.shape):
            raise ValueError("inconsistent vertex shape")
        if i == 0:
            rest = vertices
            if triangles.min() < 0 or triangles.max() >= len(rest):
                raise ValueError("triangle index out of bounds")
        driver = _number(frame.get("driver", 0.), "driver")
        run = run+1 if abs(driver) >= .99 else 0
        longest = max(longest, run)
        a, b, c = vertices[triangles].transpose(1, 0, 2)
        u, v = b-a, c-a
        cross = u[:, 0]*v[:, 1] - u[:, 1]*v[:, 0]
        if not np.isfinite(cross).all():
            raise ValueError("non-finite triangle area")
        if i == 0:
            active = abs(cross) >= max(1e-8, threshold)
            if not active.any() or (threshold <= 0 and not active.all()):
                raise ValueError("degenerate rest mesh")
            base = cross[active]
            triangles = triangles[active]
            continue
        ratio = cross / base
        if (ratio < 0).any():
            inverted.append(i)
        if (abs(ratio) < collapse).any():
            collapsed.append(i)
        travel = max(travel, float(np.hypot(*(vertices-rest).T).max()))
    if not math.isfinite(travel) or not math.isfinite(longest/fps):
        raise ValueError("non-finite mesh metrics")
    return dict(passed=not (inverted or collapsed), frame_count=len(frames), triangle_count=total,
                active_triangles=len(base), skipped_sliver_triangles=total-len(base),
                inverted_frames=inverted, collapsed_frames=collapsed, max_travel_px=round(travel, 4),
                longest_limit_s=round(longest/fps, 4))


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _measure(rows, rule, count):
    kind = rule.get("kind")
    widths = {"pin": 4, "slide": 4, "overlap": 1, "depth": 2}
    if not isinstance(kind, str) or kind not in widths:
        raise ValueError("unknown contact kind")
    a = _array(rows, kind)
    if kind == "overlap" and a.shape == (count,):
        a = a[:, None]
    if a.shape != (count, widths[kind]):
        raise ValueError(f"{kind} needs {count} rows of width {widths[kind]}")
    indices = np.arange(count)
    failures = []
    if kind in ("pin", "slide"):
        error = np.hypot(a[:, 0]-a[:, 2], a[:, 1]-a[:, 3])
        if kind == "slide":
            free = _number(rule.get("freeTravel"), "freeTravel")
            if free < 0:
                raise ValueError("negative freeTravel")
            error -= free
    elif kind == "overlap":
        error = _number(rule.get("minOverlap"), "minOverlap") - a[:, 0]
    else:
        turn, travel = a.T
        minimum = _number(rule.get("minTurn"), "minTurn")
        sign = _number(rule.get("sign", 1), "sign")
        both = rule.get("requireBothDirections", True)
        if minimum < 0 or sign not in (-1, 1) or not isinstance(both, bool):
            raise ValueError("invalid depth parameters")
        indices = indices[abs(turn) >= minimum]
        turn = turn[indices]
        if not indices.size:
            failures.append("no active depth samples")
        elif both and not ((turn < 0).any() and (turn > 0).any()):
            failures.append("missing depth direction")
        directed = travel[indices] * sign * np.where(turn >= 0, 1, -1)
        error = _number(rule.get("minTravel"), "minTravel") - directed
    if not np.isfinite(error).all():
        raise ValueError("non-finite contact error")
    return indices, np.maximum(error, 0), failures


def audit_motion_contacts(trace: dict, profile: dict) -> dict:
    poses = _mapping(trace, "trace").get("poses")
    minimum = _mapping(profile, "profile").get("minFrames", 1)
    if (type(minimum) is not int or minimum < 1 or not isinstance(poses, list)
            or len(poses) < minimum or not all(isinstance(p, dict) for p in poses)):
        raise ValueError("invalid or insufficient poses")
    after = _mapping(trace.get("after"), "after")
    rules = _mapping(profile.get("checks"), "checks")
    if not rules:
        raise ValueError("no contact checks")
    coverage = []
    for axis, bounds in _mapping(profile.get("coverage", {}), "coverage").items():
        if isinstance(bounds, dict):
            bounds = [bounds.get("min"), bounds.get("max")]
        limits = _array(bounds, axis)
        if limits.shape != (2,) or limits[0] > limits[1]:
            raise ValueError(f"invalid range for {axis}")
        values = [_number(p[axis], axis) for p in poses if axis in p]
        if not values or min(values) > limits[0] or max(values) < limits[1]:
            coverage.append(axis)
    checks = {}
    for name, rule in rules.items():
        limit = _number(_mapping(rule, name).get("limit"), "limit")
        reduce = rule.get("reduceMean", False)
        if limit < 0 or not isinstance(reduce, bool):
            raise ValueError("invalid contact limit or reduceMean")
        indices, errors, failures = _measure(after.get(name), rule, len(poses))
        worst = int(indices[errors.argmax()]) if errors.size else None
        peak = float(errors.max()) if errors.size else 0.
        mean = float(errors.mean()) if errors.size else 0.
        p95 = float(np.percentile(errors, 95)) if errors.size else 0.
        if peak > limit:
            failures.append("peak exceeds limit")
        item = dict(kind=rule["kind"], limit=limit, peak=peak, mean=mean, p95=p95,
                    worst_frame=worst, worst_pose=poses[worst] if worst is not None else None)
        if reduce:
            before = _mapping(trace.get("before"), "before")
            _, prior, issues = _measure(before.get(name), rule, len(poses))
            if issues:
                failures.extend(f"before: {issue}" for issue in issues)
            item["before_mean"] = float(prior.mean()) if prior.size else 0.
            if mean >= item["before_mean"]:
                failures.append("mean did not decrease")
        checks[name] = dict(**item, passed=not failures, failures=failures)
    return dict(passed=not coverage and all(c["passed"] for c in checks.values()),
                frame_count=len(poses), coverage_failures=coverage, checks=checks,
                trace_sha256=_digest(trace), profile_sha256=_digest(profile))


def fit_two_axis_correction(response, residual, *, fraction: float = 0.5) -> dict:
    """Cancel a fraction of the observed minus desired displacement."""
    matrix = _array(response, "response")
    error = _array(residual, "residual")
    fraction = _number(fraction, "fraction")
    if matrix.shape != (2, 2) or error.shape != (2,) or not 0 < fraction <= 1:
        raise ValueError("expected 2x2 response, two residuals and fraction in (0, 1]")
    cond = float(np.linalg.cond(matrix))
    if np.linalg.norm(matrix) < 1e-8 or not math.isfinite(cond) or cond > 1e5:
        raise ValueError("weak or ill-conditioned response")
    delta = np.linalg.solve(matrix, -fraction * error)
    if not np.isfinite(delta).all():
        raise ValueError("non-finite correction")
    return dict(delta=delta.tolist(), cond=cond)
