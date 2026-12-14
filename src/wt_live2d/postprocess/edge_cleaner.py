"""按 Kota-Ohno/seethrough-live2d-pipeline (MIT) 的算法说明改编。"""
import cv2
import numpy as np


def ellipse(radius):
    size = radius * 2 + 1
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))


def interior(mask, radius):
    return cv2.erode(mask.astype(np.uint8), ellipse(radius),
                     borderType=cv2.BORDER_CONSTANT, borderValue=0).astype(bool)


def refine_edges_with_matte(layers, reference_rgba, ramp=48, core_erosion=3):
    if ramp <= 0 or core_erosion < 0:
        raise ValueError("invalid matte parameters")
    ref_alpha = reference_rgba[..., 3]
    if ref_alpha.min() < 250:
        matte = ref_alpha
        core = interior(ref_alpha > 10, core_erosion)
    else:
        distance = 255 - reference_rgba[..., :3].min(axis=2)
        matte = np.rint(np.minimum(distance / ramp, 1) * 255).astype(np.uint8)
        core = interior(distance > 10, core_erosion)
    counts = {}
    for layer in layers:
        alpha = layer.rgba[..., 3]
        trim = (alpha > matte) & ~core & (not layer.spec.alternative)
        counts[layer.spec.id] = int(trim.sum())
        alpha[trim] = matte[trim]
    return counts


def clean_face_layer(face_rgba, eye_layer_alphas, contour_erosion=6, eye_dilation=3):
    result = face_rgba.copy()
    rgb = np.ascontiguousarray(result[..., :3])
    safe = interior(result[..., 3] >= 245, contour_erosion)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    kernel = ellipse(4)
    dark = safe & (cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, kernel) > 18)
    bright = safe & (cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, kernel) > 24)
    closed = cv2.morphologyEx(rgb, cv2.MORPH_CLOSE, kernel)
    opened = cv2.morphologyEx(rgb, cv2.MORPH_OPEN, kernel)
    rgb[dark] = closed[dark]
    rgb[bright] = opened[bright]
    patch = (dark | bright).astype(np.uint8)
    seam = safe & (cv2.morphologyEx(patch, cv2.MORPH_GRADIENT, ellipse(1)) > 0)
    rgb[seam] = cv2.GaussianBlur(rgb, (3, 3), .65)[seam]

    eyes = np.zeros_like(gray)
    for alpha in eye_layer_alphas:
        eyes |= (alpha > 8).astype(np.uint8)
    if eyes.any():
        eyes = cv2.dilate(eyes, ellipse(eye_dilation))
        eyes[result[..., 3] == 0] = 0
        rgb = cv2.inpaint(rgb, eyes, 5, cv2.INPAINT_TELEA)
    result[..., :3] = rgb
    return result, {"line_pixels": int(patch.sum()), "eye_pixels": int(eyes.sum())}
