"""Translate Studio's semantic parts into explicit PSD2Live generation roles."""
from ..schema.rig import EditStep

ROLES = {
    "hair_back": "back_hair", "hair_crown": "front_hair", "back_acc": "headwear rear-headwear",
    "leg": "legwear", "boot": "footwear", "skirt_inner": "bottomwear skirt",
    "outer_inner": "topwear", "skirt_front": "bottomwear skirt", "torso_waist": "topwear",
    "torso_chest": "topwear", "waist_ribbon": "bottomwear", "arm_upper": "handwear sleeve",
    "arm_forearm": "handwear sleeve", "neck": "neck", "outer_front": "topwear",
    "temple": "front_hair side", "ear": "ears", "face_base": "face", "blush": "face_detail blush",
    "mouth_cavity": "mouth_open", "mouth_tongue": "tongue", "mouth_teeth_lower": "tooth_b",
    "mouth_teeth_upper": "tooth_t", "mouth_lower_lip": "mouth lowerlip",
    "mouth_upper_lip": "mouth upperlip", "nose": "nose", "sclera": "eyewhite",
    "iris": "irides", "pupil": "irides pupil", "eye_hl": "irides highlight",
    "lash_lower": "eyelash lower", "lash_upper": "eyelash", "brow": "eyebrow",
    "side_hair": "front_hair side", "bangs_center": "front_hair", "ahoge": "front_hair ahoge",
    "hairpins": "headwear rigid", "hat": "headwear ribbon",
}


def classification(key):
    tokens = key.partition("_")[2].split("_")
    side = "none"
    for marker, name in (("l", "left"), ("r", "right")):
        if marker in tokens:
            tokens.remove(marker)
            side = name
            break
    spec = ROLES.get("_".join(tokens))
    if spec:
        role, _, part = spec.partition(" ")
        return dict(type="preset", role=role, side=side, part=part or "none")


def role_edits(layers, names):
    edits = []
    for layer in layers:
        key = names.get(layer["name"])
        mapping = classification(key) if key else None
        if mapping:
            edits.append(EditStep(operation="layer_classify", request=dict(layer_id=layer["id"], **mapping)))
    if edits:
        edits.append(EditStep(operation="rig_generate", request={}))
    return edits
