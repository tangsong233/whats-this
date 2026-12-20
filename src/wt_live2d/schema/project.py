from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

BlendMode = Literal["normal", "multiply", "screen", "linear_dodge", "overlay"]
RestorePolicy = Literal["keep", "align", "restore", "align_restore"]
LayerRole = Literal[
    "base", "face", "eye", "mouth", "hair_front", "hair_back", "body",
    "accessory", "shadow", "highlight", "expression_alt", "other",
]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class LayerSpec(Contract):
    id: str = Field(pattern=r"\S")
    name: str = Field(pattern=r"\S")
    group: str | None = None
    image_path: str = Field(pattern=r"\S")
    left: int = 0
    top: int = 0
    z_index: int
    blend_mode: BlendMode = "normal"
    opacity: float = Field(default=1.0, ge=0, le=1)
    visible: bool = True
    role: LayerRole = "other"
    is_expression_alt: bool = False
    restore_policy: RestorePolicy = "align_restore"

    @field_validator("group")
    @classmethod
    def valid_group(cls, value):
        if value is not None and any(not s.strip() for s in value.split("/")):
            raise ValueError("empty group segment")
        return value

    @property
    def alternative(self):
        return self.is_expression_alt or self.role == "expression_alt"


class LayerManifest(Contract):
    schema_version: Literal["1.0"] = "1.0"
    canvas_width: int = Field(gt=0)
    canvas_height: int = Field(gt=0)
    reference_image: str = Field(pattern=r"\S")
    layers: list[LayerSpec] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_ids(self) -> Self:
        if len({s.id for s in self.layers}) != len(self.layers):
            raise ValueError("duplicate layer id")
        return self


class LayerRestoreReport(Contract):
    id: str
    dx: int = 0
    dy: int = 0
    aligned: bool = False
    restored_pixels: int = 0
    occluded_protected_pixels: int = 0
    skipped_reason: str | None = None


class PostprocessReport(Contract):
    layers: list[LayerRestoreReport]
    mae_before: float
    mae_after: float
    heatmap_before_path: str
    heatmap_after_path: str
    edge_removed_pixels: dict[str, int]
    face_clean_stats: dict[str, dict[str, int]]
    seam_fill_pixels: dict[str, int] = Field(default_factory=dict)
    canvas_margin_pixels: list[int] = Field(default_factory=list)
    edge_quality: dict = Field(default_factory=dict)
    layer_diagnostics: dict = Field(default_factory=dict)
    pre_rig_audit: dict = Field(default_factory=dict)
    reconstruction: dict = Field(default_factory=dict)
    psd_path: str | None
