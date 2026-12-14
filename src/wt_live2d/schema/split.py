from pathlib import PureWindowsPath
from typing import Literal

from pydantic import Field, field_validator

from .project import BlendMode, Contract, LayerManifest, LayerRole, LayerSpec, RestorePolicy

CropSource = Literal["face_zoom", "head_crop", "upper_crop", "lower_crop", "full_body"]


class CropBox(Contract):
    x_norm: float
    y_norm: float
    size_norm: float = Field(ge=0.05, le=2.5)


class RecommendedCrops(Contract):
    face_zoom: CropBox
    head_crop: CropBox
    upper_crop: CropBox
    lower_crop: CropBox


class PlannedPart(Contract):
    id: str = Field(pattern=r'^[^<>:"/\\|?*\x00-\x1f. ]+$')
    name: str = Field(pattern=r"\S")
    group: str | None = None
    role: LayerRole = "other"
    crop_source: CropSource = "full_body"
    blend_mode: BlendMode = "normal"
    part_task: str = Field(pattern=r"\S")
    inpaint_instruction: str = ""
    is_expression_alt: bool = False
    restore_policy: RestorePolicy = "align_restore"
    api_image_size: Literal["auto", "1K", "2K", "4K", "8K"] = "auto"

    @field_validator("id")
    @classmethod
    def safe_filename(cls, value):
        if PureWindowsPath(value).is_reserved():
            raise ValueError("reserved filename")
        return value

    @field_validator("group")
    @classmethod
    def valid_group(cls, value):
        return LayerSpec.valid_group(value)

    @field_validator("blend_mode", mode="before")
    @classmethod
    def normalize_add(cls, value):
        return "linear_dodge" if value == "add" else value


class SplitPlan(Contract):
    schema_version: Literal["1.0"] = "1.0"
    chroma_key_hex: Literal["#00FF00", "#FF00FF"] = "#00FF00"
    recommended_crops: RecommendedCrops
    layers_front_to_back: list[PlannedPart] = Field(min_length=1)

    @field_validator("layers_front_to_back")
    @classmethod
    def unique_ids(cls, parts):
        if len({part.id.casefold() for part in parts}) != len(parts):
            raise ValueError("duplicate layer id")
        return parts

    def to_layer_manifest(self, canvas_width, canvas_height, reference_image,
                          layer_files: dict[str, str]) -> LayerManifest:
        layers = []
        for part in reversed(self.layers_front_to_back):
            if part.id in layer_files:
                fields = part.model_dump(include=set(LayerSpec.model_fields))
                layers.append(LayerSpec(**fields, image_path=layer_files[part.id],
                                        visible=not (part.is_expression_alt or part.role == "expression_alt"),
                                        z_index=len(layers)))
        return LayerManifest(canvas_width=canvas_width, canvas_height=canvas_height,
                             reference_image=str(reference_image), layers=layers)


class NineViewReport(Contract):
    angle_x: int
    angle_y: int
    center_path: str
    views: dict[str, str]
    sheet_path: str


class SplitRunReport(Contract):
    backend: str
    plan_path: str
    manifest_path: str
    generated_layers: list[str]
    skipped_cached_layers: list[str]
    failed_layers: dict[str, str]
    nine_view: NineViewReport | None = None
