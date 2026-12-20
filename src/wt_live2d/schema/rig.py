from typing import Any, Literal

from pydantic import Field

from .project import Contract

ExportTarget = Literal["cmo3", "moc3", "p2lrt", "psd"]
SimulationPreset = Literal[
    "front_hair", "back_hair", "clothing", "auto_weights",
    "classic_front_hair", "classic_back_hair",
]


class PoseSpec(Contract):
    name: str
    parameters: dict[str, float]


class EditStep(Contract):
    operation: str
    request: dict[str, Any]


class PreviewDiagnostics(Contract):
    dry_run: bool = True
    would_change: bool = False
    would_commit: bool = False
    violations: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    changed: list[str] = []


class ExportTargetReport(Contract):
    target: str
    output_path: str
    report_json_path: str | None = None
    warnings: list[str] = []
    errors: list[str] = []
    loss_summary: dict[str, Any] = {}


class RigConfig(Contract):
    endpoint: str | None = None
    token: str | None = Field(default=None, repr=False, exclude=True)
    modifiers: Literal["recommended", "empty", "minimal", "default", "full"] = "recommended"
    simulation_presets: list[SimulationPreset] = []
    export_targets: list[ExportTarget] = ["cmo3", "moc3"]
    save_project: bool = True
    render_poses: bool = True
    back_hair_mode: Literal["SIMULATION", "CLASSIC"] = "SIMULATION"
    mouth_outline: bool = True
    head_strength: float = Field(default=0.52, ge=0.0, le=1.5)
    body_strength: float = Field(default=0.53, ge=0.0, le=1.5)
    render_face_closeup: bool = True
    attach_nine_view_grid: bool = True
    pose_target_long_edge: int = Field(default=1024, gt=0)
    timeout_seconds: float = Field(default=30.0, gt=0)
    job_poll_timeout_ms: int = Field(default=20000, gt=0)
    max_job_wait_seconds: float = Field(default=180.0, ge=0)


class RigRunReport(Contract):
    bound_parts: int = 0
    regions: dict[str, list[int]] = {}
    project_id: str
    initial_state: str
    final_state: str
    checkpoint_id: str | None = None
    psd_path: str
    project_file_path: str | None = None
    nine_view_attached: bool = False
    applied_presets: list[str] = []
    render_paths: list[str] = []
    face_render_paths: list[str] = Field(default_factory=list)
    face_viewport: list[int] = Field(default_factory=list)
    exports: list[ExportTargetReport] = []
    workspace_quality: dict[str, Any] = {}
    rolled_back: bool = False
    rollback_reason: str | None = None
