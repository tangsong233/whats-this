from typing import Literal

from pydantic import Field

from .project import Contract
from .rig import EditStep


class QAConfig(Contract):
    max_repair_rounds: int = Field(default=2, ge=0, le=5)
    min_alpha_ratio: float = Field(default=0.005, ge=0, le=1)
    max_interior_hole_ratio: float = Field(default=0.005, ge=0, le=1)
    max_border_clip_ratio: float = Field(default=0.15, ge=0, le=1)
    max_neutral_mae: float = Field(default=18.0, ge=0, le=255)
    min_visual_score: float = Field(default=7.5, ge=0, le=10)
    allow_export_warnings: bool = True
    use_visual_review: bool = False
    reviewer_model: str = "gemini-4-neon"
    pose_target_long_edge: int = Field(default=1024, gt=0)


class PoseMetric(Contract):
    pose_name: str
    image_path: str
    width: int
    height: int
    alpha_ratio: float
    interior_hole_pixels: int
    interior_hole_ratio: float
    border_clip_ratio: float
    neutral_mae: float | None = None
    opaque_frame: bool = False
    passed: bool
    failures: list[str] = []


class VisualReviewIssue(Contract):
    pose_name: str
    severity: Literal["low", "medium", "high"]
    category: Literal["crack", "clipping", "identity_drift", "artifact", "rig_deformation", "other"]
    description: str


class VisualReviewResult(Contract):
    passed: bool
    score: float = Field(ge=0, le=10)
    summary: str
    issues: list[VisualReviewIssue] = []
    proposed_edits: list[EditStep] = []


class QARoundRecord(Contract):
    round_index: int = Field(ge=1)
    checkpoint_id: str | None = None
    render_paths: list[str] = []
    pose_metrics: list[PoseMetric] = []
    export_errors: list[str] = []
    export_warnings: list[str] = []
    hard_metrics_passed: bool
    visual_review: VisualReviewResult | None = None
    passed: bool
    applied_edits: list[EditStep] = []
    rolled_back: bool = False
    rollback_reason: str | None = None


class QAReport(Contract):
    passed: bool
    rounds_executed: int = Field(ge=1)
    max_repair_rounds: int = Field(ge=0)
    final_score: float | None = None
    rounds: list[QARoundRecord] = []
    contact_sheet_path: str | None = None
    html_report_path: str | None = None
    postprocess_mae_after: float | None = None
    summary: str
