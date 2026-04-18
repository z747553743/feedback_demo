from dataclasses import dataclass
from enum import Enum


class FeedbackType(str, Enum):
    CONSULTATION = "consultation"
    BUG = "bug"
    FEATURE = "feature"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class FeedbackRequest:
    user_id: str
    content: str
    submitted_at: str


@dataclass(frozen=True)
class ClassificationResult:
    feedback_type: FeedbackType
    reason: str


@dataclass(frozen=True)
class ConsultationReply:
    message: str


@dataclass(frozen=True)
class BugRecord:
    user_id: str
    submitted_at: str
    title: str
    detail: str


@dataclass(frozen=True)
class FeatureDoc:
    title: str
    content: str
    output_path: str


@dataclass(frozen=True)
class FeedbackOutcome:
    """单次反馈处理结果，供交互式入口展示。"""

    classification: ClassificationResult
    consultation_reply: ConsultationReply | None = None
    bug_record: BugRecord | None = None
    feature_doc: FeatureDoc | None = None

