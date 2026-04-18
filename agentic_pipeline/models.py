from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from agentic_pipeline.providers import LlmConsultationResponder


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
    # 供分类模型阅读的此前对话摘要（可为空）；由入口从持久化会话拼装
    conversation_history: str = ""


@dataclass(frozen=True)
class ClassificationResult:
    feedback_type: FeedbackType
    reason: str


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
    consultation_reply: LlmConsultationResponder.Reply | None = None
    bug_record: BugRecord | None = None
    feature_doc: FeatureDoc | None = None

