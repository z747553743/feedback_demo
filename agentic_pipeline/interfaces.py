from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Sequence

from agentic_pipeline.models import (
    BugRecord,
    ClassificationResult,
    FeatureDoc,
    FeedbackRequest,
)

if TYPE_CHECKING:
    from agentic_pipeline.providers import LlmConsultationResponder


class FeedbackClassifier(ABC):
    @abstractmethod
    def classify(self, request: FeedbackRequest) -> ClassificationResult:
        """Classify feedback into consultation / bug / feature."""


class ConsultationResponder(ABC):
    @abstractmethod
    def reply(self, request: FeedbackRequest) -> LlmConsultationResponder.Reply:
        """Generate direct response for product consultation."""


class CodeRetriever(ABC):
    @abstractmethod
    def retrieve(self, query: str, top_k: int = 5) -> Sequence[str]:
        """Retrieve code snippets relevant to the bug context."""


class BugAnalyzer(ABC):
    @abstractmethod
    def analyze(self, request: FeedbackRequest) -> BugRecord:
        """Analyze bug from user feedback（内部完成代码检索与大模型分析）。"""


class BugStorage(ABC):
    @abstractmethod
    def append(self, bug: BugRecord) -> None:
        """Persist bug to bugs_list.jsonl."""


class FeatureDocAgent(ABC):
    @abstractmethod
    def generate_doc(self, request: FeedbackRequest) -> FeatureDoc:
        """Generate feature requirement analysis document."""

