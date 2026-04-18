import logging

from agentic_pipeline.interfaces import (
    BugAnalyzer,
    BugStorage,
    ConsultationResponder,
    FeatureDocAgent,
    FeedbackClassifier,
)
from agentic_pipeline.models import (
    BugRecord,
    ClassificationResult,
    FeatureDoc,
    FeedbackOutcome,
    FeedbackRequest,
    FeedbackType,
)
from agentic_pipeline.providers import FirewallDocLibraries, LlmConsultationResponder

logger = logging.getLogger(__name__)


def preview_for_log(text: str, max_len: int = 200) -> str:
    """日志中展示的用户内容摘要（单行、截断）。"""
    one = " ".join(text.split())
    if len(one) <= max_len:
        return one
    return one[: max_len - 1] + "…"


def configure_pipeline_logging(level: int = logging.INFO) -> None:
    """配置流水线相关日志格式；在 CLI / Web 入口调用一次即可。"""
    root = logging.getLogger()
    if root.handlers:
        return
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )


class ConsultationService:
    def __init__(self, responder: ConsultationResponder) -> None:
        self._responder = responder

    def handle(self, request: FeedbackRequest) -> LlmConsultationResponder.Reply:
        logger.info(
            "[节点=consultation_service] 开始 user_id=%s submitted_at=%s content=%s",
            request.user_id,
            request.submitted_at,
            preview_for_log(request.content),
        )
        reply = self._responder.reply(request)
        logger.info(
            "[节点=consultation_service] 完成 message_len=%d preview=%s",
            len(reply.message),
            preview_for_log(reply.message, 120),
        )
        return reply


class BugfixService:
    def __init__(
        self,
        analyzer: BugAnalyzer,
        storage: BugStorage,
    ) -> None:
        self._analyzer = analyzer
        self._storage = storage

    def handle(self, request: FeedbackRequest) -> BugRecord:
        logger.info(
            "[节点=bugfix_service] 开始 user_id=%s submitted_at=%s content=%s",
            request.user_id,
            request.submitted_at,
            preview_for_log(request.content),
        )
        bug = self._analyzer.analyze(request=request)
        self._storage.append(bug)
        logger.info(
            "[节点=bugfix_service] 完成 title=%s detail_len=%d",
            preview_for_log(bug.title, 80),
            len(bug.detail),
        )
        return bug


class FeatureService:
    def __init__(self, feature_agent: FeatureDocAgent) -> None:
        self._feature_agent = feature_agent

    def handle(self, request: FeedbackRequest) -> FeatureDoc:
        logger.info(
            "[节点=feature_service] 开始 user_id=%s submitted_at=%s content=%s",
            request.user_id,
            request.submitted_at,
            preview_for_log(request.content),
        )
        doc = self._feature_agent.generate_doc(request)
        logger.info(
            "[节点=feature_service] 完成 title=%s output_path=%s content_len=%d",
            preview_for_log(doc.title, 80),
            doc.output_path,
            len(doc.content),
        )
        return doc


class FeedbackPipeline:
    def __init__(
        self,
        classifier: FeedbackClassifier,
        bugfix_service: BugfixService,
        feature_service: FeatureService,
        doc_libraries: FirewallDocLibraries | None = None,
    ) -> None:
        self._classifier = classifier
        self._bugfix_service = bugfix_service
        self._feature_service = feature_service
        self.doc_libraries = doc_libraries

    def classify_feedback(self, request: FeedbackRequest) -> ClassificationResult:
        """仅执行分流判定（供 WebSocket 首包快速返回）。"""
        result = self._classifier.classify(request)
        logger.info(
            "[节点=pipeline.classify] feedback_type=%s reason=%s",
            result.feedback_type.value,
            preview_for_log(result.reason, 160),
        )
        return result

    def complete_bug_branch(
        self, request: FeedbackRequest, classification: ClassificationResult
    ) -> FeedbackOutcome:
        logger.info("[节点=pipeline.branch_async] -> bugfix")
        bug = self._bugfix_service.handle(request)
        logger.info("[节点=pipeline.exit_async] outcome=bug_record")
        return FeedbackOutcome(classification=classification, bug_record=bug)

    def complete_feature_branch(
        self, request: FeedbackRequest, classification: ClassificationResult
    ) -> FeedbackOutcome:
        logger.info("[节点=pipeline.branch_async] -> feature_doc")
        doc = self._feature_service.handle(request)
        logger.info("[节点=pipeline.exit_async] outcome=feature_doc")
        return FeedbackOutcome(classification=classification, feature_doc=doc)

    def finalize_after_classify(
        self, request: FeedbackRequest, result: ClassificationResult
    ) -> FeedbackOutcome:
        """在已得到分流结果的前提下走各分支，不再调用分类器。"""
        if result.feedback_type == FeedbackType.CONSULTATION:
            logger.info(
                "[节点=pipeline.branch] -> consultation (reply=classifier.reason, no consultation LLM)"
            )
            reply = LlmConsultationResponder.Reply(message="")
            logger.info("[节点=pipeline.exit] outcome=consultation_reply")
            return FeedbackOutcome(classification=result, consultation_reply=reply)
        if result.feedback_type == FeedbackType.BUG:
            return self.complete_bug_branch(request, result)
        if result.feedback_type == FeedbackType.FEATURE:
            return self.complete_feature_branch(request, result)
        logger.info("[节点=pipeline.exit] outcome=classification_only (unknown)")
        return FeedbackOutcome(classification=result)

    def handle_feedback(self, request: FeedbackRequest) -> FeedbackOutcome:
        logger.info(
            "[节点=pipeline.enter] user_id=%s submitted_at=%s content=%s",
            request.user_id,
            request.submitted_at,
            preview_for_log(request.content),
        )
        result = self.classify_feedback(request)
        return self.finalize_after_classify(request, result)

