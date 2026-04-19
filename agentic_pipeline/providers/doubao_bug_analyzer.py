from __future__ import annotations

import json
import logging
import os

from llama_index.core import Settings
from llama_index.core.prompts import PromptTemplate, PromptType

from agentic_pipeline.interfaces import BugAnalyzer
from agentic_pipeline.models import BugRecord, FeedbackRequest

from agentic_pipeline.providers.common import _log_preview
from agentic_pipeline.providers.llama_index_code_retriever import LlamaIndexCodeRetriever
from agentic_pipeline.providers.llm_rate_limiter import _llm_rate_limiter
from agentic_pipeline.providers.volc_ark_openai_like import VolcArkOpenAILike

logger = logging.getLogger(__name__)

_BUG_ANALYSIS_TEXT_QA_TMPL = (
    "你是资深后端/全栈工程师，根据用户反馈与检索到的代码片段做 bug 分析。\n"
    "只输出 JSON，不要 Markdown、不要额外说明。字段含义：\n"
    "- title：简短 bug 标题（中文，不超过 50 字）\n"
    "- summary：问题复述与影响（中文）\n"
    "- hypothesis：最可能原因（结合代码片段时要引用文件路径）（中文）\n"
    "- suggested_fix：修复思路或排查步骤（中文）\n"
    "- severity：必须是 P0、P1、P2 之一，按下面规则择一（只能输出这三个大写字母串）：\n"
    "  · P0：阻塞系统主功能（核心流程无法完成、主能力不可用、大面积不可用等）\n"
    "  · P1：偶发问题，或影响非主要功能（功能性缺陷但非主路径阻断；非「仅样式」类）\n"
    "  · P2：偶发且对非主要功能影响轻微，或简单样式/排版/配色/文案展示类问题\n"
    "JSON 示例："
    '{"title":"","summary":"","hypothesis":"","suggested_fix":"","severity":"P1"}\n\n'
    "以下为 LlamaIndex 检索到的相关代码片段：\n"
    "---------------------\n"
    "{context_str}\n"
    "---------------------\n\n"
    "用户侧上下文（含多轮对话摘要与当前反馈，请综合判断）：\n{query_str}\n"
)


def _normalize_bug_severity(raw: str) -> str:
    """将模型或历史输出统一为 P0 / P1 / P2。"""
    s = (raw or "").strip()
    if not s:
        return "P2"
    u = s.upper()
    if u in ("P0", "P1", "P2"):
        return u
    low = s.lower()
    if low in ("high", "critical", "blocker", "severe"):
        return "P0"
    if low in ("medium", "med", "moderate"):
        return "P1"
    if low in ("low", "minor", "trivial", "cosmetic"):
        return "P2"
    return "P2"


class DoubaoBugAnalyzer(BugAnalyzer):
    def __init__(self, model_name: str, code_retriever: LlamaIndexCodeRetriever) -> None:
        self._model_name = model_name
        self._code_retriever = code_retriever
        self._ark_api_key = os.getenv("ARK_API_KEY", "")
        self._ark_base_url = os.getenv("ARK_BASE_URL", "https://ark.cn-beijing.volces.com/api/coding/v3")
        self._llm: VolcArkOpenAILike | None = None
        self._resolved_model = os.getenv("ARK_MODEL") or self._model_name
        if self._ark_api_key:
            self._llm = VolcArkOpenAILike(
                model=self._resolved_model,
                api_key=self._ark_api_key,
                api_base=self._ark_base_url,
                temperature=float(os.getenv("ARK_TEMPERATURE", "0.1")),
                timeout=float(os.getenv("ARK_TIMEOUT", "6000")),
            )
            Settings.llm = self._llm

    @staticmethod
    def _user_ack_detail(bug_summary: str) -> str:
        s = bug_summary.strip() or "您的反馈"
        return f"您反馈的功能问题《{s}》我们已收到，会尽快解决，谢谢！"

    @staticmethod
    def _bug_analysis_query_text(request: FeedbackRequest) -> str:
        """供 bug 检索+生成共用：完整会话摘要 + 当前条反馈，避免只把本轮正文传给模型。"""
        hist = (request.conversation_history or "").strip()
        current = request.content.strip() or "(空反馈)"
        if not hist:
            return current
        return (
            "【此前用户与系统/客服的多轮对话】\n"
            f"{hist}\n\n"
            "【当前用户反馈】\n"
            f"{current}"
        )

    def _fallback_record(
        self, request: FeedbackRequest, retrieved_chunk_count: int = 0
    ) -> BugRecord:
        short_content = request.content.strip().replace("\n", " ")
        title = short_content[:40] if short_content else "未命名问题"
        detail_lines = [
            f"source_model={self._resolved_model}",
            "severity=P2",
            f"user_feedback={request.content}",
            f"retrieved_chunks={retrieved_chunk_count}",
        ]
        internal = "\n".join(detail_lines)
        return BugRecord(
            user_id=request.user_id,
            submitted_at=request.submitted_at,
            title=title,
            detail=self._user_ack_detail(title),
            internal_detail=internal,
            severity="P2",
        )

    def analyze(self, request: FeedbackRequest) -> BugRecord:
        logger.info(
            "[节点=bug_analyzer.analyze] model=%s user_id=%s feedback=%s (路径=as_query_engine 与检索一体)",
            self._resolved_model,
            request.user_id,
            _log_preview(request.content),
        )
        if not self._ark_api_key or self._llm is None:
            rec = self._fallback_record(request, 0)
            logger.info(
                "[节点=bug_analyzer.analyze] 路径=fallback_no_api title=%s",
                _log_preview(rec.title, 80),
            )
            return rec

        try:
            qa_llm = self._llm.model_copy(
                update={
                    "additional_kwargs": {
                        **dict(self._llm.additional_kwargs),
                        "response_format": {"type": "json_object"},
                    }
                }
            )
            text_qa_template = PromptTemplate(
                _BUG_ANALYSIS_TEXT_QA_TMPL,
                prompt_type=PromptType.QUESTION_ANSWER,
            )
            query_engine = self._code_retriever.as_bug_query_engine(
                llm=qa_llm,
                text_qa_template=text_qa_template,
            )
            if query_engine is None:
                rec = self._fallback_record(request, 0)
                logger.info(
                    "[节点=bug_analyzer.analyze] 路径=fallback_no_index title=%s",
                    _log_preview(rec.title, 80),
                )
                return rec

            user_query = self._bug_analysis_query_text(request)
            if not _llm_rate_limiter.acquire():
                logger.warning("[节点=bug_analyzer.analyze] 路径=llm_queue_timeout")
                rec = self._fallback_record(request, 0)
                return rec
            response = query_engine.query(user_query)
            n_chunks = len(response.source_nodes or [])
            raw = response.response or "{}"
            payload = json.loads(raw)
            title = str(payload.get("title", "")).strip() or self._fallback_record(
                request, n_chunks
            ).title
            summary = str(payload.get("summary", "")).strip()
            hypothesis = str(payload.get("hypothesis", "")).strip()
            suggested_fix = str(payload.get("suggested_fix", "")).strip()
            severity = _normalize_bug_severity(str(payload.get("severity", "")))
            internal_detail = "\n".join(
                [
                    f"source_model={self._resolved_model}",
                    f"severity={severity}",
                    f"user_feedback={request.content}",
                    f"retrieved_chunks={n_chunks}",
                    "--- 模型分析 ---",
                    f"summary={summary}",
                    f"hypothesis={hypothesis}",
                    f"suggested_fix={suggested_fix}",
                ]
            )
            bug_summary = summary or title
            rec = BugRecord(
                user_id=request.user_id,
                submitted_at=request.submitted_at,
                title=title,
                detail=self._user_ack_detail(bug_summary),
                internal_detail=internal_detail,
                severity=severity,
            )
            logger.info(
                "[节点=bug_analyzer.analyze] 路径=llm_json severity=%s title=%s",
                severity,
                _log_preview(title, 80),
            )
            return rec
        except Exception as e:
            rec = self._fallback_record(request, 0)
            logger.warning(
                "[节点=bug_analyzer.analyze] 路径=exception_fallback %s title=%s",
                type(e).__name__,
                _log_preview(rec.title, 80),
            )
            return rec
