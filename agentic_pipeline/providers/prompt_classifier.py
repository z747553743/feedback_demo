from __future__ import annotations

import json
import logging
import os
from typing import Any

from openai import OpenAI

from agentic_pipeline.interfaces import FeedbackClassifier
from agentic_pipeline.models import (
    ClassificationResult,
    FeedbackRequest,
    FeedbackType,
)

from agentic_pipeline.providers.classifier_reference_docs import (
    _CLASSIFIER_DOC_RAG_TOP_K,
    _format_classifier_reference_docs,
)
from agentic_pipeline.providers.common import _log_preview
from agentic_pipeline.providers.firewall_doc_libraries import FirewallDocLibraries
from agentic_pipeline.providers.llm_rate_limiter import (
    _LLM_QUEUE_FAIL_USER_MSG,
    _llm_rate_limiter,
)

logger = logging.getLogger(__name__)

# 分类器 LLM 输出 JSON 的 JSON Schema（写入 system prompt，与 response_format=json_object 一致）
_CLASSIFIER_OUTPUT_JSON_SCHEMA: dict[str, Any] = {
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "title": "FeedbackClassification",
    "type": "object",
    "additionalProperties": False,
    "required": ["feedback_type", "reason"],
    "properties": {
        "feedback_type": {
            "type": "string",
            "enum": ["consultation", "bug", "feature"],
            "description": (
                "consultation：产品咨询或信息不足时的兜底；"
                "bug：缺陷/异常/不符合规格；"
                "feature：新增能力或改进需求"
            ),
        },
        "reason": {
            "type": "string",
            "minLength": 1,
            "description": (
                "面向用户的说明：客服式回复、bug/需求摘要；"
                "若为 consultation 且信息不足，写明需用户补充的要点"
            ),
        },
    },
}


class PromptClassifier(FeedbackClassifier):
    def __init__(
        self,
        model_name: str,
        doc_libraries: FirewallDocLibraries | None = None,
    ) -> None:
        self._model_name = model_name
        self._doc_libraries = doc_libraries
        self._ark_api_key = os.getenv("ARK_API_KEY", "")
        self._ark_base_url = os.getenv("ARK_BASE_URL", "https://ark.cn-beijing.volces.com/api/coding/v3")

    def _keyword_fallback(self, request: FeedbackRequest) -> ClassificationResult:
        text = request.content.lower()
        bug_keywords = ("bug", "报错", "异常", "崩溃", "失败", "错误", "不能", "无法")
        feature_keywords = ("建议", "希望", "新增", "feature", "需求", "优化", "增加")
        consultation_keywords = ("怎么", "如何", "help", "教程", "使用", "why", "是什么")

        if any(token in text for token in bug_keywords):
            return ClassificationResult(
                feedback_type=FeedbackType.BUG,
                reason=f"fallback by keyword rules via {self._model_name}",
            )
        if any(token in text for token in feature_keywords):
            return ClassificationResult(
                feedback_type=FeedbackType.FEATURE,
                reason=f"fallback by keyword rules via {self._model_name}",
            )
        if any(token in text for token in consultation_keywords):
            return ClassificationResult(
                feedback_type=FeedbackType.CONSULTATION,
                reason=f"fallback by keyword rules via {self._model_name}",
            )
        return ClassificationResult(
            feedback_type=FeedbackType.CONSULTATION,
            reason=f"fallback default consultation via {self._model_name}",
        )

    def classify(self, request: FeedbackRequest) -> ClassificationResult:
        logger.info(
            "[节点=classifier] 输入 model=%s user_id=%s content=%s history_len=%d",
            self._model_name,
            request.user_id,
            _log_preview(request.content),
            len(request.conversation_history or ""),
        )
        if not self._ark_api_key:
            out = self._keyword_fallback(request)
            logger.info(
                "[节点=classifier] 路径=keyword_fallback -> %s reason=%s",
                out.feedback_type.value,
                _log_preview(out.reason, 120),
            )
            return out

        system_prompt = (
            """你是公司产品负责响应用户反馈的客服，负责判断用户的诉求并分流，根据用户消息中的【参考文档-产品介绍】【参考文档-用户指南】（若有）与完整对话语境做判断，
采用引导式沟通；请优先用参考文档中的产品事实辅助区分咨询/缺陷/需求。


## 工作方式

1. 用户可能多轮补充信息：请阅读【此前对话记录】与【本轮用户输入】，理解诉求演变；
在信息不足时，你不只负责类型判断，还应像一线客服一样通过追问澄清。

2. 仅当已掌握足以区分下述三类的关键信息时，才将 feedback_type 标为 bug 或 feature。

3. 若仍缺关键信息（例如：故障现象/复现步骤/期望能力/使用场景/与产品规格的对比未说清），
**必须**输出 feedback_type=consultation，表示暂按「产品咨询」路径处理；
reason 中写出需要用户补充的信息内容。

4. 信息未收集完成前，统一视为产品咨询场景，收集完成后即归类为 bug/feature。


## 三类定义

- consultation：产品使用咨询、操作指导、概念说明；
或信息不足以定性为缺陷/需求时的**统一兜底**。

- bug：用户反馈的内容可判断为功能不可用、系统异常、报错、崩溃，或功能不符合描述中的其中一种问题。需要收集用户反馈的具体功能以及问题现象，收集完整后即可完成判断。

- feature：用户的诉求未能在产品介绍和用户指南中找到，可判断为明确的新增能力、改进建议、产品需求（非单纯「怎么用」）。需要收集用户具体的诉求，以及期望达成的效果后即可完成判断。


## 输出

只输出一个 JSON 对象，不要其它文字、不要 Markdown 代码块。
该对象必须满足下列 JSON Schema（字段含义以 schema 内 description 为准）：
"""
            + json.dumps(_CLASSIFIER_OUTPUT_JSON_SCHEMA, ensure_ascii=False, indent=2)
        )

        hist = (request.conversation_history or "").strip()
        user_payload_parts: list[str] = []
        if hist:
            user_payload_parts.append(
                "【此前对话记录】（按时间顺序，含用户原话与当时系统侧分类摘要）\n" + hist
            )
        user_payload_parts.append("【本轮用户输入】\n" + request.content.strip())
        user_payload = "\n\n".join(user_payload_parts)

        ref_docs = _format_classifier_reference_docs(
            retrieval_query=request.content.strip(),
            doc_libraries=self._doc_libraries,
            top_k=_CLASSIFIER_DOC_RAG_TOP_K,
        )
        if ref_docs:
            user_payload = "【参考文档】\n" + ref_docs + "\n\n---\n\n" + user_payload
        logger.info(
            "[节点=classifier] user_payload -> %s",
            user_payload,
        )
        if not _llm_rate_limiter.acquire():
            logger.warning("[节点=classifier] 路径=llm_queue_timeout")
            return ClassificationResult(
                feedback_type=FeedbackType.CONSULTATION,
                reason=_LLM_QUEUE_FAIL_USER_MSG,
            )
        try:
            client = OpenAI(api_key=self._ark_api_key, base_url=self._ark_base_url)
            completion = client.chat.completions.create(
                model=self._model_name,
                temperature=0,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_payload},
                ],
                response_format={"type": "json_object"},
            )
            content = completion.choices[0].message.content or "{}"
            payload = json.loads(content)
            feedback_type_raw = str(payload.get("feedback_type", "")).strip().lower()
            reason = str(payload.get("reason", "")).strip() or f"classified by {self._model_name}"

            mapping = {
                "consultation": FeedbackType.CONSULTATION,
                "bug": FeedbackType.BUG,
                "feature": FeedbackType.FEATURE,
            }
            feedback_type = mapping.get(feedback_type_raw)
            if feedback_type is None:
                out = self._keyword_fallback(request)
                logger.info(
                    "[节点=classifier] 路径=invalid_type_fallback -> %s",
                    out.feedback_type.value,
                )
                return out

            out = ClassificationResult(feedback_type=feedback_type, reason=reason)
            logger.info(
                "[节点=classifier] 路径=llm_json -> %s reason=%s",
                out.feedback_type.value,
                _log_preview(out.reason, 120),
            )
            return out
        except Exception as e:
            out = self._keyword_fallback(request)
            logger.warning(
                "[节点=classifier] 路径=exception_fallback %s -> %s",
                type(e).__name__,
                out.feedback_type.value,
            )
            return out
