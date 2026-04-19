from __future__ import annotations

import logging
import os
from dataclasses import dataclass

from openai import OpenAI

from agentic_pipeline.interfaces import ConsultationResponder
from agentic_pipeline.models import FeedbackRequest

from agentic_pipeline.providers.common import _log_preview
from agentic_pipeline.providers.llm_rate_limiter import (
    _LLM_QUEUE_FAIL_USER_MSG,
    _llm_rate_limiter,
)

logger = logging.getLogger(__name__)


class LlmConsultationResponder(ConsultationResponder):
    @dataclass(frozen=True)
    class Reply:
        message: str

    def __init__(self, model_name: str) -> None:
        self._model_name = model_name
        self._ark_api_key = os.getenv("ARK_API_KEY", "")
        self._ark_base_url = os.getenv(
            "ARK_BASE_URL", "https://ark.cn-beijing.volces.com/api/coding/v3"
        )

    def reply(self, request: FeedbackRequest) -> LlmConsultationResponder.Reply:
        logger.info(
            "[节点=consultation_responder] model=%s user_id=%s content=%s",
            self._model_name,
            request.user_id,
            _log_preview(request.content),
        )
        if not self._ark_api_key:
            return LlmConsultationResponder.Reply(
                message="未配置 ARK_API_KEY，暂时无法生成咨询回复。"
            )

        system_prompt = (
            "你是产品咨询助手。请直接回答用户本轮问题，"
            "给出清晰、可执行、简洁的中文指引。"
        )
        user_payload = request.content.strip() or "（空）"

        if not _llm_rate_limiter.acquire():
            logger.warning("[节点=consultation_responder] 路径=llm_queue_timeout")
            return LlmConsultationResponder.Reply(message=_LLM_QUEUE_FAIL_USER_MSG)
        try:
            client = OpenAI(api_key=self._ark_api_key, base_url=self._ark_base_url)
            completion = client.chat.completions.create(
                model=self._model_name,
                temperature=float(os.getenv("ARK_CONSULTATION_TEMPERATURE", "0.2")),
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_payload},
                ],
            )
            message = (completion.choices[0].message.content or "").strip()
            if not message:
                raise ValueError("empty consultation completion")
            return LlmConsultationResponder.Reply(message=message)
        except Exception as e:
            logger.warning(
                "[节点=consultation_responder] 路径=exception_fallback %s",
                type(e).__name__,
            )
            return LlmConsultationResponder.Reply(
                message="抱歉，当前咨询回复生成失败，请稍后重试。"
            )
