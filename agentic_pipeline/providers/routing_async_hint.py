from __future__ import annotations

from agentic_pipeline.models import FeedbackType


def routing_async_hint(feedback_type: FeedbackType) -> str:
    """分流为 bug / feature 后，在首条客服回复之后追加的异步处理提示（WebSocket 首包展示用）。"""
    if feedback_type == FeedbackType.BUG:
        return "正在结合代码库为您做详细分析，请稍候…"
    if feedback_type == FeedbackType.FEATURE:
        return "正在为您起草需求说明文档，请稍候…"
    return ""
