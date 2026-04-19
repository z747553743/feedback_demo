from __future__ import annotations

import logging
import os
from datetime import datetime
from pathlib import Path

from openai import OpenAI

from agentic_pipeline.interfaces import FeatureDocAgent
from agentic_pipeline.models import FeatureDoc, FeedbackRequest

from agentic_pipeline.providers.classifier_reference_docs import (
    _CLASSIFIER_DOC_RAG_TOP_K,
    _format_classifier_reference_docs,
)
from agentic_pipeline.providers.common import _log_preview
from agentic_pipeline.providers.firewall_doc_libraries import FirewallDocLibraries
from agentic_pipeline.providers.llm_rate_limiter import _llm_rate_limiter

logger = logging.getLogger(__name__)

_FEATURE_DOC_SYSTEM_PROMPT = """你是资深产品经理兼需求分析师。根据「用户反馈上下文」产出一份可直接进入评审的需求说明文档。

硬性要求：
1. 全文使用 GitHub Flavored Markdown，结构清晰，使用中文撰写。
2. 必须显式消化并体现上下文中的 user_id、submitted_at 与反馈正文；不得编造不存在的上线时间或承诺。
3. 文档须包含以下章节（若某节信息不足，写「待补充」并列出需要业务方确认的点）：
   - 文档信息（含需求标题、关联用户/提交时间摘要）
   - 背景与问题陈述
   - 目标与用户价值
   - 用户画像与典型场景（可含用户故事）
   - 需求范围（In Scope / Out of Scope）
   - 功能需求（分条、可验收）
   - 非功能需求与约束（性能、安全、兼容等，可写待确认）
   - 验收标准（Given-When-Then 或检查清单）
   - 风险与依赖
   - 开放问题
4. 文档首段标题名字为需求标题
5. 不要输出 JSON、YAML 或 XML；不要用 HTML 标签包裹正文。
6. 除文档内必要的行内代码或示例外，不要用 Markdown 代码围栏包裹整篇文档。
7. 若上下文中提供「参考文档-产品介绍」「参考文档-用户指南」检索片段，应据此对齐需求表述与现有产品能力/口径；与文档冲突处勿臆断，标为待确认或开放问题。"""


def _strip_outer_markdown_fence(text: str) -> str:
    """若模型把整篇文档包在 ``` / ```markdown 中，去掉外层围栏。"""
    t = text.strip()
    if not t.startswith("```"):
        return t
    lines = t.split("\n")
    if not lines:
        return t
    lines = lines[1:]
    while lines and lines[-1].strip() == "```":
        lines = lines[:-1]
    return "\n".join(lines).strip()


def _extract_feature_doc_title(md: str, fallback: str) -> str:
    for raw in md.splitlines():
        line = raw.strip()
        if line.startswith("# "):
            return line[2:].strip()[:200]
        if line.startswith("#") and len(line) > 1 and line[1] != "#":
            return line.lstrip("#").strip()[:200]
    one = " ".join(fallback.split())
    return (one[:80] if one else "需求文档").strip()


def _feature_not_supported_message(feature_name: str) -> str:
    feature = feature_name.strip() or "新产品功能需求"
    return f"您说的功能《{feature}》已记录到系统，我们会尽快提上日程，敬请期待！"


class SubAgentFeatureDocGenerator(FeatureDocAgent):
    def __init__(
        self,
        output_dir: Path,
        model_name: str,
        doc_libraries: FirewallDocLibraries | None = None,
    ) -> None:
        self._output_dir = output_dir
        self._model_name = model_name
        self._doc_libraries = doc_libraries
        self._ark_api_key = os.getenv("ARK_API_KEY", "")
        self._ark_base_url = os.getenv(
            "ARK_BASE_URL", "https://ark.cn-beijing.volces.com/api/coding/v3"
        )
        self._resolved_model = os.getenv("ARK_MODEL") or self._model_name

    def _fallback_doc(self, request: FeedbackRequest, note: str) -> str:
        safe_title = request.content.strip().split("\n")[0][:40] or "new_feature"
        return (
            f"# Feature 需求分析草案（离线/降级）\n\n"
            f"> {note}\n\n"
            f"## 模型信息\n"
            f"- configured_model={self._model_name}\n"
            f"- resolved_model={self._resolved_model}\n\n"
            f"## 用户反馈上下文\n"
            f"- user_id: `{request.user_id}`\n"
            f"- submitted_at: `{request.submitted_at}`\n\n"
            f"### 反馈正文\n\n{request.content}\n\n"
            f"## 建议补充\n"
            f"- 用户价值与成功指标\n"
            f"- 核心场景与边界\n"
            f"- 验收标准与依赖\n"
        )

    def generate_doc(self, request: FeedbackRequest) -> FeatureDoc:
        logger.info(
            "[节点=feature_doc_generator] model=%s user_id=%s content=%s",
            self._resolved_model,
            request.user_id,
            _log_preview(request.content),
        )
        self._output_dir.mkdir(parents=True, exist_ok=True)
        fb_line = request.content.strip().split("\n")[0][:40] or "new_feature"
        feature_name = request.content.strip().split("\n")[0]
        user_message = _feature_not_supported_message(feature_name)
        timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
        file_name = f"feature_{timestamp}.md"
        output_path = self._output_dir / file_name

        full_dialogue = request.conversation_history.strip() or "（暂无历史对话记录）"
        retrieval_query = "\n\n".join(
            p
            for p in (
                (request.conversation_history or "").strip(),
                (request.content or "").strip(),
            )
            if p
        )
        ref_docs = _format_classifier_reference_docs(
            retrieval_query=retrieval_query,
            doc_libraries=self._doc_libraries,
            top_k=_CLASSIFIER_DOC_RAG_TOP_K,
        )
        user_body = (
            "请基于以下「用户反馈上下文」撰写需求文档正文，必须充分参考“当前用户与客服的所有对话记录”。\n\n"
            "## 用户反馈上下文\n\n"
            f"- **user_id**: {request.user_id}\n"
            f"- **submitted_at**: {request.submitted_at}\n\n"
            "### 当前用户与客服的所有对话记录\n\n"
            f"{full_dialogue}\n\n"
            "### 反馈正文\n\n"
            f"{request.content.strip() or '（空）'}\n"
        )
        if ref_docs:
            user_payload = (
                "【参考文档】（产品介绍与用户指南向量检索片段，供对齐产品事实与操作口径）\n"
                + ref_docs
                + "\n\n---\n\n"
                + user_body
            )
        else:
            user_payload = user_body

        if not self._ark_api_key:
            content = self._fallback_doc(
                request, "未配置 ARK_API_KEY，无法调用 Doubao；以下为占位草案。"
            )
            title = _extract_feature_doc_title(content, fb_line)
            output_path.write_text(content, encoding="utf-8")
            doc = FeatureDoc(title=title, content=user_message, output_path=str(output_path))
            logger.warning(
                "[节点=feature_doc_generator] 路径=fallback_no_api_key path=%s",
                doc.output_path,
            )
            return doc

        if not _llm_rate_limiter.acquire():
            logger.warning("[节点=feature_doc_generator] 路径=llm_queue_timeout")
            content = self._fallback_doc(
                request,
                "大模型调用排队超过时限，请稍后再试。（已生成占位草案）",
            )
            title = _extract_feature_doc_title(content, fb_line)
            output_path.write_text(content, encoding="utf-8")
            doc = FeatureDoc(title=title, content=user_message, output_path=str(output_path))
            return doc

        try:
            client = OpenAI(api_key=self._ark_api_key, base_url=self._ark_base_url)
            completion = client.chat.completions.create(
                model=self._resolved_model,
                temperature=float(os.getenv("ARK_FEATURE_DOC_TEMPERATURE", "0.3")),
                messages=[
                    {"role": "system", "content": _FEATURE_DOC_SYSTEM_PROMPT},
                    {"role": "user", "content": user_payload},
                ],
            )
            raw = (completion.choices[0].message.content or "").strip()
            if not raw:
                raise ValueError("empty completion")
            content = _strip_outer_markdown_fence(raw)
            title = _extract_feature_doc_title(content, fb_line)
            # 文首附可追溯元信息（不改变模型主体章节结构）
            header = (
                f"<!-- generated_by=doubao source_model={self._resolved_model} "
                f"user_id={request.user_id} submitted_at={request.submitted_at} -->\n\n"
            )
            full_content = header + content
            output_path.write_text(full_content, encoding="utf-8")
            doc = FeatureDoc(title=title, content=user_message, output_path=str(output_path))
            logger.info(
                "[节点=feature_doc_generator] 路径=doubao_md path=%s title=%s",
                doc.output_path,
                _log_preview(doc.title, 80),
            )
            return doc
        except Exception as e:
            content = self._fallback_doc(
                request,
                f"调用 Doubao 失败（{type(e).__name__}），已降级为占位草案。",
            )
            title = _extract_feature_doc_title(content, fb_line)
            output_path.write_text(content, encoding="utf-8")
            doc = FeatureDoc(title=title, content=user_message, output_path=str(output_path))
            logger.warning(
                "[节点=feature_doc_generator] 路径=exception_fallback %s path=%s",
                type(e).__name__,
                doc.output_path,
            )
            return doc
