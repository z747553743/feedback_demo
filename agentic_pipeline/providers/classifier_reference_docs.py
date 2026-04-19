from __future__ import annotations

import logging
import os
from llama_index.core.indices.base import BaseIndex

from agentic_pipeline.providers.common import _log_preview
from agentic_pipeline.providers.firewall_doc_libraries import FirewallDocLibraries

logger = logging.getLogger(__name__)

# 反馈分类 LLM 引用产品介绍 / 用户指南向量检索条数（各取前 K）
_CLASSIFIER_DOC_RAG_TOP_K = int(os.getenv("CLASSIFIER_DOC_RAG_TOP_K", "3"))


def _retrieve_markdown_index_chunks(
    index: BaseIndex | None,
    query: str,
    top_k: int,
    log_label: str,
) -> list[tuple[float | None, str]]:
    """从产品/用户指南向量索引检索片段，返回 (score, text) 列表（已按相关度排序）。"""
    q = query.strip()
    if index is None:
        logger.debug(
            "[节点=classifier.doc_rag] label=%s skipped reason=no_index",
            log_label,
        )
        return []
    if not q:
        logger.debug(
            "[节点=classifier.doc_rag] label=%s skipped reason=empty_query",
            log_label,
        )
        return []
    try:
        retriever = index.as_retriever(similarity_top_k=top_k)
        nodes = retriever.retrieve(q)
    except Exception as e:
        logger.warning(
            "[节点=classifier.doc_rag] 检索失败 label=%s %s",
            log_label,
            type(e).__name__,
        )
        return []
    out: list[tuple[float | None, str]] = []
    for nws in nodes:
        body = nws.node.get_content().strip()
        if not body:
            continue
        raw_score = getattr(nws, "score", None)
        score: float | None
        if isinstance(raw_score, (int, float)):
            score = float(raw_score)
        else:
            score = None
        out.append((score, body))
    logger.info(
        "[节点=classifier.doc_rag] label=%s query_preview=%s chunk_count=%d top_k=%d",
        log_label,
        _log_preview(q, 160),
        len(out),
        top_k,
    )
    for rank, (sc, text) in enumerate(out, start=1):
        sc_s = f"{sc:.4f}" if sc is not None else "n/a"
        logger.info(
            "[节点=classifier.doc_rag] label=%s rank=%d score=%s text_preview=%s",
            log_label,
            rank,
            sc_s,
            _log_preview(text, 500),
        )
    return out


def _format_classifier_reference_docs(
    *,
    retrieval_query: str,
    doc_libraries: FirewallDocLibraries | None,
    top_k: int,
) -> str:
    """拼接分类用参考文档块（产品介绍 + 用户指南各 top_k 条）。"""
    if doc_libraries is None:
        return ""
    sections: list[str] = []

    product_hits = _retrieve_markdown_index_chunks(
        doc_libraries.product_index,
        retrieval_query,
        top_k,
        "product_intro",
    )
    if product_hits:
        lines = [
            f"【参考文档-产品介绍】向量检索相关度前 {len(product_hits)} 条（已按相关度排序）"
        ]
        for i, (sc, text) in enumerate(product_hits, start=1):
            head = f"[{i}]"
            if sc is not None:
                head += f" score={sc:.4f}"
            lines.append(f"{head}\n{text}")
        sections.append("\n".join(lines))

    guide_hits = _retrieve_markdown_index_chunks(
        doc_libraries.user_guide_index,
        retrieval_query,
        top_k,
        "user_guide",
    )
    if guide_hits:
        lines = [
            f"【参考文档-用户指南】向量检索相关度前 {len(guide_hits)} 条（已按相关度排序）"
        ]
        for i, (sc, text) in enumerate(guide_hits, start=1):
            head = f"[{i}]"
            if sc is not None:
                head += f" score={sc:.4f}"
            lines.append(f"{head}\n{text}")
        sections.append("\n".join(lines))

    if not sections:
        return ""
    return "\n\n".join(sections)
