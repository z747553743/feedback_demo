from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
import shutil
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

from llama_index.core import (
    Document,
    Settings,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core.indices.base import BaseIndex
from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.base.llms.types import LLMMetadata, MessageRole
from llama_index.core.bridge.pydantic import Field, PrivateAttr
from llama_index.core.node_parser import CodeSplitter, SentenceSplitter
from llama_index.core.prompts import PromptTemplate, PromptType
from llama_index.core.readers.file.base import SimpleDirectoryReader
from llama_index.core.response_synthesizers.type import ResponseMode
from llama_index.llms.openai import OpenAI as LlamaOpenAI
from llama_index.llms.openai.utils import openai_modelname_to_contextsize

from ollama import Client
from openai import OpenAI

from agentic_pipeline.config import PipelineConfig
from agentic_pipeline.interfaces import (
    BugAnalyzer,
    BugStorage,
    CodeRetriever,
    ConsultationResponder,
    FeatureDocAgent,
    FeedbackClassifier,
)
from agentic_pipeline.models import (
    BugRecord,
    ClassificationResult,
    FeatureDoc,
    FeedbackRequest,
    FeedbackType,
)

logger = logging.getLogger(__name__)


def routing_async_hint(feedback_type: FeedbackType) -> str:
    """分流为 bug / feature 后，在首条客服回复之后追加的异步处理提示（WebSocket 首包展示用）。"""
    if feedback_type == FeedbackType.BUG:
        return "正在结合代码库为您做详细分析，请稍候…"
    if feedback_type == FeedbackType.FEATURE:
        return "正在为您起草需求说明文档，请稍候…"
    return ""


# 全局大模型调用排队：默认 2 QPS；排队（含等待前置槽位）总超时默认 20s
_ARK_LLM_QPS = float(os.getenv("ARK_LLM_QPS", "2"))
_ARK_LLM_QUEUE_TIMEOUT_S = float(os.getenv("ARK_LLM_QUEUE_TIMEOUT_S", "20"))


class _GlobalLlmRateLimiter:
    """线程安全的全局速率限制：按「启动间隔」将请求均匀到不超过 qps。"""

    def __init__(self, qps: float, queue_timeout_s: float) -> None:
        self._interval = (1.0 / qps) if qps > 0 else 0.0
        self._queue_timeout_s = queue_timeout_s
        self._lock = threading.Lock()
        self._next_slot_monotonic = 0.0

    def acquire(self, timeout_s: float | None = None) -> bool:
        """获得一次调用许可前阻塞等待；若在 timeout 内无法排到队则返回 False。"""
        if self._interval <= 0:
            return True
        limit = self._queue_timeout_s if timeout_s is None else timeout_s
        deadline = time.monotonic() + limit
        with self._lock:
            now = time.monotonic()
            start = max(self._next_slot_monotonic, now)
            if start > deadline:
                return False
            self._next_slot_monotonic = start + self._interval
            sleep_s = start - now
        if sleep_s > 0:
            time.sleep(sleep_s)
        return True


_llm_rate_limiter = _GlobalLlmRateLimiter(_ARK_LLM_QPS, _ARK_LLM_QUEUE_TIMEOUT_S)

_LLM_QUEUE_FAIL_USER_MSG = "大模型遇到了问题，请稍后再试。"


def _log_preview(text: str, max_len: int = 200) -> str:
    one = " ".join(text.split())
    if len(one) <= max_len:
        return one
    return one[: max_len - 1] + "…"


def _feature_not_supported_message(feature_name: str) -> str:
    feature = feature_name.strip() or "新产品功能需求"
    return f"您说的功能《{feature}》已记录到系统，我们会尽快提上日程，敬请期待！"

_CODE_FILE_SUFFIXES = frozenset(
    {".py", ".ts", ".tsx", ".js", ".jsx", ".java", ".go", ".rs", ".mod", ".sum"}
)
_INDEX_FINGERPRINT_FILE = "codebase_fingerprint.txt"
# 与下方 VectorStoreIndex + SentenceSplitter 一致；写入指纹，避免切分策略变更后仍误用旧向量缓存
_INDEX_CHUNK_SIZE = int(os.getenv("CODE_INDEX_CHUNK_SIZE", "1536"))
_INDEX_CHUNK_OVERLAP = int(os.getenv("CODE_INDEX_CHUNK_OVERLAP", "200"))
# 与 script.py get_or_create_index 中 vector_store_candidates 一致（优先探测）
_LLAMA_VECTOR_STORE_CANDIDATES = (
    "vector_store.json",
    "default__vector_store.json",
    "image__vector_store.json",
)
_LLAMA_VECTOR_STORE_SUFFIX = "vector_store.json"
_DOC_INDEX_FINGERPRINT_FILE = "doc_source_fingerprint.txt"
_DOC_CHUNK_SIZE = int(os.getenv("DOC_INDEX_CHUNK_SIZE", "1024"))
_DOC_CHUNK_OVERLAP = int(os.getenv("DOC_INDEX_CHUNK_OVERLAP", "128"))
# 反馈分类 LLM 引用产品介绍 / 用户指南向量检索条数（各取前 K）
_CLASSIFIER_DOC_RAG_TOP_K = int(os.getenv("CLASSIFIER_DOC_RAG_TOP_K", "3"))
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
_SUFFIX_TO_TREE_SITTER_LANGUAGE = {
    ".py": "python",
    ".ts": "typescript",
    ".tsx": "tsx",
    ".js": "javascript",
    ".jsx": "javascript",
    ".java": "java",
    ".go": "go",
    ".rs": "rust",
}

_SKIP_DIR_NAMES = frozenset(
    {
        ".git",
        ".venv",
        "venv",
        "node_modules",
        "__pycache__",
        ".idea",
        ".mypy_cache",
        "dist",
        "build",
        ".tox",
    }
)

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


def _llama_persist_bundle_ready(cache_dir: Path) -> tuple[bool, str]:
    """
    与 script.py get_or_create_index 中 has_persisted_index 判定一致：
    isdir + docstore + index_store +（候选向量文件名 或 目录内任意 *vector_store.json）。
    返回 (是否可尝试 load_index_from_storage, 说明或已发现的向量文件名列表)。
    """
    persist_dir = str(cache_dir.resolve())
    if not os.path.isdir(persist_dir):
        return False, "persist_dir 不是目录或不存在"

    docstore_path = os.path.join(persist_dir, "docstore.json")
    index_store_path = os.path.join(persist_dir, "index_store.json")

    has_vector_store = any(
        os.path.exists(os.path.join(persist_dir, name))
        for name in _LLAMA_VECTOR_STORE_CANDIDATES
    )
    if not has_vector_store:
        try:
            names = os.listdir(persist_dir)
        except OSError as e:
            return False, f"列出 persist 目录失败 {type(e).__name__}"
        has_vector_store = any(
            file_name.endswith(_LLAMA_VECTOR_STORE_SUFFIX) for file_name in names
        )

    has_persisted_index = (
        os.path.exists(docstore_path)
        and os.path.exists(index_store_path)
        and has_vector_store
    )
    if not has_persisted_index:
        missing: list[str] = []
        if not os.path.exists(docstore_path):
            missing.append("docstore.json")
        if not os.path.exists(index_store_path):
            missing.append("index_store.json")
        if not has_vector_store:
            missing.append(
                "vector_store.json|default__|image__ 或目录内 *vector_store.json"
            )
        return False, "缺少: " + "; ".join(missing)

    try:
        names = os.listdir(persist_dir)
    except OSError:
        names = []
    vs_files = sorted(
        n for n in names if n.endswith(_LLAMA_VECTOR_STORE_SUFFIX)
    )
    return True, ",".join(vs_files)


@dataclass
class FirewallDocLibraries:
    """产品介绍与用户指南两套向量索引；源 .md 仅只读加载，持久化只写入 cache 目录。

    默认 None 表示尚未构建或加载失败；正常启动应由 build_firewall_doc_libraries 填入实例。
    """

    product_index: BaseIndex | None = None
    user_guide_index: BaseIndex | None = None


def _single_markdown_source_fingerprint(path: Path) -> str:
    if not path.is_file():
        return "missing"
    st = path.stat()
    return f"{path.name}:{st.st_mtime_ns}:{st.st_size}"


def _doc_vector_fingerprint(embedding_model: str, source_path: Path) -> str:
    return (
        f"{embedding_model}:"
        f"cs{_DOC_CHUNK_SIZE}:ov{_DOC_CHUNK_OVERLAP}:"
        f"{_single_markdown_source_fingerprint(source_path)}"
    )


def _try_load_doc_index_from_cache(
    cache_dir: Path,
    expected_fp: str,
    embedding_model: str,
    log_label: str,
) -> BaseIndex | None:
    ready, detail = _llama_persist_bundle_ready(cache_dir)
    if not ready:
        logger.info(
            "[节点=doc_index.%s] 本地缓存不完整，将尝试从 Markdown 只读构建 dir=%s detail=%s",
            log_label,
            cache_dir,
            detail,
        )
        return None
    fp_path = cache_dir / _DOC_INDEX_FINGERPRINT_FILE
    try:
        cached_fp = fp_path.read_text(encoding="utf-8").strip()
    except OSError:
        logger.info(
            "[节点=doc_index.%s] 无指纹文件，将尝试从 Markdown 只读构建 dir=%s",
            log_label,
            cache_dir,
        )
        return None
    if cached_fp != expected_fp:
        logger.info(
            "[节点=doc_index.%s] 指纹与当前源文件/参数不一致，将重建 dir=%s",
            log_label,
            cache_dir,
        )
        return None
    persist_dir = str(cache_dir.resolve())
    logger.info(
        "[节点=doc_index.%s] 从缓存加载索引（不读取源 Markdown）dir=%s vectors=%s",
        log_label,
        cache_dir,
        detail,
    )
    try:
        storage_context = StorageContext.from_defaults(persist_dir=persist_dir)
        embed_model = OllamaEmbedding(model_name=embedding_model)
        return load_index_from_storage(storage_context, embed_model=embed_model)
    except Exception as e:
        logger.warning(
            "[节点=doc_index.%s] 从缓存加载失败 %s dir=%s",
            log_label,
            type(e).__name__,
            cache_dir,
        )
        return None


def _build_doc_index_from_markdown_readonly(
    source_md: Path,
    cache_dir: Path,
    embedding_model: str,
    fp: str,
    log_label: str,
) -> BaseIndex | None:
    """仅读取 source_md 内容建索引；不向源文件写入任何内容。"""
    if not source_md.is_file():
        logger.warning(
            "[节点=doc_index.%s] 源 Markdown 不存在，跳过建索引 path=%s",
            log_label,
            source_md,
        )
        return None
    if cache_dir.is_dir():
        shutil.rmtree(cache_dir, ignore_errors=True)
    try:
        text = source_md.read_text(encoding="utf-8")
    except OSError as e:
        logger.warning(
            "[节点=doc_index.%s] 读取 Markdown 失败 %s path=%s",
            log_label,
            type(e).__name__,
            source_md,
        )
        return None
    documents = [
        Document(
            text=text,
            metadata={"file_path": str(source_md.resolve())},
        )
    ]
    splitter = SentenceSplitter(
        chunk_size=_DOC_CHUNK_SIZE,
        chunk_overlap=_DOC_CHUNK_OVERLAP,
    )
    nodes = splitter.get_nodes_from_documents(documents, show_progress=False)
    if not nodes:
        logger.warning(
            "[节点=doc_index.%s] 切分后无节点 path=%s",
            log_label,
            source_md,
        )
        return None
    cache_dir.mkdir(parents=True, exist_ok=True)
    embed_model = OllamaEmbedding(model_name=embedding_model)
    index = VectorStoreIndex(
        nodes=nodes,
        embed_model=embed_model,
        show_progress=False,
    )
    index.storage_context.persist(persist_dir=str(cache_dir.resolve()))
    (cache_dir / _DOC_INDEX_FINGERPRINT_FILE).write_text(fp, encoding="utf-8")
    logger.info(
        "[节点=doc_index.%s] 索引已构建并持久化（源文件未修改）dir=%s nodes=%d",
        log_label,
        cache_dir,
        len(nodes),
    )
    return index


def ensure_markdown_vector_index(
    *,
    source_md: Path,
    cache_dir: Path,
    embedding_model: str,
    log_label: str,
) -> BaseIndex | None:
    """缓存完整且指纹一致时仅从磁盘加载；否则只读 source_md 后重建并写入 cache_dir。"""
    fp = _doc_vector_fingerprint(embedding_model, source_md)
    loaded = _try_load_doc_index_from_cache(
        cache_dir, fp, embedding_model, log_label
    )
    if loaded is not None:
        return loaded
    return _build_doc_index_from_markdown_readonly(
        source_md, cache_dir, embedding_model, fp, log_label
    )


def build_firewall_doc_libraries(config: PipelineConfig) -> FirewallDocLibraries:
    """加载 example_code 下两份说明文档的向量库；不创建、不修改源 .md 文件。"""
    intro = config.example_code_dir / "firewall_introduction.md"
    guide = config.example_code_dir / "firewall_user_guide.md"

    def _load_one(
        source_md: Path, cache_dir: Path, log_label: str
    ) -> BaseIndex | None:
        try:
            idx = ensure_markdown_vector_index(
                source_md=source_md,
                cache_dir=cache_dir,
                embedding_model=config.ollama_embedding_model,
                log_label=log_label,
            )
        except Exception as e:
            logger.warning(
                "[节点=firewall_doc_libs.%s] 文档库加载异常 %s: %s path=%s cache=%s",
                log_label,
                type(e).__name__,
                e,
                source_md,
                cache_dir,
            )
            return None
        if idx is not None:
            logger.info(
                "[节点=firewall_doc_libs.%s] 文档库加载完成 path=%s cache=%s",
                log_label,
                source_md,
                cache_dir,
            )
        else:
            logger.warning(
                "[节点=firewall_doc_libs.%s] 文档库加载失败 path=%s cache=%s",
                log_label,
                source_md,
                cache_dir,
            )
        return idx

    product = _load_one(intro, config.product_index_cache_dir, "product_intro")
    user_guide = _load_one(guide, config.user_guide_index_cache_dir, "user_guide")
    return FirewallDocLibraries(
        product_index=product,
        user_guide_index=user_guide,
    )


def _iter_code_files(root: Path) -> Sequence[Path]:
    """遍历代码文件，跳过依赖与缓存目录。"""
    out: list[Path] = []
    for path in root.rglob("*"):
        if not path.is_file():
            continue
        try:
            if any(part in _SKIP_DIR_NAMES for part in path.relative_to(root).parts):
                continue
        except ValueError:
            continue
        if path.suffix.lower() not in _CODE_FILE_SUFFIXES:
            continue
        out.append(path)
    return sorted(out)


class OllamaEmbedding(BaseEmbedding):
    """LlamaIndex 嵌入模型：调用本机 Ollama 的 /api/embed。"""

    ollama_host: str | None = Field(
        default=None,
        description="Ollama 服务地址；默认读取环境变量 OLLAMA_HOST，否则 http://127.0.0.1:11434",
    )
    _client: Any = PrivateAttr()

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        host = self.ollama_host or os.getenv("OLLAMA_HOST") or "http://127.0.0.1:11434"
        timeout = float(os.getenv("OLLAMA_TIMEOUT", "60"))
        self._client = Client(host=host, timeout=timeout)

    def _call_embed(self, text: str) -> list[float]:
        resp = self._client.embed(model=self.model_name, input=text)
        if not resp.embeddings:
            return []
        return list(resp.embeddings[0])

    def _call_embed_batch(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        resp = self._client.embed(model=self.model_name, input=texts)
        return [list(e) for e in resp.embeddings]

    def _get_query_embedding(self, query: str) -> list[float]:
        return self._get_text_embedding(query)

    async def _aget_query_embedding(self, query: str) -> list[float]:
        return await asyncio.to_thread(self._get_query_embedding, query)

    def _get_text_embedding(self, text: str) -> list[float]:
        return self._call_embed(text)

    async def _aget_text_embedding(self, text: str) -> list[float]:
        return await asyncio.to_thread(self._get_text_embedding, text)

    def _get_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        return self._call_embed_batch(texts)

    async def _aget_text_embeddings(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self._get_text_embeddings, texts)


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


class LlamaIndexCodeRetriever(CodeRetriever):
    def __init__(
        self,
        codebase_path: Path,
        embedding_model: str,
        index_cache_dir: Path,
    ) -> None:
        self._codebase_path = codebase_path
        self._embedding_model = embedding_model
        self._index_cache_dir = index_cache_dir
        self._vector_index: BaseIndex | None = None
        self._index_fingerprint: str | None = None
        self._index_ready: bool = False
        self._splitter_cache: dict[str, Any] = {}

    def _cache_dir(self) -> Path:
        return self._index_cache_dir

    def _try_load_from_cache(self, fp: str, cache_dir: Path) -> bool:
        """若 persist 目录完整且指纹与当前代码库/切分参数一致，则从本地加载向量索引。"""
        ready, detail = _llama_persist_bundle_ready(cache_dir)
        if not ready:
            logger.info(
                "[节点=code_retriever.init_cache] 本地缓存不完整，跳过加载 dir=%s detail=%s",
                cache_dir,
                detail,
            )
            return False

        fp_path = cache_dir / _INDEX_FINGERPRINT_FILE
        try:
            cached_fp = fp_path.read_text(encoding="utf-8").strip()
        except OSError:
            logger.info(
                "[节点=code_retriever.init_cache] 无指纹文件，跳过加载 dir=%s",
                cache_dir,
            )
            return False
        if cached_fp != fp:
            logger.info(
                "[节点=code_retriever.init_cache] 指纹与当前代码库/参数不一致，跳过加载 dir=%s",
                cache_dir,
            )
            return False

        persist_dir = str(cache_dir.resolve())
        logger.info(
            "[节点=code_retriever.init_cache] 检测到持久化索引，直接加载 dir=%s vector_files=%s",
            cache_dir,
            detail,
        )
        try:
            storage_context = StorageContext.from_defaults(persist_dir=persist_dir)
            embed_model = OllamaEmbedding(model_name=self._embedding_model)
            self._vector_index = load_index_from_storage(
                storage_context,
                embed_model=embed_model,
            )
            self._index_fingerprint = fp
        except Exception as e:
            logger.warning(
                "[节点=code_retriever.init_cache] 从本地缓存加载索引失败 %s dir=%s",
                type(e).__name__,
                cache_dir,
            )
            self._vector_index = None
            return False
        return True

    def _codebase_fingerprint(self) -> str:
        lines: list[str] = []
        try:
            paths = _iter_code_files(self._codebase_path)
        except OSError:
            return ""
        for path in paths:
            try:
                st = path.stat()
                rel = path.relative_to(self._codebase_path)
            except (OSError, ValueError):
                continue
            lines.append(f"{rel.as_posix()}:{st.st_mtime_ns}:{st.st_size}")
        return hashlib.sha256("\n".join(lines).encode()).hexdigest()

    def _fingerprint(self) -> str:
        # embedding + 切分参数 + 代码库内容指纹，保证与 persist 的节点/向量一致
        return (
            f"{self._embedding_model}:"
            f"cs{_INDEX_CHUNK_SIZE}:ov{_INDEX_CHUNK_OVERLAP}:"
            f"{self._codebase_fingerprint()}"
        )

    def _select_splitter(self, suffix: str) -> Any:
        """按后缀选择 splitter，不支持或未知后缀回退到 SentenceSplitter。"""
        key = suffix.lower().strip()
        if key in self._splitter_cache:
            return self._splitter_cache[key]

        language = _SUFFIX_TO_TREE_SITTER_LANGUAGE.get(key)
        if language is None:
            splitter: Any = SentenceSplitter(
                chunk_size=_INDEX_CHUNK_SIZE,
                chunk_overlap=_INDEX_CHUNK_OVERLAP,
            )
            self._splitter_cache[key] = splitter
            return splitter

        splitter = CodeSplitter(
            language=language,
            chunk_lines=40,
            chunk_lines_overlap=15,
            max_chars=1500,
        )
        self._splitter_cache[key] = splitter
        return splitter

    def build_index(self) -> None:
        """首次需要时构建索引：优先从本地缓存加载；否则扫描代码库并持久化。"""
        if self._index_ready:
            return

        fp = self._fingerprint()
        cache_dir = self._cache_dir()
        logger.info(
            "[节点=code_retriever.init_cache] 开始初始化检索索引 codebase=%s cache_dir=%s "
            "embedding=%s fp_prefix=%s",
            self._codebase_path,
            cache_dir,
            self._embedding_model,
            fp[:16] + "…" if len(fp) > 16 else fp,
        )

        if self._try_load_from_cache(fp, cache_dir):
            self._index_ready = True
            if self._vector_index is not None:
                sc = self._vector_index.storage_context
                vs_names = list(sc.vector_stores.keys())
                try:
                    n_docs = len(sc.docstore.docs)
                except Exception:
                    n_docs = -1
                logger.info(
                    "[节点=code_retriever.init_cache] 已从本地缓存加载向量索引 dir=%s "
                    "vector_namespaces=%s docstore_nodes=%s",
                    cache_dir,
                    vs_names,
                    n_docs,
                )
            else:
                logger.info(
                    "[节点=code_retriever.init_cache] 已从本地缓存加载向量索引 dir=%s",
                    cache_dir,
                )
            return

        if cache_dir.is_dir():
            logger.info(
                "[节点=code_retriever.init_cache] 清理旧缓存目录后全量构建 dir=%s",
                cache_dir,
            )
            shutil.rmtree(cache_dir, ignore_errors=True)

        self._codebase_path.mkdir(parents=True, exist_ok=True)

        # paths = _iter_code_files(self._codebase_path)
        # if not paths:
        #     logger.info(
        #         "[节点=code_retriever.init_cache] 代码库下无可用源码文件，跳过建索引 path=%s",
        #         self._codebase_path,
        #     )
        #     self._vector_index = None
        #     self._index_fingerprint = fp
        #     self._index_ready = True
        #     return

        try:
            reader = SimpleDirectoryReader(
                input_dir=self._codebase_path,
                recursive=True,
            )
            documents = reader.load_data()
        except (OSError, ValueError) as e:
            logger.warning(
                "[节点=code_retriever.init_cache] 读取源码失败 %s path=%s",
                type(e).__name__,
                self._codebase_path,
            )
            self._vector_index = None
            self._index_fingerprint = fp
            self._index_ready = True
            return

        if not documents:
            logger.info(
                "[节点=code_retriever.init_cache] SimpleDirectoryReader 未得到文档，跳过建索引",
            )
            self._vector_index = None
            self._index_fingerprint = fp
            self._index_ready = True
            return

        embed_model = OllamaEmbedding(model_name=self._embedding_model)
        grouped_docs: dict[str, list[Any]] = {}
        for doc in documents:
            raw_path = str(
                doc.metadata.get("file_path", doc.metadata.get("file_name", ""))
            )
            suffix = Path(raw_path).suffix.lower()
            grouped_docs.setdefault(suffix, []).append(doc)

        nodes: list[Any] = []
        logger.info(
            "[节点=code_retriever.init_cache] 全量构建向量索引 filepath=%s docs=%d chunk=%d overlap=%d",
            self._codebase_path,
            len(documents),
            _INDEX_CHUNK_SIZE,
            _INDEX_CHUNK_OVERLAP,
        )
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            for suffix, docs_batch in grouped_docs.items():
                splitter = self._select_splitter(suffix)
                try:
                    nodes.extend(
                        splitter.get_nodes_from_documents(
                            docs_batch,
                            show_progress=False,
                        )
                    )
                except Exception as e:
                    logger.warning(
                        "[节点=code_retriever.init_cache] 按后缀切分失败 %s suffix=%s docs=%d，降级为 SentenceSplitter",
                        type(e).__name__,
                        suffix or "(none)",
                        len(docs_batch),
                    )
                    fallback_splitter = SentenceSplitter(
                        chunk_size=_INDEX_CHUNK_SIZE,
                        chunk_overlap=_INDEX_CHUNK_OVERLAP,
                    )
                    nodes.extend(
                        fallback_splitter.get_nodes_from_documents(
                            docs_batch,
                            show_progress=False,
                        )
                    )

            if not nodes:
                logger.info(
                    "[节点=code_retriever.init_cache] 切分后无节点，跳过建索引",
                )
                self._vector_index = None
                self._index_fingerprint = fp
                self._index_ready = True
                return

            self._vector_index = VectorStoreIndex(
                nodes=nodes,
                embed_model=embed_model,
                show_progress=False,
            )
            self._vector_index.storage_context.persist(persist_dir=str(cache_dir))
            (cache_dir / _INDEX_FINGERPRINT_FILE).write_text(fp, encoding="utf-8")
            self._index_fingerprint = fp
            logger.info(
                "[节点=code_retriever.init_cache] 索引构建并持久化完成 dir=%s fp_prefix=%s nodes=%d",
                cache_dir,
                fp[:16] + "…" if len(fp) > 16 else fp,
                len(nodes),
            )
        except Exception as e:
            logger.warning(
                "[节点=code_retriever.init_cache] 构建或持久化索引失败 %s dir=%s",
                type(e).__name__,
                cache_dir,
            )
            self._vector_index = None
            self._index_fingerprint = fp
            if cache_dir.is_dir():
                shutil.rmtree(cache_dir, ignore_errors=True)
        finally:
            self._index_ready = True

    def retrieve(self, query: str, top_k: int = 5) -> Sequence[str]:
        """向量检索相关代码片段（仅检索，不调 LLM）。"""
        logger.info(
            "[节点=code_retriever.retrieve] top_k=%d query=%s",
            top_k,
            _log_preview(query),
        )
        self.build_index()
        if self._vector_index is None:
            logger.info("[节点=code_retriever.retrieve] 无索引，返回空片段")
            return []

        try:
            retriever = self._vector_index.as_retriever(similarity_top_k=top_k)
            nodes = retriever.retrieve(query)
        except Exception as e:
            logger.warning(
                "[节点=code_retriever.retrieve] 查询异常 %s",
                type(e).__name__,
            )
            return []

        snippets: list[str] = []
        for nws in nodes:
            node = nws.node
            file_path = node.metadata.get("file_path", node.metadata.get("file_name", ""))
            body = node.get_content().strip()
            if not body:
                continue
            snippets.append(f"# file: {file_path}\n{body}")
        first_file = ""
        if nodes:
            n0 = nodes[0].node
            first_file = str(
                n0.metadata.get("file_path", n0.metadata.get("file_name", ""))
            )
        logger.info(
            "[节点=code_retriever.retrieve] 得到片段数=%d first_file=%s",
            len(snippets),
            _log_preview(first_file or "(无)", 120),
        )
        return snippets

    def as_bug_query_engine(
        self,
        llm: Any,
        text_qa_template: PromptTemplate,
        top_k: int | None = None,
    ) -> Any:
        """
        与 script.py 中 /ask 一致：index.as_query_engine + compact，一次 query 内完成检索与生成。
        """
        self.build_index()
        if self._vector_index is None:
            return None
        k = top_k if top_k is not None else int(os.getenv("SIMILARITY_TOP_K", "5"))
        return self._vector_index.as_query_engine(
            llm=llm,
            similarity_top_k=k,
            response_mode=ResponseMode.COMPACT,
            text_qa_template=text_qa_template,
        )


class VolcArkOpenAILike(LlamaOpenAI):
    """
    火山方舟等 OpenAI 兼容接口：官方 LlamaIndex OpenAI 包装类对「未知 model 名」会误判为非 chat、
    且在元数据里查表失败；此处固定为 chat、关闭 function calling，并给出合理默认上下文长度。
    （用法对齐旧版 OpenAILike + Settings.llm 的配置方式。）
    """

    @property
    def metadata(self) -> LLMMetadata:
        model_name = self._get_model_name()
        try:
            ctx = openai_modelname_to_contextsize(model_name)
        except ValueError:
            ctx = 131_072
        return LLMMetadata(
            context_window=ctx,
            num_output=self.max_tokens or -1,
            is_chat_model=True,
            is_function_calling_model=False,
            model_name=self.model,
            system_role=MessageRole.SYSTEM,
        )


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


class JsonlBugStorage(BugStorage):
    def __init__(self, output_path: Path) -> None:
        self._output_path = output_path

    def append(self, bug: BugRecord) -> None:
        """Append bug record to jsonl file."""
        logger.info(
            "[节点=bug_storage.append] path=%s title=%s",
            self._output_path,
            _log_preview(bug.title, 80),
        )
        self._output_path.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "user_id": bug.user_id,
            "submitted_at": bug.submitted_at,
            "bug_title": bug.title,
            "severity": bug.severity,
            "bug_detail": bug.internal_detail if bug.internal_detail is not None else bug.detail,
            "created_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        }
        with self._output_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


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


def default_config(project_root: Path) -> PipelineConfig:
    return PipelineConfig(
        codebase_path=project_root / "example_code" / "firewall",
        index_cache_dir=project_root / "cache" / "code_index",
        bug_jsonl_path=project_root / "data" / "bugs_list.jsonl",
        feature_doc_dir=project_root / "docs" / "features",
        example_code_dir=project_root / "example_code",
        product_index_cache_dir=project_root / "cache" / "product_index",
        user_guide_index_cache_dir=project_root / "cache" / "user_guide",
        ollama_embedding_model="nomic-embed-text",
        doubao_model="ark-code-latest",
        router_model="ark-code-latest",
    )

