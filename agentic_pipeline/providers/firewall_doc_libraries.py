from __future__ import annotations

import logging
import os
import shutil
from dataclasses import dataclass
from pathlib import Path

from llama_index.core import (
    Document,
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core.indices.base import BaseIndex
from llama_index.core.node_parser import SentenceSplitter

from agentic_pipeline.config import PipelineConfig

from agentic_pipeline.providers.llama_persist import _llama_persist_bundle_ready
from agentic_pipeline.providers.ollama_embedding import OllamaEmbedding

logger = logging.getLogger(__name__)

_DOC_INDEX_FINGERPRINT_FILE = "doc_source_fingerprint.txt"
_DOC_CHUNK_SIZE = int(os.getenv("DOC_INDEX_CHUNK_SIZE", "1024"))
_DOC_CHUNK_OVERLAP = int(os.getenv("DOC_INDEX_CHUNK_OVERLAP", "128"))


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
    """缓存完整时仅从磁盘加载（不校验指纹）；否则只读 source_md 后重建并写入 cache_dir。"""
    fp = _doc_vector_fingerprint(embedding_model, source_md)
    loaded = _try_load_doc_index_from_cache(
        cache_dir, embedding_model, log_label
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
