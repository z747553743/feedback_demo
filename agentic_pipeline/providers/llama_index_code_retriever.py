from __future__ import annotations

import hashlib
import logging
import os
import shutil
from pathlib import Path
from typing import Any, Sequence

from llama_index.core import (
    StorageContext,
    VectorStoreIndex,
    load_index_from_storage,
)
from llama_index.core.indices.base import BaseIndex
from llama_index.core.node_parser import CodeSplitter, SentenceSplitter
from llama_index.core.prompts import PromptTemplate
from llama_index.core.readers.file.base import SimpleDirectoryReader
from llama_index.core.response_synthesizers.type import ResponseMode

from agentic_pipeline.interfaces import CodeRetriever

from agentic_pipeline.providers.common import _log_preview
from agentic_pipeline.providers.llama_persist import _llama_persist_bundle_ready
from agentic_pipeline.providers.ollama_embedding import OllamaEmbedding

logger = logging.getLogger(__name__)

_CODE_FILE_SUFFIXES = frozenset(
    {".py", ".ts", ".tsx", ".js", ".jsx", ".java", ".go", ".rs", ".mod", ".sum"}
)
_INDEX_FINGERPRINT_FILE = "codebase_fingerprint.txt"
# 与下方 VectorStoreIndex + SentenceSplitter 一致；写入指纹，避免切分策略变更后仍误用旧向量缓存
_INDEX_CHUNK_SIZE = int(os.getenv("CODE_INDEX_CHUNK_SIZE", "1536"))
_INDEX_CHUNK_OVERLAP = int(os.getenv("CODE_INDEX_CHUNK_OVERLAP", "200"))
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
