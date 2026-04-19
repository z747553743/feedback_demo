from __future__ import annotations

import os
from pathlib import Path

# 与 script.py get_or_create_index 中 vector_store_candidates 一致（优先探测）
_LLAMA_VECTOR_STORE_CANDIDATES = (
    "vector_store.json",
    "default__vector_store.json",
    "image__vector_store.json",
)
_LLAMA_VECTOR_STORE_SUFFIX = "vector_store.json"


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
