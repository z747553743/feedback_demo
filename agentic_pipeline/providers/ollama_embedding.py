from __future__ import annotations

import asyncio
import os
from typing import Any

from llama_index.core.base.embeddings.base import BaseEmbedding
from llama_index.core.bridge.pydantic import Field, PrivateAttr
from ollama import Client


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
