from __future__ import annotations

from llama_index.core.base.llms.types import LLMMetadata, MessageRole
from llama_index.llms.openai import OpenAI as LlamaOpenAI
from llama_index.llms.openai.utils import openai_modelname_to_contextsize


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
