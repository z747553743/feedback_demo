from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class PipelineConfig:
    codebase_path: Path
    index_cache_dir: Path
    bug_jsonl_path: Path
    feature_doc_dir: Path
    example_code_dir: Path
    product_index_cache_dir: Path
    user_guide_index_cache_dir: Path
    ollama_embedding_model: str
    doubao_model: str
    router_model: str

