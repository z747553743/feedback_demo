from __future__ import annotations

from pathlib import Path

from agentic_pipeline.config import PipelineConfig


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
