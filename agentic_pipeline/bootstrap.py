import logging
from pathlib import Path

from agentic_pipeline.providers import (
    DoubaoBugAnalyzer,
    JsonlBugStorage,
    LlamaIndexCodeRetriever,
    PromptClassifier,
    SubAgentFeatureDocGenerator,
    build_firewall_doc_libraries,
    default_config,
)
from agentic_pipeline.services import (
    BugfixService,
    FeatureService,
    FeedbackPipeline,
)

logger = logging.getLogger(__name__)


def create_pipeline(project_root: Path | None = None) -> FeedbackPipeline:
    root = project_root or Path.cwd()
    config = default_config(root)

    doc_libraries = build_firewall_doc_libraries(config)
    logger.info(
        "[节点=bootstrap.create_pipeline] 文档库 product=%s user_guide=%s",
        "ready" if doc_libraries.product_index is not None else "empty",
        "ready" if doc_libraries.user_guide_index is not None else "empty",
    )
    classifier = PromptClassifier(
        model_name=config.router_model,
        doc_libraries=doc_libraries,
    )
    retriever = LlamaIndexCodeRetriever(
        codebase_path=config.codebase_path,
        embedding_model=config.ollama_embedding_model,
        index_cache_dir=config.index_cache_dir,
    )
    retriever.build_index()
    analyzer = DoubaoBugAnalyzer(
        model_name=config.doubao_model,
        code_retriever=retriever,
    )
    storage = JsonlBugStorage(output_path=config.bug_jsonl_path)
    feature_agent = SubAgentFeatureDocGenerator(
        output_dir=config.feature_doc_dir,
        model_name=config.doubao_model,
        doc_libraries=doc_libraries,
    )

    logger.info(
        "[节点=bootstrap.create_pipeline] project_root=%s codebase=%s",
        root.resolve(),
        config.codebase_path,
    )

    return FeedbackPipeline(
        classifier=classifier,
        bugfix_service=BugfixService(
            analyzer=analyzer,
            storage=storage,
        ),
        feature_service=FeatureService(feature_agent=feature_agent),
        doc_libraries=doc_libraries,
    )

