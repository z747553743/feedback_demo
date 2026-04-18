import logging
from pathlib import Path

from agentic_pipeline.providers import (
    DoubaoBugAnalyzer,
    JsonlBugStorage,
    LlamaIndexCodeRetriever,
    LlmConsultationResponder,
    PromptClassifier,
    SubAgentFeatureDocGenerator,
    default_config,
)
from agentic_pipeline.services import (
    BugfixService,
    ConsultationService,
    FeatureService,
    FeedbackPipeline,
)

logger = logging.getLogger(__name__)


def create_pipeline(project_root: Path | None = None) -> FeedbackPipeline:
    root = project_root or Path.cwd()
    config = default_config(root)

    classifier = PromptClassifier(model_name=config.router_model)
    responder = LlmConsultationResponder(model_name=config.router_model)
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
    )

    logger.info(
        "[节点=bootstrap.create_pipeline] project_root=%s codebase=%s",
        root.resolve(),
        config.codebase_path,
    )

    return FeedbackPipeline(
        classifier=classifier,
        consultation_service=ConsultationService(responder=responder),
        bugfix_service=BugfixService(
            analyzer=analyzer,
            storage=storage,
        ),
        feature_service=FeatureService(feature_agent=feature_agent),
    )

