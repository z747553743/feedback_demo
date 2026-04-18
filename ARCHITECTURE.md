# Agentic Pipeline 项目架构（仅定义）

## 目录结构

```text
demo/
├── main.py
├── requirement.md
├── requirements.txt
├── ARCHITECTURE.md
├── code/                         # 待检索的产品代码目录
├── data/
│   └── bugs_list.jsonl           # bug 持久化目标文件
├── docs/
│   └── features/                 # feature 分析文档输出目录
└── agentic_pipeline/
    ├── __init__.py
    ├── bootstrap.py              # 依赖装配
    ├── config.py                 # 配置定义
    ├── models.py                 # 领域模型
    ├── interfaces.py             # 抽象接口
    ├── providers.py              # 基础设施适配器（stub）
    └── services.py               # 业务编排
```

## 业务流

1. 接收 `FeedbackRequest`
2. `FeedbackClassifier.classify` 打标
3. 按类型路由：
   - 咨询：`ConsultationService.handle`
   - Bug：`BugfixService.handle`
   - Feature：`FeatureService.handle`

## 核心方法定义

- `FeedbackClassifier.classify(request) -> ClassificationResult`
- `ConsultationResponder.reply(request) -> ConsultationReply`
- `CodeRetriever.build_index() -> None`
- `CodeRetriever.retrieve(query, top_k) -> Sequence[str]`
- `BugAnalyzer.analyze(request, code_chunks) -> BugRecord`
- `BugStorage.append(bug) -> None`
- `FeatureDocAgent.generate_doc(request) -> FeatureDoc`
- `FeedbackPipeline.handle_feedback(request) -> ClassificationResult`

## 依赖说明

- `llama-index`: 本地代码向量索引/检索
- `ollama`: 本地 embedding 模型调用
- `openai`: 兼容调用 Doubao 等大模型网关
- `pydantic`: 可选的数据结构校验
- `python-dotenv`: 环境变量加载

## 当前状态

- 已完成：项目骨架、接口、服务编排、依赖列表
- 未完成：各 provider 的具体实现逻辑（按要求保留为空）

