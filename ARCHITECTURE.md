# Agentic Pipeline 项目架构

本文档从**目录与模块职责**角度概括本仓库结构。实现细节、配置项与外部服务约定见根目录 [`SYSTEM_SPEC.md`](./SYSTEM_SPEC.md)。

---

## 目录结构

```text
demo/                                    # 项目根（main 默认可执行文件所在目录为 project_root）
├── main.py                              # 入口：默认启动 Web；--cli 终端交互
├── requirements.txt                     # Python 依赖
├── requirement.md                       # 需求/说明备忘
├── ARCHITECTURE.md                      # 本文件
├── SYSTEM_SPEC.md                       # 系统实现与数据流说明（与历史描述冲突时以此为准）
├── TODO                                 # 待办
├── Dockerfile                           # 容器镜像构建
├── docker-compose.yml                   # 编排（如需）
├── .dockerignore
├── .gitignore
│
├── agentic_pipeline/                    # 核心 Python 包
│   ├── __init__.py
│   ├── bootstrap.py                     # create_pipeline()：装配分类器、检索器、Bug/需求服务等
│   ├── config.py                        # PipelineConfig（路径与模型名等）
│   ├── models.py                        # FeedbackRequest、分类与分支结果等数据模型
│   ├── interfaces.py                    # FeedbackClassifier、BugAnalyzer 等抽象接口
│   ├── providers/                       # 分类、LlamaIndex 代码检索、文档库、Bug 分析、需求生成、JSONL 存储等（按类拆分为多模块）
│   │   ├── __init__.py                  # 聚合导出，保持 `from agentic_pipeline.providers import …` 与原先单文件一致
│   │   ├── prompt_classifier.py
│   │   ├── llama_index_code_retriever.py
│   │   ├── firewall_doc_libraries.py
│   │   ├── doubao_bug_analyzer.py
│   │   ├── sub_agent_feature_doc_generator.py
│   │   ├── jsonl_bug_storage.py
│   │   ├── llm_consultation_responder.py
│   │   ├── default_config.py
│   │   └── …                            # 如 ollama_embedding、volc_ark_openai_like、classifier_reference_docs、llm_rate_limiter 等
│   ├── services.py                      # Consultation/Bug/Feature 服务与 FeedbackPipeline 编排
│   ├── web_server.py                    # aiohttp：静态资源、REST、WebSocket
│   └── chat_history.py                  # 会话历史格式化与持久化（data/chat_sessions/）
│
├── web/                                 # 前端静态资源（由 web_server 挂载）
│   ├── index.html                       # 用户侧 H5
│   ├── app.js
│   ├── styles.css
│   └── admin/                           # 管理页
│       ├── index.html
│       ├── admin.css
│       ├── bugs.html
│       └── docs.html
│
├── example_code/                        # 默认被索引的示例产品代码与说明 Markdown（路径由 default_config 约定）
│   └── …                                # 如 firewall 源码树、产品介绍/用户指南 .md（详见 SYSTEM_SPEC）
│
├── code/                                # 占位目录（当前仓库内可为空；实际索引目标以 config 为准）
│
├── cache/                               # LlamaIndex 持久化缓存（可重建）
│   ├── code_index/                      # 代码向量索引
│   ├── product_index/                   # 产品介绍文档向量索引
│   └── user_guide/                      # 用户指南向量索引
│
├── data/                                # 运行时业务数据（本地文件）
│   ├── bugs_list.jsonl                  # Bug 记录追加
│   └── chat_sessions/                   # 按 user_id 哈希命名的会话 JSONL
│
└── docs/
    └── features/                        # 需求分支生成的 feature_*.md
```

---

## 入口与运行形态

| 方式 | 说明 |
|------|------|
| `python main.py` | 默认启动 H5：`web_server.run_web_server`（静态页 + `/api/*` + `/ws`） |
| `python main.py --cli` | 终端一问一答，逻辑与 Web 共用同一 `create_pipeline(project_root)` |
| `--project-root` | 显式指定根目录（代码索引、缓存与数据路径均相对此根解析） |

---

## 请求处理流水线（概要）

1. 构造 `FeedbackRequest`（含 `user_id`、`content`、可选多轮 `conversation_history` 等）。
2. `FeedbackPipeline.classify_feedback` → `FeedbackClassifier.classify` → `ClassificationResult`（咨询 / Bug / 需求）。
3. `FeedbackPipeline.finalize_after_classify` 按类型分支：
   - **咨询**：返回 `FeedbackOutcome`，咨询文案主要依赖分类结果中的说明（当前编排下咨询回复体可为空，由前端或 CLI 结合 `reason` 展示，见 `services.py`）。
   - **Bug**：`BugfixService` → `BugAnalyzer.analyze` → `BugStorage.append` → `data/bugs_list.jsonl`。
   - **需求**：`FeatureService` → `FeatureDocAgent.generate_doc` → `docs/features/feature_*.md`。

WebSocket 场景下可先单独返回分类结果，再异步完成 Bug/需求重分支（见 `web_server` 与 `SYSTEM_SPEC`）。

---

## 核心抽象与装配关系

- **接口**（`interfaces.py`）：`FeedbackClassifier`、`ConsultationResponder`、`CodeRetriever`、`BugAnalyzer`、`BugStorage`、`FeatureDocAgent`。
- **实现**（`providers/` 包）：如基于提示词与文档 RAG 的分类器、LlamaIndex 代码检索、Doubao/ARK 兼容链路下的分析与需求子代理、JSONL Bug 存储等（源码按模块拆在 `providers/*.py`，对外仍通过包根导入）。
- **编排**（`services.py`）：`FeedbackPipeline` 串联分类与分支；`bootstrap.create_pipeline` 负责实例化并注入默认 `PipelineConfig`（见 `providers.default_config`）。

---

## 依赖说明

与 `requirements.txt` 一致：

- **llama-index** / **llama-index-readers-file**：向量索引、存储上下文、文档加载。
- **ollama**：嵌入（HTTP 调用本地 Ollama 服务）。
- **openai**：OpenAI 兼容客户端（如火山方舟等网关上的聊天补全）。
- **pydantic**：请求/结果模型。
- **python-dotenv**：可选环境变量加载。
- **aiohttp**：异步 Web 服务。

---

## 与 SYSTEM_SPEC 的分工

- **ARCHITECTURE.md**（本文件）：目录树、模块边界、流水线在代码层面的划分。
- **SYSTEM_SPEC.md**：端到端行为、RAG 索引策略、环境变量、API/WebSocket 约定及与实现的逐项对照。

若两处表述不一致，以实现与 **SYSTEM_SPEC.md** 为准。
