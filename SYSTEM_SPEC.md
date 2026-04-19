# Agentic Pipeline 系统说明

本文档描述「用户反馈即代码」流水线的**当前实现**（以仓库代码为准）。与根目录 `ARCHITECTURE.md` 中「provider 为空」等历史描述不一致时，**以本文档为准**。

---

## 1. 项目目标

接收用户在产品上的反馈（咨询、Bug、产品需求），自动：

1. **分类打标**：咨询 / 缺陷 / 新能力需求  
2. **咨询**：返回面向用户的说明（当前实现主要使用**分类器输出的 `reason`**）  
3. **Bug**：结合本地代码向量检索与大模型分析，落库 `data/bugs_list.jsonl`  
4. **需求**：生成 Markdown 需求说明至 `docs/features/`，并对用户返回固定致谢话术  

技术栈：Python、`llama-index`、`ollama`（嵌入）、OpenAI 兼容接口（火山方舟 ARK / Doubao）、`aiohttp`（Web）。

---

## 2. 目录与数据资产

| 路径 | 说明 |
|------|------|
| `main.py` | 入口：默认 Web；`--cli` 终端交互 |
| `agentic_pipeline/bootstrap.py` | `create_pipeline()` 依赖装配 |
| `agentic_pipeline/web_server.py` | 静态 H5、`/api/*`、`/ws` |
| `agentic_pipeline/services.py` | `FeedbackPipeline` 与分支服务编排 |
| `agentic_pipeline/interfaces.py` | 抽象接口 |
| `agentic_pipeline/providers/` | 分类、检索、Bug 分析、需求生成、存储等实现（包，`__init__.py` 导出与原单文件同名符号） |
| `agentic_pipeline/models.py` | `FeedbackRequest`、`ClassificationResult`、`BugRecord` 等 |
| `agentic_pipeline/chat_history.py` | 按用户持久化会话（JSONL） |
| `example_code/firewall/` | **默认被索引的代码库**（向量缓存 `cache/code_index`） |
| `example_code/firewall_introduction.md` | 产品介绍 RAG 源（向量 `cache/product_index`） |
| `example_code/firewall_user_guide.md` | 用户指南 RAG 源（向量 `cache/user_guide`） |
| `data/bugs_list.jsonl` | Bug 记录追加写入 |
| `data/chat_sessions/` | 每用户哈希文件名的聊天 JSONL |
| `docs/features/feature_*.md` | 需求文档输出 |
| `web/` | 前端静态资源与管理页 |

### 2.1 依赖的组件与持久化存储

本节概括**运行时依赖**与**落盘位置**（与 `agentic_pipeline/providers.default_config()`、`requirements.txt` 一致）。当前实现**不依赖**独立数据库（如 MySQL、Redis）；业务与索引状态主要由**本地文件**承载。

#### Python 与第三方库

| 依赖（`requirements.txt`） | 用途 |
|---------------------------|------|
| `llama-index` | 向量索引 `VectorStoreIndex`、`StorageContext`、查询引擎、节点切分等 |
| `llama-index-readers-file` | `SimpleDirectoryReader` 加载源码与 Markdown |
| `ollama` | 与 Ollama 服务交互（嵌入；实现侧通过自定义 `OllamaEmbedding` 调 HTTP） |
| `openai` | OpenAI 官方客户端：`base_url` 指向火山方舟等兼容端点，调用 `chat.completions` |
| `pydantic` | 请求/结果等数据模型 |
| `python-dotenv` | 可选环境变量加载 |
| `aiohttp>=3.9` | `web_server` 静态资源、REST、WebSocket |

#### 外部服务

| 组件 | 角色 | 说明 |
|------|------|------|
| **Ollama** | 嵌入推理 | 默认 `OLLAMA_HOST`（如 `http://127.0.0.1:11434`）；默认嵌入模型 `nomic-embed-text`（见 `PipelineConfig.ollama_embedding_model`） |
| **火山方舟 ARK 等** | 大语言模型 | OpenAI 兼容 HTTP API；`ARK_API_KEY` / `ARK_BASE_URL` / `ARK_MODEL` 等；分类、Bug 分析、需求文档生成均经此链路（LlamaIndex 侧通过 `VolcArkOpenAILike` 或直连 `OpenAI` 客户端） |

#### LlamaIndex 在本项目中的用法（概念）

- **代码库索引**：`LlamaIndexCodeRetriever` 对 `example_code/firewall` 建索引，嵌入用 Ollama；索引与内容指纹持久化到 `cache/code_index`。
- **文档 RAG**：`FirewallDocLibraries` 对两份 `.md` 分别建索引，持久化到 `cache/product_index`、`cache/user_guide`。
- **持久化形态**：各缓存目录下为 LlamaIndex 默认 persist 布局（如 `docstore.json`、`index_store.json`、向量存储相关文件、`graph_store.json` 等，具体以生成结果为准），并配合**源码/切分指纹**文件避免误用过期缓存。

#### 本地存储一览

| 路径 | 类型 | 内容 |
|------|------|------|
| `cache/code_index/` | LlamaIndex persist | 代码向量索引与元数据、指纹 |
| `cache/product_index/` | LlamaIndex persist | 产品介绍文档向量索引 |
| `cache/user_guide/` | LlamaIndex persist | 用户指南向量索引 |
| `data/bugs_list.jsonl` | JSONL 追加 | Bug 分析结果记录 |
| `data/chat_sessions/<sha256>.jsonl` | JSONL 追加 | 按 `user_id` 哈希命名的多轮会话 |
| `docs/features/feature_*.md` | Markdown 新建 | 需求分支生成的需求说明 |
| `example_code/firewall/` | 源文件（只读索引） | 默认被索引的代码树 |
| `example_code/firewall_introduction.md`、`firewall_user_guide.md` | 源 Markdown（只读索引） | 分类器 / 需求子代理 RAG 源文 |

---

## 3. 系统架构

```mermaid
flowchart TB
    subgraph entry["入口层"]
        CLI["main.py --cli"]
        WEB["main.py 默认 → web_server"]
    end

    subgraph transport["传输与会话"]
        HTTP["aiohttp：静态页 / REST / WebSocket"]
        CHAT["ChatHistoryStore"]
    end

    subgraph orchestration["编排层 services.py"]
        PIPE["FeedbackPipeline"]
        BSVC["BugfixService"]
        FSVC["FeatureService"]
    end

    subgraph infra["providers/ 包"]
        CLS["PromptClassifier + 文档 RAG"]
        RET["LlamaIndexCodeRetriever"]
        BUG["DoubaoBugAnalyzer"]
        STO["JsonlBugStorage"]
        FEAT["SubAgentFeatureDocGenerator"]
        DOCS["FirewallDocLibraries"]
    end

    subgraph external["外部"]
        OLLAMA["Ollama 嵌入"]
        ARK["ARK OpenAI 兼容 API"]
    end

    CLI --> PIPE
    WEB --> HTTP
    HTTP --> CHAT
    HTTP --> PIPE
    PIPE --> CLS
    PIPE --> BSVC
    PIPE --> FSVC
    BSVC --> BUG
    BSVC --> STO
    FSVC --> FEAT
    CLS --> DOCS
    FEAT --> DOCS
    BUG --> RET
    RET --> OLLAMA
    CLS --> ARK
    BUG --> ARK
    FEAT --> ARK
```

---

## 4. 核心流程

### 4.1 同步路径（CLI / `POST /api/feedback`）

```mermaid
sequenceDiagram
    participant U as 用户
    participant E as 入口
    participant P as FeedbackPipeline
    participant C as PromptClassifier
    participant B as 分支

    U->>E: 反馈 + 历史摘要
    E->>P: handle_feedback
    P->>C: classify
    C-->>P: type + reason
    alt consultation
        P->>B: 仅用 reason（不调用独立咨询 LLM）
    else bug
        P->>B: 检索 + Doubao 分析 + 写 jsonl
    else feature
        P->>B: Doubao 写需求 md + 用户侧致谢
    end
    B-->>U: FeedbackOutcome
```

### 4.2 WebSocket（`GET /ws`）

1. 客户端发 `type: init`（含 `user_id`）→ 服务端返回 `history` 与 `inflight`。  
2. 发 `type: message` → 先 `accepted`，线程内 `classify_feedback`。  
3. 若为 **bug / feature**：先发 `outcome` 首包（`routing_only: true` + 异步提示文案），再线程内 `finalize_after_classify`，最后完整 `outcome` 并写入会话。  
4. `ping` / `pong` 保活。

---

## 5. 功能列表与实现摘要

| 功能 | 实现要点 |
|------|----------|
| **F1 三分流** | `PromptClassifier`：产品/用户指南向量检索片段 + ARK JSON 输出；无 Key/异常/排队超时走关键词兜底 `_keyword_fallback`。 |
| **F2 文档 RAG** | `FirewallDocLibraries`：两份只读 `.md` 建索引；`CLASSIFIER_DOC_RAG_TOP_K` 控制条数。 |
| **F3 Bug** | `LlamaIndexCodeRetriever`：Ollama 嵌入、指纹缓存、`CodeSplitter`/回退切分；`DoubaoBugAnalyzer` 用 `as_query_engine` + JSON 模板产出 title/summary/hypothesis/suggested_fix/severity；用户可见 `detail` 为简短致谢，`internal_detail` 入 jsonl。 |
| **F4 需求文档** | `SubAgentFeatureDocGenerator`：长 system 提示 + RAG；写入 `docs/features/feature_{时间戳}.md`；`FeatureDoc.content` 为固定用户致谢，完整正文在文件。 |
| **F5 Web** | `web_server.py`：静态 `web/`、WebSocket 注册表、同用户断线重连投递。 |
| **F6 REST** | `POST /api/feedback`：`asyncio.to_thread` 执行流水线。 |
| **F7 管理端** | `/admin/*`；`GET /api/admin/bugs`、`/api/admin/docs`、`/api/admin/doc?path=`（路径限制在 `docs/` 下）。 |
| **F8 多轮** | `format_prior_turns_for_classifier` 从 JSONL 拼装上下文；Bug 分析使用 `_bug_analysis_query_text` 含历史。 |

### 5.1 咨询分支说明（与需求文档差异）

`LlmConsultationResponder` 已在 `providers/` 包（`llm_consultation_responder.py`）中实现，但 **`FeedbackPipeline.finalize_after_classify` 在 `CONSULTATION` 分支未调用它**，对外话术主要来自分类器的 `reason`；`consultation_reply.message` 为空。若需「分类 + 独立咨询大模型」，需在流水线中显式接入。

### 5.2 配置与环境变量（常用）

| 变量 | 作用 |
|------|------|
| `ARK_API_KEY` / `ARK_BASE_URL` | 大模型调用 |
| `ARK_MODEL` | 覆盖 Doubao 等模型名 |
| `ARK_LLM_QPS` / `ARK_LLM_QUEUE_TIMEOUT_S` | 全局限流 |
| `OLLAMA_HOST` / `OLLAMA_TIMEOUT` | 嵌入服务 |
| `CODE_INDEX_CHUNK_SIZE` 等 | 代码索引切分 |
| `SIMILARITY_TOP_K` | 检索条数 |

默认值见 `providers.default_config()` 与 `PipelineConfig`。

---

## 6. 待优化建议（维护 backlog）

1. **文档同步**：保持 `ARCHITECTURE.md` / 本文档与代码结构一致（如 `providers/` 包拆分后路径说明）。  
2. **咨询链路**：按需接入 `LlmConsultationResponder`（可带 RAG），统一 API 字段与前端展示。  
3. **死代码**：`ConsultationService` 未在 `bootstrap` 中使用，可接入或删除。  
4. **Feature 上下文**：需求生成中「对话记录」字段与分类器摘要格式是否统一，可再评审。  
5. **锁与扩展**：`pipeline_lock` 串行整条链；高并发可拆分锁或异步队列。  
6. **WebSocket inflight**：超长任务下重连的 `inflight` 语义可加 TTL/版本号。  
7. **安全**：管理 API 无鉴权，生产需网关或认证。  
8. **测试**：为分类解析、存储格式、路径安全补充单元测试。  

---

## 7. 修订记录

| 日期 | 说明 |
|------|------|
| 2026-04-18 | 初版并对齐代码库；增补 §2.1（运行时依赖、外部服务、本地持久化存储） |
| 2026-04-19 | `providers.py` 拆分为 `agentic_pipeline/providers/` 包；同步目录表、架构图与咨询分支说明 |
