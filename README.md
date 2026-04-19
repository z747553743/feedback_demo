# Agentic Pipeline（反馈助手）

面向产品反馈的 **Agentic Pipeline**：接收用户输入，自动完成 **分类（咨询 / 缺陷 / 新能力需求）**，并按类型走不同分支——咨询说明、Bug 分析与落库、需求文档生成等。提供 **Web 界面（H5 + 管理端）** 与 **命令行交互**，底层使用 LlamaIndex 做代码与文档向量检索，嵌入依赖 **Ollama**，大模型通过 **OpenAI 兼容 API**（如火山方舟 ARK）调用。

更细的架构与数据流见 [`ARCHITECTURE.md`](./ARCHITECTURE.md)，实现细节与环境变量见 [`SYSTEM_SPEC.md`](./SYSTEM_SPEC.md)。

---

## 功能概览

| 能力 | 说明 |
|------|------|
| 反馈分类 | 将输入分为咨询、Bug、产品需求等类型，并给出理由 |
| 咨询 | 主要依据分类器输出的说明向用户展示（详见 `SYSTEM_SPEC`） |
| Bug | 结合本地代码索引与大模型分析，结果追加写入 `data/bugs_list.jsonl` |
| 需求 | 在 `docs/features/` 下生成 Markdown 需求说明 |
| Web | 静态前端、`POST /api/feedback`、`GET /ws`（WebSocket）、管理端 `/admin/*` |
| CLI | `python main.py --cli` 终端一问一答，与 Web 共用同一流水线 |

---

## 环境要求

- **Python**：建议 3.12（与 `Dockerfile` 一致）
- **Ollama**：本地或网络可达，用于文本嵌入（默认模型等见 `PipelineConfig` / `SYSTEM_SPEC`）
- **大模型 API**：配置 `ARK_API_KEY`、`ARK_BASE_URL`、`ARK_MODEL` 等（火山方舟或其它 OpenAI 兼容端点）

---

## 本地启动

### 1. 安装依赖

```bash
cd /path/to/demo
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. 配置环境变量

在项目根目录创建 `.env` 或导出变量，至少配置大模型与 Ollama（示例）：

```bash
export ARK_API_KEY=你的密钥
export ARK_BASE_URL=https://你的方舟端点
export ARK_MODEL=你的模型名
export OLLAMA_HOST=http://127.0.0.1:11434
```

完整列表见 [`SYSTEM_SPEC.md`](./SYSTEM_SPEC.md) 中「配置与环境变量」。

### 3. 启动服务

**默认：启动 Web（H5）**

```bash
python main.py
```

默认监听 `127.0.0.1:8765`。浏览器访问：`http://127.0.0.1:8765`（具体路由以 `web_server` 挂载为准）。

常用参数：

| 参数 | 含义 |
|------|------|
| `--host` | 监听地址（默认 `127.0.0.1`；局域网/容器内需 `0.0.0.0`） |
| `--port` | 端口（默认 `8765`） |
| `--project-root` | 项目根目录，用于解析 `example_code`、`cache`、`data` 等（默认可执行文件所在目录） |

**命令行交互：**

```bash
python main.py --cli
```

---

## Docker 启动

镜像内**不包含** Ollama，需单独运行 Ollama，并通过 `OLLAMA_HOST` 指向宿主机或网络地址。

构建并运行（示例）：

```bash
docker build -t agentic-pipeline .
docker run --rm -p 8765:8765 \
  -e ARK_API_KEY=... -e ARK_BASE_URL=... -e ARK_MODEL=... \
  -e OLLAMA_HOST=http://host.docker.internal:11434 \
  agentic-pipeline
```

或使用编排（挂载 `data`、`cache`、`docs/features`，并配置环境变量）：

```bash
docker compose up --build
```

详见根目录 [`docker-compose.yml`](./docker-compose.yml) 中的注释与端口映射。

---

## 项目结构（简要）

- `main.py`：入口（Web / CLI）
- `agentic_pipeline/`：流水线、Web 服务、`providers/` 实现
- `web/`：前端静态资源与管理页
- `example_code/`：默认被索引的示例代码与说明文档
- `cache/`：LlamaIndex 向量索引缓存（可重建）
- `data/`：Bug 记录、会话历史等运行时数据

---

## 许可与文档

业务与接口约定以仓库内代码及 [`SYSTEM_SPEC.md`](./SYSTEM_SPEC.md) 为准；若未单独声明许可证，请向仓库维护者确认。
