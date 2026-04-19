# 应用镜像：仅包含 Python 运行时与项目依赖。
# Ollama 服务端不在镜像内；通过环境变量 OLLAMA_HOST 指向宿主机或其它网络上的 Ollama。
FROM python:3.12-slim-bookworm

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

# 部分依赖链可能需要本地编译；若构建失败可改为完整镜像 python:3.12-bookworm
#RUN apt-get update \
#    && apt-get install -y --no-install-recommends build-essential \
#    && rm -rf /var/lib/apt/lists/* \

COPY . .

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir -r requirements.txt

EXPOSE 8765

# 监听 0.0.0.0 以便容器外访问
CMD ["python", "main.py", "--host", "0.0.0.0", "--port", "8765"]
