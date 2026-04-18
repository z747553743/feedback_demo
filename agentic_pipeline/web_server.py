"""内置 HTTP 服务：提供 H5 静态页、反馈 API 与管理后台数据接口。"""

from __future__ import annotations

import json
import logging
import mimetypes
from datetime import datetime, timezone
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from typing import Any
from urllib.parse import parse_qs, unquote, urlparse

from agentic_pipeline.bootstrap import create_pipeline
from agentic_pipeline.models import FeedbackOutcome, FeedbackRequest
from agentic_pipeline.services import (
    FeedbackPipeline,
    configure_pipeline_logging,
    preview_for_log,
)

logger = logging.getLogger(__name__)


def _now_iso_z() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _read_bugs_from_jsonl(project_root: Path) -> list[dict[str, Any]]:
    path = (project_root / "data" / "bugs_list.jsonl").resolve()
    if not path.is_file():
        return []
    items: list[dict[str, Any]] = []
    text = path.read_text(encoding="utf-8")
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            items.append(json.loads(line))
        except json.JSONDecodeError:
            logger.warning("[节点=http.admin] 跳过无效 JSONL 行")
    return items


def _first_markdown_title(content: str) -> str | None:
    for raw in content.splitlines():
        line = raw.strip()
        if line.startswith("#"):
            return line.lstrip("#").strip() or None
    return None


def _list_requirement_docs(project_root: Path) -> list[dict[str, Any]]:
    docs_dir = (project_root / "docs").resolve()
    if not docs_dir.is_dir():
        return []
    out: list[dict[str, Any]] = []
    root_resolved = project_root.resolve()
    for p in sorted(docs_dir.rglob("*.md"), key=lambda x: str(x)):
        try:
            rel = p.resolve().relative_to(root_resolved)
        except ValueError:
            continue
        rel_s = rel.as_posix()
        stat = p.stat()
        snippet = p.read_text(encoding="utf-8", errors="replace")[:8000]
        title = _first_markdown_title(snippet) or p.stem
        out.append(
            {
                "rel_path": rel_s,
                "title": title,
                "size_bytes": stat.st_size,
                "mtime_iso": datetime.fromtimestamp(
                    stat.st_mtime, tz=timezone.utc
                ).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
        )
    return out


def _read_doc_under_docs(project_root: Path, rel: str) -> tuple[Path | None, str | None]:
    """rel 为相对项目根的路径，须位于 docs/ 下。"""
    rel = unquote(rel).strip().lstrip("/")
    if not rel or ".." in rel.split("/"):
        return None, None
    target = (project_root / rel).resolve()
    docs_root = (project_root / "docs").resolve()
    try:
        target.relative_to(docs_root)
    except ValueError:
        return None, None
    if not target.is_file() or target.suffix.lower() != ".md":
        return None, None
    return target, target.read_text(encoding="utf-8", errors="replace")


def outcome_to_jsonable(outcome: FeedbackOutcome) -> dict[str, Any]:
    c = outcome.classification
    d: dict[str, Any] = {
        "feedback_type": c.feedback_type.value,
        "reason": c.reason,
    }
    if outcome.consultation_reply:
        d["consultation_reply"] = {"message": outcome.consultation_reply.message}
    if outcome.bug_record:
        b = outcome.bug_record
        d["bug_record"] = {
            "user_id": b.user_id,
            "submitted_at": b.submitted_at,
            "title": b.title,
            "detail": b.detail,
        }
    if outcome.feature_doc:
        fd = outcome.feature_doc
        d["feature_doc"] = {
            "title": fd.title,
            "content": fd.content,
            "output_path": fd.output_path,
        }
    return d


def make_handler(
    web_root: Path,
    project_root: Path,
    pipeline_holder: dict[str, FeedbackPipeline | None],
    pipeline_lock: Lock,
) -> type[BaseHTTPRequestHandler]:
    index_path = web_root / "index.html"
    proj = project_root.resolve()

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any) -> None:
            return

        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            data = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)

        def _send_bytes(
            self, status: int, data: bytes, content_type: str
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Connection", "close")
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:
            parsed = urlparse(self.path)
            path = parsed.path or "/"

            if path == "/api/admin/bugs":
                items = _read_bugs_from_jsonl(proj)
                self._send_json(HTTPStatus.OK, {"items": items})
                return

            if path == "/api/admin/docs":
                docs = _list_requirement_docs(proj)
                self._send_json(HTTPStatus.OK, {"items": docs})
                return

            if path == "/api/admin/doc":
                qs = parse_qs(parsed.query or "")
                rel_vals = qs.get("path") or qs.get("rel") or []
                rel = (rel_vals[0] if rel_vals else "").strip()
                file_path, text = _read_doc_under_docs(proj, rel)
                if file_path is None or text is None:
                    self._send_json(
                        HTTPStatus.NOT_FOUND,
                        {"error": "文档不存在或路径非法"},
                    )
                    return
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "path": file_path.relative_to(proj).as_posix(),
                        "content": text,
                    },
                )
                return

            if path == "/":
                if not index_path.is_file():
                    self._send_json(
                        HTTPStatus.NOT_FOUND,
                        {"error": "index.html 不存在"},
                    )
                    return
                raw = index_path.read_bytes()
                self._send_bytes(HTTPStatus.OK, raw, "text/html; charset=utf-8")
                return

            admin_aliases: dict[str, str] = {
                "/admin": "admin/index.html",
                "/admin/": "admin/index.html",
                "/admin/bugs": "admin/bugs.html",
                "/admin/bugs/": "admin/bugs.html",
                "/admin/docs": "admin/docs.html",
                "/admin/docs/": "admin/docs.html",
            }
            if path in admin_aliases:
                admin_file = web_root / admin_aliases[path]
                if admin_file.is_file():
                    self._send_bytes(
                        HTTPStatus.OK,
                        admin_file.read_bytes(),
                        "text/html; charset=utf-8",
                    )
                    return
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "未找到"})
                return

            rel = path.lstrip("/")
            candidate = (web_root / rel).resolve()
            try:
                candidate.relative_to(web_root.resolve())
            except ValueError:
                self._send_json(HTTPStatus.FORBIDDEN, {"error": "禁止访问"})
                return

            if not candidate.is_file():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "未找到"})
                return

            ctype, _ = mimetypes.guess_type(str(candidate))
            if not ctype:
                ctype = "application/octet-stream"
            self._send_bytes(HTTPStatus.OK, candidate.read_bytes(), ctype)

        def do_POST(self) -> None:
            if urlparse(self.path).path != "/api/feedback":
                self.send_error(HTTPStatus.NOT_FOUND)
                return

            length_hdr = self.headers.get("Content-Length")
            try:
                length = int(length_hdr) if length_hdr else 0
            except ValueError:
                length = 0
            raw_body = self.rfile.read(length) if length > 0 else b"{}"

            try:
                payload = json.loads(raw_body.decode("utf-8") or "{}")
            except json.JSONDecodeError:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "JSON 无效"},
                )
                return

            content = (payload.get("content") or "").strip()
            if not content:
                self._send_json(
                    HTTPStatus.BAD_REQUEST,
                    {"error": "content 不能为空"},
                )
                return

            user_id = (payload.get("user_id") or "h5-user").strip() or "h5-user"
            submitted_at = _now_iso_z()

            logger.info(
                "[节点=http.feedback] user_id=%s submitted_at=%s content=%s",
                user_id,
                submitted_at,
                preview_for_log(content),
            )

            with pipeline_lock:
                pl = pipeline_holder.get("pipeline")
                if pl is None:
                    self._send_json(
                        HTTPStatus.INTERNAL_SERVER_ERROR,
                        {"error": "流水线未初始化"},
                    )
                    return
                outcome = pl.handle_feedback(
                    FeedbackRequest(
                        user_id=user_id,
                        content=content,
                        submitted_at=submitted_at,
                    )
                )

            logger.info(
                "[节点=http.feedback.done] feedback_type=%s",
                outcome.classification.feedback_type.value,
            )
            self._send_json(HTTPStatus.OK, outcome_to_jsonable(outcome))

    return Handler


def run_web_server(
    host: str = "127.0.0.1",
    port: int = 8765,
    project_root: Path | None = None,
) -> None:
    root = (project_root or Path.cwd()).resolve()
    web_root = (root / "web").resolve()
    if not web_root.is_dir():
        raise FileNotFoundError(f"缺少 web 目录: {web_root}")

    configure_pipeline_logging()

    logger.info("[节点=http.startup] 正在初始化流水线（索引等）…")
    holder: dict[str, FeedbackPipeline | None] = {
        "pipeline": create_pipeline(root),
    }
    logger.info("[节点=http.startup] 流水线就绪")
    lock = Lock()
    handler_cls = make_handler(web_root, root, holder, lock)
    server = ThreadingHTTPServer((host, port), handler_cls)
    print(f"反馈助手 H5：http://{host}:{port}/  （Ctrl+C 退出）\n")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n已退出。")
    finally:
        server.server_close()
