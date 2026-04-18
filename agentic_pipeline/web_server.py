"""内置 HTTP 服务：静态页、管理接口、WebSocket 反馈与聊天历史。"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from datetime import datetime, timezone
from http import HTTPStatus
from pathlib import Path
from threading import Lock
from typing import Any
from urllib.parse import unquote

from aiohttp import WSMsgType, web

from agentic_pipeline.bootstrap import create_pipeline
from agentic_pipeline.chat_history import ChatHistoryStore, format_prior_turns_for_classifier
from agentic_pipeline.models import (
    ClassificationResult,
    FeedbackOutcome,
    FeedbackRequest,
    FeedbackType,
)
from agentic_pipeline.providers import routing_async_hint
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


def outcome_to_jsonable(
    outcome: FeedbackOutcome, *, routing_only: bool = False
) -> dict[str, Any]:
    c = outcome.classification
    d: dict[str, Any] = {
        "feedback_type": c.feedback_type.value,
        "reason": c.reason,
    }
    if routing_only:
        d["routing_only"] = True
    if outcome.consultation_reply:
        d["consultation_reply"] = {"message": outcome.consultation_reply.message}
    if outcome.bug_record:
        b = outcome.bug_record
        d["bug_record"] = {
            "user_id": b.user_id,
            "submitted_at": b.submitted_at,
            "title": b.title,
            "detail": b.detail,
            "severity": b.severity,
        }
    if outcome.feature_doc:
        fd = outcome.feature_doc
        user_ack = fd.content
        d["feature_doc"] = {"message": user_ack}
        # 需求分支不向客户端暴露分类器 reason，与生成需求正文（仅存盘）隔离
        d["reason"] = user_ack
    return d


def _make_app(
    web_root: Path,
    project_root: Path,
    pipeline_holder: dict[str, FeedbackPipeline | None],
    pipeline_lock: Lock,
    chat_history: ChatHistoryStore,
) -> web.Application:
    proj = project_root.resolve()
    web_root = web_root.resolve()

    active_ws_by_user: dict[str, web.WebSocketResponse] = {}
    inflight_by_user: dict[str, dict[str, Any]] = {}
    ws_registry_lock = asyncio.Lock()

    async def register_ws(uid: str, websocket: web.WebSocketResponse) -> None:
        async with ws_registry_lock:
            active_ws_by_user[uid] = websocket

    async def unregister_ws(uid: str, websocket: web.WebSocketResponse) -> None:
        async with ws_registry_lock:
            if active_ws_by_user.get(uid) is websocket:
                active_ws_by_user.pop(uid, None)

    async def deliver_to_user(uid: str, obj: dict[str, Any]) -> bool:
        """向该用户当前活跃的 WebSocket 投递消息（支持断线重连后的新连接）。"""
        async with ws_registry_lock:
            target = active_ws_by_user.get(uid)
        if target is None or target.closed:
            return False
        try:
            await target.send_str(json.dumps(obj, ensure_ascii=False))
            return True
        except Exception as e:
            logger.warning("[节点=ws.deliver] 投递失败 user_id=%s err=%s", uid, e)
            return False

    async def api_admin_bugs(_request: web.Request) -> web.Response:
        items = _read_bugs_from_jsonl(proj)
        return web.json_response({"items": items})

    async def api_admin_docs(_request: web.Request) -> web.Response:
        docs = _list_requirement_docs(proj)
        return web.json_response({"items": docs})

    async def api_admin_doc(request: web.Request) -> web.Response:
        rel = (request.query.get("path") or request.query.get("rel") or "").strip()
        file_path, text = _read_doc_under_docs(proj, rel)
        if file_path is None or text is None:
            return web.json_response(
                {"error": "文档不存在或路径非法"},
                status=HTTPStatus.NOT_FOUND,
            )
        return web.json_response(
            {
                "path": file_path.relative_to(proj).as_posix(),
                "content": text,
            }
        )

    async def index_page(_request: web.Request) -> web.FileResponse:
        index_path = web_root / "index.html"
        if not index_path.is_file():
            return web.json_response(
                {"error": "index.html 不存在"},
                status=HTTPStatus.NOT_FOUND,
            )
        return web.FileResponse(index_path)

    def make_admin_handler(rel_path: str):
        async def handler(_request: web.Request) -> web.Response:
            admin_file = web_root / rel_path
            if admin_file.is_file():
                return web.FileResponse(admin_file)
            return web.json_response({"error": "未找到"}, status=HTTPStatus.NOT_FOUND)

        return handler

    async def api_feedback_post(request: web.Request) -> web.Response:
        try:
            payload = await request.json()
        except json.JSONDecodeError:
            return web.json_response({"error": "JSON 无效"}, status=HTTPStatus.BAD_REQUEST)

        content = (payload.get("content") or "").strip()
        if not content:
            return web.json_response(
                {"error": "content 不能为空"},
                status=HTTPStatus.BAD_REQUEST,
            )

        user_id = (payload.get("user_id") or "h5-user").strip() or "h5-user"
        submitted_at = _now_iso_z()

        logger.info(
            "[节点=http.feedback] user_id=%s submitted_at=%s content=%s",
            user_id,
            submitted_at,
            preview_for_log(content),
        )

        def run_pipeline() -> FeedbackOutcome:
            with pipeline_lock:
                pl = pipeline_holder.get("pipeline")
                if pl is None:
                    raise RuntimeError("流水线未初始化")
                turns = chat_history.load_turns(user_id)
                ctx = format_prior_turns_for_classifier(turns)
                return pl.handle_feedback(
                    FeedbackRequest(
                        user_id=user_id,
                        content=content,
                        submitted_at=submitted_at,
                        conversation_history=ctx,
                    )
                )

        try:
            outcome = await asyncio.to_thread(run_pipeline)
        except RuntimeError as e:
            return web.json_response({"error": str(e)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)

        outcome_json = outcome_to_jsonable(outcome)
        await asyncio.to_thread(
            chat_history.append_turn, user_id, content, outcome_json
        )

        logger.info(
            "[节点=http.feedback.done] feedback_type=%s",
            outcome.classification.feedback_type.value,
        )
        return web.json_response(outcome_json)

    async def websocket_feedback(request: web.Request) -> web.StreamResponse:
        ws = web.WebSocketResponse(heartbeat=30)
        await ws.prepare(request)

        pl_lock = pipeline_lock
        history_store = chat_history
        user_id: str | None = None

        async def send_json(obj: dict[str, Any]) -> None:
            await ws.send_str(json.dumps(obj, ensure_ascii=False))

        try:
            async for msg in ws:
                if msg.type == WSMsgType.TEXT:
                    try:
                        data = json.loads(msg.data)
                    except json.JSONDecodeError:
                        await send_json({"type": "error", "message": "JSON 无效"})
                        continue

                    mtype = (data.get("type") or "").strip()

                    if mtype == "ping":
                        out: dict[str, Any] = {"type": "pong", "t": _now_iso_z()}
                        ct = data.get("t")
                        if ct is not None:
                            out["client_t"] = ct
                        await send_json(out)
                        continue

                    if mtype == "init":
                        uid = (data.get("user_id") or "h5-user").strip() or "h5-user"
                        user_id = uid
                        await register_ws(uid, ws)
                        turns = await asyncio.to_thread(history_store.load_turns, uid)
                        async with ws_registry_lock:
                            inflight = inflight_by_user.get(uid)
                        inflight_payload = dict(inflight) if inflight else None
                        await send_json(
                            {
                                "type": "history",
                                "turns": turns,
                                "inflight": inflight_payload,
                            }
                        )
                        continue

                    if mtype == "message":
                        if user_id is None:
                            await send_json(
                                {
                                    "type": "error",
                                    "message": "请先发送 init（含 user_id）",
                                }
                            )
                            continue
                        content = (data.get("content") or "").strip()
                        if not content:
                            await send_json(
                                {"type": "error", "message": "content 不能为空"}
                            )
                            continue
                        request_id = str(uuid.uuid4())
                        submitted_at = _now_iso_z()
                        async with ws_registry_lock:
                            inflight_by_user[user_id] = {
                                "request_id": request_id,
                                "content": content,
                                "submitted_at": submitted_at,
                            }
                        await send_json(
                            {
                                "type": "accepted",
                                "request_id": request_id,
                                "content": content,
                                "submitted_at": submitted_at,
                            }
                        )
                        logger.info(
                            "[节点=ws.feedback] user_id=%s request_id=%s submitted_at=%s content=%s",
                            user_id,
                            request_id,
                            submitted_at,
                            preview_for_log(content),
                        )

                        def run_classify_only() -> ClassificationResult:
                            with pl_lock:
                                pl = pipeline_holder.get("pipeline")
                                if pl is None:
                                    raise RuntimeError("流水线未初始化")
                                turns = history_store.load_turns(user_id)
                                ctx = format_prior_turns_for_classifier(turns)
                                return pl.classify_feedback(
                                    FeedbackRequest(
                                        user_id=user_id,
                                        content=content,
                                        submitted_at=submitted_at,
                                        conversation_history=ctx,
                                    )
                                )

                        try:
                            classification = await asyncio.to_thread(run_classify_only)
                        except RuntimeError as e:
                            async with ws_registry_lock:
                                cur = inflight_by_user.get(user_id)
                                if cur and cur.get("request_id") == request_id:
                                    inflight_by_user.pop(user_id, None)
                            await deliver_to_user(
                                user_id,
                                {"type": "error", "message": str(e), "request_id": request_id},
                            )
                            continue

                        if classification.feedback_type in (
                            FeedbackType.BUG,
                            FeedbackType.FEATURE,
                        ):
                            hint = routing_async_hint(classification.feedback_type)
                            first_reason = classification.reason.rstrip()
                            if hint:
                                first_reason = f"{first_reason}\n\n{hint}"
                            partial_payload: dict[str, Any] = {
                                "feedback_type": classification.feedback_type.value,
                                "reason": first_reason,
                                "routing_only": True,
                            }
                            delivered_partial = await deliver_to_user(
                                user_id,
                                {
                                    "type": "outcome",
                                    "request_id": request_id,
                                    "outcome": partial_payload,
                                },
                            )
                            if not delivered_partial:
                                logger.warning(
                                    "[节点=ws.feedback] routing 首包未能投递 request_id=%s user_id=%s",
                                    request_id,
                                    user_id,
                                )

                        def run_finalize() -> FeedbackOutcome:
                            with pl_lock:
                                pl = pipeline_holder.get("pipeline")
                                if pl is None:
                                    raise RuntimeError("流水线未初始化")
                                turns = history_store.load_turns(user_id)
                                ctx = format_prior_turns_for_classifier(turns)
                                return pl.finalize_after_classify(
                                    FeedbackRequest(
                                        user_id=user_id,
                                        content=content,
                                        submitted_at=submitted_at,
                                        conversation_history=ctx,
                                    ),
                                    classification,
                                )

                        try:
                            outcome = await asyncio.to_thread(run_finalize)
                        except RuntimeError as e:
                            async with ws_registry_lock:
                                cur = inflight_by_user.get(user_id)
                                if cur and cur.get("request_id") == request_id:
                                    inflight_by_user.pop(user_id, None)
                            await deliver_to_user(
                                user_id,
                                {"type": "error", "message": str(e), "request_id": request_id},
                            )
                            continue

                        outcome_json = outcome_to_jsonable(outcome)
                        await asyncio.to_thread(
                            history_store.append_turn,
                            user_id,
                            content,
                            outcome_json,
                        )
                        async with ws_registry_lock:
                            cur = inflight_by_user.get(user_id)
                            if cur and cur.get("request_id") == request_id:
                                inflight_by_user.pop(user_id, None)
                        logger.info(
                            "[节点=ws.feedback.done] feedback_type=%s request_id=%s",
                            outcome.classification.feedback_type.value,
                            request_id,
                        )
                        delivered = await deliver_to_user(
                            user_id,
                            {
                                "type": "outcome",
                                "request_id": request_id,
                                "outcome": outcome_json,
                            },
                        )
                        if not delivered:
                            logger.warning(
                                "[节点=ws.feedback] outcome 未能投递（无活跃连接）request_id=%s user_id=%s",
                                request_id,
                                user_id,
                            )
                        continue

                    await send_json(
                        {"type": "error", "message": f"未知 type：{mtype}"}
                    )

                elif msg.type == WSMsgType.ERROR:
                    logger.warning("[节点=ws] WebSocket 错误")
                    break
        finally:
            if user_id is not None:
                await unregister_ws(user_id, ws)
            await ws.close()
        return ws

    app = web.Application()
    app.router.add_get("/", index_page)
    app.router.add_get("/api/admin/bugs", api_admin_bugs)
    app.router.add_get("/api/admin/docs", api_admin_docs)
    app.router.add_get("/api/admin/doc", api_admin_doc)
    app.router.add_post("/api/feedback", api_feedback_post)
    app.router.add_get("/ws", websocket_feedback)

    admin_aliases: dict[str, str] = {
        "/admin": "admin/index.html",
        "/admin/": "admin/index.html",
        "/admin/bugs": "admin/bugs.html",
        "/admin/bugs/": "admin/bugs.html",
        "/admin/docs": "admin/docs.html",
        "/admin/docs/": "admin/docs.html",
    }
    for path, rel in admin_aliases.items():
        app.router.add_get(path, make_admin_handler(rel))

    app.router.add_static("/", web_root, show_index=False)

    return app


async def _run_app(host: str, port: int, app: web.Application) -> None:
    runner = web.AppRunner(app)
    await runner.setup()
    site = web.TCPSite(runner, host, port)
    await site.start()
    await asyncio.Event().wait()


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
    chat_history = ChatHistoryStore(root)
    app = _make_app(web_root, root, holder, lock, chat_history)

    print(f"反馈助手 H5：http://{host}:{port}/  WebSocket：ws://{host}:{port}/ws  （Ctrl+C 退出）\n")

    try:
        asyncio.run(_run_app(host, port, app))
    except KeyboardInterrupt:
        print("\n已退出。")


__all__ = ["outcome_to_jsonable", "run_web_server"]
