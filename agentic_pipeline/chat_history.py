"""按 user_id 持久化聊天轮次（JSONL，每用户一文件）。"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from threading import Lock
from typing import Any

logger = logging.getLogger(__name__)


def _now_iso_z() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _file_key(user_id: str) -> str:
    return hashlib.sha256(user_id.encode("utf-8")).hexdigest()


class ChatHistoryStore:
    """线程安全：同一进程内多连接并发追加。"""

    def __init__(self, project_root: Path) -> None:
        self._root = project_root.resolve()
        self._dir = (self._root / "data" / "chat_sessions").resolve()
        self._lock = Lock()

    def path_for(self, user_id: str) -> Path:
        return self._dir / f"{_file_key(user_id)}.jsonl"

    def append_turn(
        self,
        user_id: str,
        user_content: str,
        outcome: dict[str, Any],
    ) -> None:
        rec: dict[str, Any] = {
            "user_id": user_id,
            "submitted_at": _now_iso_z(),
            "user_content": user_content,
            "outcome": outcome,
        }
        path = self.path_for(user_id)
        line = json.dumps(rec, ensure_ascii=False) + "\n"
        with self._lock:
            self._dir.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as f:
                f.write(line)

    def load_turns(self, user_id: str, limit: int = 200) -> list[dict[str, Any]]:
        path = self.path_for(user_id)
        if not path.is_file():
            return []
        try:
            text = path.read_text(encoding="utf-8")
        except OSError as e:
            logger.warning("[chat_history] 读取失败 user_id=%s err=%s", user_id, e)
            return []
        lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
        if not lines:
            return []
        slice_lines = lines[-limit:] if limit > 0 else lines
        out: list[dict[str, Any]] = []
        for ln in slice_lines:
            try:
                out.append(json.loads(ln))
            except json.JSONDecodeError:
                logger.warning("[chat_history] 跳过无效 JSONL 行")
        return out


def format_prior_turns_for_classifier(
    turns: list[dict[str, Any]],
    *,
    max_chars: int = 12000,
) -> str:
    """将 JSONL 中已存储的多轮记录格式化为中文上下文，供大模型分类使用。"""
    if not turns:
        return ""
    blocks: list[str] = []
    for i, rec in enumerate(turns, start=1):
        user_content = str(rec.get("user_content") or "").strip()
        submitted_at = str(rec.get("submitted_at") or "").strip()
        outcome = rec.get("outcome")
        if not isinstance(outcome, dict):
            outcome = {}
        fb = str(outcome.get("feedback_type") or "").strip()
        reason = str(outcome.get("reason") or "").strip()
        summary = ""
        cr = outcome.get("consultation_reply")
        if isinstance(cr, dict):
            summary = str(cr.get("message") or "").strip()
        br = outcome.get("bug_record")
        if isinstance(br, dict) and not summary:
            summary = str(br.get("title") or "").strip()
        fd = outcome.get("feature_doc")
        if isinstance(fd, dict) and not summary:
            summary = str(fd.get("message") or fd.get("title") or "").strip()
        if len(summary) > 400:
            summary = summary[:399] + "…"
        line = (
            f"### 第{i}轮"
            + (f" ({submitted_at})" if submitted_at else "")
            + "\n"
            f"**用户**：{user_content}\n"
            f"**当时分类**：{fb or '（无）'}"
            + (f" — {reason}" if reason else "")
            + "\n"
        )
        if summary:
            line += f"**系统侧摘要**：{summary}\n"
        blocks.append(line.rstrip())
    text = "\n\n".join(blocks)
    if max_chars > 0 and len(text) > max_chars:
        text = "…（更早对话已截断）\n\n" + text[-max_chars:]
    return text


def prior_consultation_messages_from_classifier_context(ctx: str) -> list[str]:
    """从 `format_prior_turns_for_classifier` 产出的上下文中，提取此前各轮 consultation 分支下的系统侧摘要（咨询话术）。"""
    ctx = (ctx or "").strip()
    if not ctx:
        return []
    parts = re.split(r"(?=### 第\d+轮)", ctx)
    out: list[str] = []
    for part in parts:
        part = part.strip()
        if not part.startswith("### 第"):
            continue
        if not re.search(r"\*\*当时分类\*\*：\s*consultation\b", part):
            continue
        m = re.search(r"\*\*系统侧摘要\*\*：\s*([^\n]+)", part)
        if m:
            s = m.group(1).strip()
            if s:
                out.append(s)
    return out
