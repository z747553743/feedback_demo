from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

from agentic_pipeline.interfaces import BugStorage
from agentic_pipeline.models import BugRecord

from agentic_pipeline.providers.common import _log_preview

logger = logging.getLogger(__name__)


class JsonlBugStorage(BugStorage):
    def __init__(self, output_path: Path) -> None:
        self._output_path = output_path

    def append(self, bug: BugRecord) -> None:
        """Append bug record to jsonl file."""
        logger.info(
            "[节点=bug_storage.append] path=%s title=%s",
            self._output_path,
            _log_preview(bug.title, 80),
        )
        self._output_path.parent.mkdir(parents=True, exist_ok=True)
        row = {
            "user_id": bug.user_id,
            "submitted_at": bug.submitted_at,
            "bug_title": bug.title,
            "severity": bug.severity,
            "bug_detail": bug.internal_detail if bug.internal_detail is not None else bug.detail,
            "created_at": datetime.utcnow().isoformat(timespec="seconds") + "Z",
        }
        with self._output_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
