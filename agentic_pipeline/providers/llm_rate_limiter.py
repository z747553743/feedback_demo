from __future__ import annotations

import os
import threading
import time

# 全局大模型调用排队：默认 2 QPS；排队（含等待前置槽位）总超时默认 20s
_ARK_LLM_QPS = float(os.getenv("ARK_LLM_QPS", "2"))
_ARK_LLM_QUEUE_TIMEOUT_S = float(os.getenv("ARK_LLM_QUEUE_TIMEOUT_S", "20"))


class _GlobalLlmRateLimiter:
    """线程安全的全局速率限制：按「启动间隔」将请求均匀到不超过 qps。"""

    def __init__(self, qps: float, queue_timeout_s: float) -> None:
        self._interval = (1.0 / qps) if qps > 0 else 0.0
        self._queue_timeout_s = queue_timeout_s
        self._lock = threading.Lock()
        self._next_slot_monotonic = 0.0

    def acquire(self, timeout_s: float | None = None) -> bool:
        """获得一次调用许可前阻塞等待；若在 timeout 内无法排到队则返回 False。"""
        if self._interval <= 0:
            return True
        limit = self._queue_timeout_s if timeout_s is None else timeout_s
        deadline = time.monotonic() + limit
        with self._lock:
            now = time.monotonic()
            start = max(self._next_slot_monotonic, now)
            if start > deadline:
                return False
            self._next_slot_monotonic = start + self._interval
            sleep_s = start - now
        if sleep_s > 0:
            time.sleep(sleep_s)
        return True


_llm_rate_limiter = _GlobalLlmRateLimiter(_ARK_LLM_QPS, _ARK_LLM_QUEUE_TIMEOUT_S)

_LLM_QUEUE_FAIL_USER_MSG = "大模型遇到了问题，请稍后再试。"
