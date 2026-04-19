"""跨模块共享的轻量工具函数。"""


def _log_preview(text: str, max_len: int = 200) -> str:
    one = " ".join(text.split())
    if len(one) <= max_len:
        return one
    return one[: max_len - 1] + "…"
