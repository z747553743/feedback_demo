import argparse
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agentic_pipeline.chat_history import format_prior_turns_for_classifier
from agentic_pipeline.models import FeedbackOutcome, FeedbackRequest
from agentic_pipeline.services import configure_pipeline_logging
from agentic_pipeline.web_server import outcome_to_jsonable, run_web_server


def _now_iso_z() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _print_outcome(outcome: FeedbackOutcome) -> None:
    c = outcome.classification
    label = c.feedback_type.value
    if outcome.feature_doc:
        d = outcome.feature_doc
        print(f"\n助手：{d.content or '您说的功能《新产品功能需求》已记录，我们会尽快提上日程，敬请期待！'}")
        print()
        return
    print(f"\n助手：【{label}】{c.reason}")
    if outcome.consultation_reply:
        print(outcome.consultation_reply.message)
    if outcome.bug_record:
        b = outcome.bug_record
        print(b.detail)
    print()


def run_cli(project_root: Path | None = None) -> None:
    """终端交互：一问一答；空行或 quit / exit 结束。

    project_root 与 Web 模式一致：默认可执行文件所在目录，以便加载 example_code 与文档向量缓存。
    未传入时使用当前工作目录（与 bootstrap.create_pipeline 默认一致）。
    """
    from agentic_pipeline.bootstrap import create_pipeline

    configure_pipeline_logging()
    pipeline = create_pipeline(project_root)
    user_id = "interactive-user"
    cli_turns: list[dict[str, Any]] = []
    print("反馈助手已就绪。请输入问题或反馈（每轮一行）；空行或 quit / exit 退出。\n")

    while True:
        try:
            line = input("您：")
        except (EOFError, KeyboardInterrupt):
            print("\n再见。")
            return

        content = line.strip()
        if not content:
            print("再见。")
            return
        if content.lower() in {"quit", "exit", "q"}:
            print("再见。")
            return

        submitted_at = _now_iso_z()
        ctx = format_prior_turns_for_classifier(cli_turns)
        request = FeedbackRequest(
            user_id=user_id,
            content=content,
            submitted_at=submitted_at,
            conversation_history=ctx,
        )
        outcome = pipeline.handle_feedback(request)
        cli_turns.append(
            {
                "user_content": content,
                "submitted_at": submitted_at,
                "outcome": outcome_to_jsonable(outcome),
            }
        )
        _print_outcome(outcome)


def main() -> None:
    parser = argparse.ArgumentParser(description="反馈助手")
    parser.add_argument(
        "--cli",
        action="store_true",
        help="使用终端交互（默认启动 H5 网页）",
    )
    parser.add_argument("--host", default="127.0.0.1", help="H5 服务监听地址")
    parser.add_argument("--port", type=int, default=8765, help="H5 服务端口")
    parser.add_argument(
        "--project-root",
        type=Path,
        default=None,
        help="项目根目录（默认可执行文件所在目录）",
    )
    args = parser.parse_args()
    root = args.project_root or Path(__file__).resolve().parent

    if args.cli:
        run_cli(project_root=root)
    else:
        run_web_server(host=args.host, port=args.port, project_root=root)


if __name__ == "__main__":
    main()
