"""Command-line entry point for starting, inspecting, retrying and reviewing runs."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import sys
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from harness_demo.config import Settings
from harness_demo.errors import HarnessError, redact_secrets, validation_error_summary
from harness_demo.io import atomic_write_json, load_batch, load_review
from harness_demo.logging import configure_logging
from harness_demo.models import RunOutcome, RunState
from harness_demo.policy import load_policy
from harness_demo.providers.factory import create_provider
from harness_demo.providers.mock import MockAnalysisProvider
from harness_demo.service import HarnessService

LOGGER = logging.getLogger("harness_demo")


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="harness-demo",
        description="Durable text-moderation Harness with bounded LangGraph loops",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_common(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument("--database-url", help="Override HARNESS_DATABASE_URL")
        subparser.add_argument("--output-dir", type=Path, help="Override HARNESS_OUTPUT_DIR")

    run = subparsers.add_parser("run", help="Start a new batch")
    add_common(run)
    run.add_argument("--input", type=Path, required=True)
    run.add_argument("--run-id")
    run.add_argument("--policy", type=Path, help="Override HARNESS_POLICY_PATH")
    run.add_argument("--provider", choices=["openai", "mock"])

    resume = subparsers.add_parser("resume", help="Resume a pending human review")
    add_common(resume)
    resume.add_argument("--run-id", required=True)
    resume.add_argument("--review-file", type=Path, required=True)

    retry = subparsers.add_parser("retry", help="Resume a failed or incomplete graph task")
    add_common(retry)
    retry.add_argument("--run-id", required=True)
    retry.add_argument("--provider", choices=["openai", "mock"])

    status = subparsers.add_parser("status", help="Inspect current durable run state")
    add_common(status)
    status.add_argument("--run-id", required=True)
    status.add_argument(
        "--materialize",
        action="store_true",
        help="Atomically recreate the current result, review, or failure artifact",
    )
    return parser


def _settings(args: argparse.Namespace) -> Settings:
    updates: dict[str, Any] = {}
    if getattr(args, "database_url", None):
        updates["database_url"] = args.database_url
    if getattr(args, "policy", None):
        updates["policy_path"] = args.policy
    if getattr(args, "output_dir", None):
        updates["output_dir"] = args.output_dir
    if getattr(args, "provider", None):
        updates["provider"] = args.provider
    return Settings(**updates)


def _service(settings: Settings, *, needs_model: bool, needs_policy: bool) -> HarnessService:
    provider = create_provider(settings) if needs_model else MockAnalysisProvider()
    return HarnessService(
        settings=settings,
        provider=provider,
        policy=load_policy(settings.policy_path) if needs_policy else None,
    )


def _public_summary(outcome: RunOutcome, artifact: Path | None = None) -> dict[str, Any]:
    payload: dict[str, Any] = {"run_id": outcome.run_id, "state": outcome.state.value}
    if artifact:
        payload["artifact"] = str(artifact.resolve())
    if outcome.output:
        payload["summary"] = outcome.output.get("summary")
    if outcome.review_request:
        payload["pending_item_ids"] = [
            item["item_id"] for item in outcome.review_request.get("items", [])
        ]
        payload["interrupt_id"] = outcome.review_request.get("interrupt_id")
    if outcome.error:
        payload["error"] = outcome.error
    if outcome.pending_nodes:
        payload["pending_nodes"] = outcome.pending_nodes
    if outcome.checkpoint_created_at:
        payload["checkpoint_created_at"] = outcome.checkpoint_created_at.isoformat()
    if outcome.failed_node:
        payload["failed_node"] = outcome.failed_node
    return payload


def _persist_outcome(settings: Settings, outcome: RunOutcome) -> Path | None:
    artifact_path = settings.output_dir / f"{outcome.run_id}.outcome.json"
    if outcome.state is RunState.COMPLETED and outcome.output:
        return atomic_write_json(artifact_path, outcome.output)
    if outcome.state is RunState.NEEDS_REVIEW and outcome.review_request:
        return atomic_write_json(
            artifact_path,
            {
                "run_id": outcome.run_id,
                "state": outcome.state.value,
                "review_request": outcome.review_request,
            },
        )
    if outcome.state is RunState.FAILED:
        return atomic_write_json(
            artifact_path,
            {
                "run_id": outcome.run_id,
                "state": outcome.state.value,
                "error": outcome.error,
                "failed_node": outcome.failed_node,
                "pending_nodes": outcome.pending_nodes,
                "checkpoint_created_at": (
                    outcome.checkpoint_created_at.isoformat()
                    if outcome.checkpoint_created_at
                    else None
                ),
            },
        )
    return None


async def _run(args: argparse.Namespace) -> int:
    settings = _settings(args)
    configure_logging(settings.log_level)

    needs_model = args.command in {"run", "retry"}
    service = _service(
        settings,
        needs_model=needs_model,
        needs_policy=args.command == "run",
    )

    if args.command == "run":
        request = load_batch(args.input, max_bytes=settings.max_input_bytes)
        outcome = await service.start(request, run_id=args.run_id)
    elif args.command == "resume":
        review = load_review(args.review_file, max_bytes=settings.max_input_bytes)
        outcome = await service.resume_review(run_id=args.run_id, review=review)
    elif args.command == "retry":
        outcome = await service.retry_failed(run_id=args.run_id)
    else:
        outcome = await service.status(run_id=args.run_id)

    should_materialize = args.command != "status" or args.materialize
    artifact = _persist_outcome(settings, outcome) if should_materialize else None
    LOGGER.info(
        "run_operation_finished",
        extra={
            "event": "run_operation_finished",
            "run_id": outcome.run_id,
            "state": outcome.state.value,
            "artifact": str(artifact) if artifact else None,
        },
    )
    print(json.dumps(_public_summary(outcome, artifact), ensure_ascii=False, indent=2))
    if args.command == "status":
        return 0
    if outcome.state in {
        RunState.COMPLETED,
        RunState.INCOMPLETE,
        RunState.NOT_FOUND,
    }:
        return 0
    if outcome.state is RunState.NEEDS_REVIEW:
        return 2
    return 1


def main() -> None:
    args = _parser().parse_args()
    try:
        code = asyncio.run(_run(args))
    except (HarnessError, ValidationError, ValueError) as exc:
        # Do not include inputs, settings, or secrets in this log boundary.
        if isinstance(exc, ValidationError):
            detail = validation_error_summary(exc)
        else:
            detail = redact_secrets(str(exc))[:500]
        logging.getLogger("harness_demo").error(
            "command_failed",
            extra={"event": "command_failed", "error": detail},
        )
        print(
            json.dumps(
                {"state": "ERROR", "error": f"{type(exc).__name__}: {detail}"},
                ensure_ascii=False,
                indent=2,
            ),
            file=sys.stderr,
        )
        code = 1
    except Exception as exc:  # final process boundary; details may contain secrets
        logging.getLogger("harness_demo").error(
            "unexpected_command_failure",
            extra={
                "event": "unexpected_command_failure",
                "exception_type": type(exc).__name__,
            },
        )
        print(
            json.dumps(
                {
                    "state": "ERROR",
                    "error": f"{type(exc).__name__}: unexpected operation failure",
                },
                ensure_ascii=False,
                indent=2,
            ),
            file=sys.stderr,
        )
        code = 1
    raise SystemExit(code)


if __name__ == "__main__":
    main()
