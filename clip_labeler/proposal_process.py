from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import threading
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Protocol

from .runtime_paths import temporary_directory


CANCEL_GRACE_SECONDS = 10.0
TERMINATE_GRACE_SECONDS = 2.0
PROCESS_POLL_INTERVAL_SECONDS = 0.05


class _ManagedChildProcess(Protocol):
    pid: int

    def poll(self) -> int | None: ...

    def wait(self, timeout: float | None = None) -> int: ...

    def terminate(self) -> None: ...

    def kill(self) -> None: ...


def _proposal_worker_main(
    request_path: Path, events_path: Path, cancel_path: Path
) -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s proposal-worker: %(message)s",
        stream=sys.stderr,
    )
    logger = logging.getLogger("clip_labeler.proposal_worker")
    database = None
    try:
        request = json.loads(request_path.read_text(encoding="utf-8"))
        with events_path.open("a", encoding="utf-8", newline="\n") as events:
            def emit(event: dict[str, Any]) -> None:
                events.write(json.dumps(event, ensure_ascii=False) + "\n")
                events.flush()

            if cancel_path.exists():
                emit(
                    {
                        "type": "completed",
                        "payload": {"status": "cancelled", "candidate_count": 0},
                    }
                )
                return 0

            os.environ["OMP_NUM_THREADS"] = "1"
            os.environ["MKL_NUM_THREADS"] = "1"
            os.environ["OPENBLAS_NUM_THREADS"] = "1"
            import cv2

            cv2.setNumThreads(1)
            import torch

            torch.set_num_threads(1)
            torch.set_num_interop_threads(1)

            from .db import DatasetDatabase
            from .proposals import ProposalGenerationService

            database = DatasetDatabase(request["database_path"])
            service = ProposalGenerationService(
                database,
                config_path=Path(request["config_path"]),
            )
            result = service.generate_for_source(
                request["source_video_id"],
                maximum_duration_seconds=request["maximum_duration_seconds"],
                sample_interval_seconds=request["sample_interval_seconds"],
                minimum_confidence=request["minimum_confidence"],
                allow_regeneration=request["allow_regeneration"],
                generation_id=request["generation_id"],
                cancel_check=cancel_path.exists,
                progress_callback=lambda value: emit(
                    {"type": "progress", "payload": value}
                ),
            )
            emit({"type": "completed", "payload": result})
            logger.info(
                "Completed generation=%s status=%s proposals=%s.",
                request["generation_id"],
                result.get("status"),
                result.get("candidate_count"),
            )
        return 0
    except Exception as error:
        details = {
            "message": f"{type(error).__name__}: {error}",
            "traceback": traceback.format_exc(),
        }
        logger.error("Proposal generation failed:\n%s", details["traceback"])
        try:
            with events_path.open("a", encoding="utf-8", newline="\n") as events:
                events.write(
                    json.dumps(
                        {"type": "failed", "payload": details},
                        ensure_ascii=False,
                    ) + "\n"
                )
                events.flush()
        except OSError:
            logger.exception("Could not write the proposal failure event.")
            return 1
        return 0
    finally:
        if database is not None:
            database.close()


def _cancel_and_reap_process(
    process: _ManagedChildProcess,
    cancel_path: Path,
    *,
    logger: logging.Logger,
    generation_id: str,
) -> str:
    if process.poll() is not None:
        process.wait()
        return "already-exited"

    try:
        cancel_path.write_text("cancel", encoding="ascii")
    except OSError:
        logger.exception(
            "Could not write cancellation marker for proposal generation=%s.",
            generation_id,
        )

    try:
        process.wait(timeout=CANCEL_GRACE_SECONDS)
        return "cancelled"
    except subprocess.TimeoutExpired:
        logger.warning(
            "Proposal subprocess did not honor cancellation generation=%s; "
            "terminating owned process pid=%s.",
            generation_id,
            process.pid,
        )

    try:
        process.terminate()
    except OSError:
        if process.poll() is None:
            raise
    try:
        process.wait(timeout=TERMINATE_GRACE_SECONDS)
        return "terminated"
    except subprocess.TimeoutExpired:
        logger.error(
            "Proposal subprocess did not exit after terminate generation=%s; "
            "killing owned process pid=%s.",
            generation_id,
            process.pid,
        )

    try:
        process.kill()
    except OSError:
        if process.poll() is None:
            raise
    try:
        process.wait()
        return "killed"
    except subprocess.TimeoutExpired:
        # Guard against a Windows race where the process handle remains busy during
        # the first kill wait; always force a final reap before returning.
        try:
            process.kill()
        except OSError:
            if process.poll() is None:
                raise
        process.wait()
        return "killed"


def run_isolated_proposal_generation(
    request: dict[str, Any],
    *,
    cancel_check: Callable[[], bool],
    progress_callback: Callable[[dict[str, Any]], None],
) -> dict[str, Any]:
    project_root = Path(__file__).resolve().parents[1]
    environment = os.environ.copy()
    environment.update(
        {
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "OPENBLAS_NUM_THREADS": "1",
        }
    )
    started = time.monotonic()
    logger = logging.getLogger("clip_labeler.proposal_process")
    with temporary_directory("proposal-process") as directory:
        request_path = directory / "request.json"
        events_path = directory / "events.jsonl"
        cancel_path = directory / "cancel"
        log_path = directory / "worker.log"
        request_path.write_text(
            json.dumps(request, ensure_ascii=False), encoding="utf-8"
        )
        events_path.touch()
        terminal = None
        cancel_sent = False
        cancellation_outcome = None
        last_progress_percent = -10
        process = None
        with events_path.open("r", encoding="utf-8") as events, log_path.open(
            "w+", encoding="utf-8"
        ) as worker_log:
            process = subprocess.Popen(
                [
                    sys.executable,
                    "-u",
                    "-m",
                    "clip_labeler.proposal_process",
                    "--worker",
                    str(request_path),
                    str(events_path),
                    str(cancel_path),
                ],
                cwd=project_root,
                env=environment,
                stdout=worker_log,
                stderr=subprocess.STDOUT,
            )
            logger.info(
                "Started proposal subprocess pid=%s source=%s generation=%s thread=%s.",
                process.pid,
                request["source_video_id"],
                request["generation_id"],
                threading.get_ident(),
            )
            try:
                while True:
                    if cancel_check() and not cancel_sent and process.poll() is None:
                        cancel_sent = True
                        cancellation_outcome = _cancel_and_reap_process(
                            process,
                            cancel_path,
                            logger=logger,
                            generation_id=request["generation_id"],
                        )
                        logger.info(
                            "Proposal subprocess cancellation outcome generation=%s "
                            "outcome=%s.",
                            request["generation_id"],
                            cancellation_outcome,
                        )
                    line = events.readline()
                    if not line:
                        if process.poll() is not None:
                            break
                        time.sleep(PROCESS_POLL_INTERVAL_SECONDS)
                        continue
                    try:
                        event = json.loads(line)
                    except json.JSONDecodeError:
                        logger.warning("Ignoring malformed proposal worker event.")
                        continue
                    if not isinstance(event, dict):
                        logger.warning("Ignoring non-object proposal worker event.")
                        continue
                    event_type = event.get("type")
                    payload = event.get("payload")
                    if terminal is not None:
                        raise RuntimeError(
                            "Proposal inference subprocess emitted an event after "
                            "its terminal result."
                        )
                    if event_type == "progress":
                        if not isinstance(payload, dict):
                            raise RuntimeError(
                                "Proposal inference subprocess emitted malformed progress."
                            )
                        try:
                            percent = int(payload.get("percent", 0))
                        except (TypeError, ValueError) as error:
                            raise RuntimeError(
                                "Proposal inference subprocess emitted invalid progress."
                            ) from error
                        if not 0 <= percent <= 100:
                            raise RuntimeError(
                                "Proposal inference subprocess emitted progress "
                                "outside 0–100 percent."
                            )
                        message = payload.get("message", "Analyzing video")
                        if not isinstance(message, str):
                            raise RuntimeError(
                                "Proposal inference subprocess emitted an invalid "
                                "progress message."
                            )
                        payload = {**payload, "percent": percent, "message": message}
                        if percent >= last_progress_percent + 10:
                            logger.info(
                                "Proposal subprocess progress generation=%s percent=%s "
                                "message=%s elapsed_seconds=%.3f.",
                                request["generation_id"],
                                percent,
                                payload.get("message", ""),
                                time.monotonic() - started,
                            )
                            last_progress_percent = percent
                        progress_callback(payload)
                    elif event_type == "completed":
                        if not isinstance(payload, dict) or payload.get("status") not in {
                            "completed",
                            "cancelled",
                            "duplicate",
                        }:
                            raise RuntimeError(
                                "Proposal inference subprocess emitted an invalid "
                                "completion result."
                            )
                        terminal = (event_type, payload)
                    elif event_type == "failed":
                        if not isinstance(payload, dict) or not isinstance(
                            payload.get("message"), str
                        ):
                            raise RuntimeError(
                                "Proposal inference subprocess emitted an invalid "
                                "failure result."
                            )
                        terminal = (event_type, payload)
                    else:
                        logger.warning(
                            "Ignoring unknown proposal worker event type=%r.",
                            event_type,
                        )

                return_code = process.wait()
                elapsed = time.monotonic() - started
                if return_code != 0:
                    worker_log.flush()
                    worker_log.seek(0)
                    log_tail = worker_log.read()[-8000:]
                    logger.error(
                        "Proposal subprocess exited abnormally pid=%s generation=%s "
                        "exit_code=%s hex_exit_code=0x%08X elapsed_seconds=%.3f:\n%s",
                        process.pid,
                        request["generation_id"],
                        return_code,
                        return_code & 0xFFFFFFFF,
                        elapsed,
                        log_tail,
                    )
                    if cancellation_outcome in {"terminated", "killed"}:
                        raise RuntimeError(
                            "Proposal inference subprocess was terminated after it "
                            "did not respond to cancellation; "
                            f"exit code {return_code}."
                        )
                    raise RuntimeError(
                        "Proposal inference subprocess exited abnormally "
                        f"(code {return_code}, 0x{return_code & 0xFFFFFFFF:08X}); "
                        "the application stayed isolated. See the Clip Labeler log for details."
                    )
                if cancellation_outcome in {"terminated", "killed"}:
                    raise RuntimeError(
                        "Proposal inference subprocess was terminated after it did "
                        "not respond to cancellation; the generation is incomplete."
                    )
                if terminal is None:
                    raise RuntimeError(
                        "Proposal inference subprocess exited without a valid terminal "
                        "result; the generation is incomplete."
                    )
                if terminal[0] == "failed":
                    details = terminal[1]
                    worker_log.flush()
                    worker_log.seek(0)
                    log_tail = worker_log.read()[-8000:]
                    logger.error(
                        "Proposal subprocess traceback generation=%s:\n%s\n%s",
                        request["generation_id"],
                        details.get("traceback", "No traceback was provided."),
                        log_tail,
                    )
                    raise RuntimeError(details["message"])
                logger.info(
                    "Proposal subprocess completed pid=%s generation=%s "
                    "elapsed_seconds=%.3f.",
                    process.pid,
                    request["generation_id"],
                    elapsed,
                )
                return terminal[1]
            except BaseException:
                if process.poll() is None:
                    _cancel_and_reap_process(
                        process,
                        cancel_path,
                        logger=logger,
                        generation_id=request["generation_id"],
                    )
                else:
                    process.wait()
                raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--worker", nargs=3, metavar=("REQUEST", "EVENTS", "CANCEL"))
    arguments = parser.parse_args(argv)
    if arguments.worker is None:
        parser.error("worker request, event, and cancel file paths are required.")
    request_path, events_path, cancel_path = map(Path, arguments.worker)
    return _proposal_worker_main(request_path, events_path, cancel_path)


if __name__ == "__main__":
    raise SystemExit(main())
