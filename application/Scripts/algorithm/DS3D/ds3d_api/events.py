from __future__ import annotations

import json
import sys
from dataclasses import dataclass
from typing import Any, Literal, Optional


EventType = Literal["stage", "progress", "artifact", "log", "error", "render_port"]


def emit(event: dict[str, Any]) -> None:
    """Emit a single JSONL event to stdout (flush immediately)."""
    sys.stdout.write(json.dumps(event, ensure_ascii=False) + "\n")
    sys.stdout.flush()


@dataclass(frozen=True, slots=True)
class EventEmitter:
    jobId: str

    def stage(self, name: str) -> None:
        emit({"type": "stage", "jobId": self.jobId, "name": name})

    def progress(self, stage: str, current: int, total: int, message: str = "") -> None:
        emit(
            {
                "type": "progress",
                "jobId": self.jobId,
                "stage": stage,
                "current": int(current),
                "total": int(total),
                "message": message,
            }
        )

    def artifact(self, kind: str, path: str) -> None:
        emit({"type": "artifact", "jobId": self.jobId, "kind": kind, "path": path})

    def log(self, level: str, message: str) -> None:
        emit({"type": "log", "jobId": self.jobId, "level": level, "message": message})

    def error(self, message: str, details: Optional[str] = None) -> None:
        payload: dict[str, Any] = {"type": "error", "jobId": self.jobId, "message": message}
        if details:
            payload["details"] = details
        emit(payload)

    def render_port(self, port: int) -> None:
        emit({"type": "render_port", "jobId": self.jobId, "port": int(port)})

