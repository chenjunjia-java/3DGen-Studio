from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from model_hub.models.download_state import DownloadState


@dataclass(frozen=True, slots=True)
class StateSnapshot:
    downloads: dict[str, DownloadState]


class StateStore:
    """Persists download state into a single JSON file.

    Robust to missing or malformed files.
    """

    def __init__(self, state_file: Path) -> None:
        self._state_file = state_file

    def load(self) -> tuple[StateSnapshot, str | None]:
        try:
            if not self._state_file.exists():
                return StateSnapshot(downloads={}), None
            text = self._state_file.read_text(encoding="utf-8")
            payload = json.loads(text) if text.strip() else {}
            raw_downloads = payload.get("downloads", {})
            if not isinstance(raw_downloads, dict):
                raise ValueError("state.json: 'downloads' must be an object")
            downloads: dict[str, DownloadState] = {}
            for model_id, raw in raw_downloads.items():
                if isinstance(raw, dict):
                    downloads[str(model_id)] = DownloadState.fromMapping(raw, str(model_id))
            return StateSnapshot(downloads=downloads), None
        except Exception as exc:  # noqa: BLE001 - resilient startup
            return StateSnapshot(downloads={}), f"读取 state.json 失败，已忽略并重置：{exc}"

    def save(self, snapshot: StateSnapshot) -> tuple[bool, str | None]:
        try:
            self._state_file.parent.mkdir(parents=True, exist_ok=True)
            payload: dict[str, Any] = {
                "version": 1,
                "downloads": {k: v.toJson() for k, v in snapshot.downloads.items()},
            }
            tmp = self._state_file.with_suffix(self._state_file.suffix + ".tmp")
            tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(self._state_file)
            return True, None
        except Exception as exc:  # noqa: BLE001 - tolerate IO issues
            return False, f"保存 state.json 失败：{exc}"

