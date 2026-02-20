from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

from ds3d_api.events import EventEmitter
from ds3d_api.preview_socket import PreviewRequest, PreviewSocketServer


@dataclass(frozen=True, slots=True)
class JsonlTrainProgressConfig:
    everyNSteps: int = 5


class JsonlTrainProgressCallback:
    """PyTorch Lightning callback emitting JSONL progress events.

    We keep this class import-light: Lightning is imported lazily by the runner.
    """

    def __init__(self, emitter: EventEmitter, cfg: JsonlTrainProgressConfig | None = None) -> None:
        self._emitter = emitter
        self._cfg = cfg or JsonlTrainProgressConfig()

    # Lightning will call these if the object subclasses Callback. The runner will
    # wrap this into a real Callback via a small adapter for import isolation.
    def on_train_start(self, trainer, pl_module) -> None:  # noqa: ANN001
        total = _get_total_steps(trainer)
        self._emitter.stage("train")
        self._emitter.progress("train", int(getattr(trainer, "global_step", 0)), int(total))

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:  # noqa: ANN001
        step = int(getattr(trainer, "global_step", 0))
        if step % max(1, int(self._cfg.everyNSteps)) != 0:
            return
        total = _get_total_steps(trainer)
        self._emitter.progress("train", step, int(total))


@dataclass(frozen=True, slots=True)
class PreviewRenderCallbackConfig:
    autoRenderEveryNSteps: int = 10
    dragJpegQuality: int = 60
    idleJpegQuality: int = 80


class PreviewRenderCallback:
    """Non-blocking realtime preview callback.

    Notes:
    - Never blocks the training loop with while loops.
    - At most renders one frame in each hook call.
    """

    def __init__(
        self,
        preview_server: PreviewSocketServer,
        cfg: Optional[PreviewRenderCallbackConfig] = None,
    ) -> None:
        self._preview_server = preview_server
        self._cfg = cfg or PreviewRenderCallbackConfig()

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx) -> None:  # noqa: ANN001
        req = self._preview_server.popLatestRequest()
        if req is not None:
            self._render_and_send(pl_module, req)
        pl_module._preview_skip_train_batch = bool(self._preview_server.isDraggingActive())  # noqa: SLF001

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:  # noqa: ANN001
        step = int(getattr(trainer, "global_step", 0))
        if self._preview_server.isDraggingActive():
            return
        n = max(1, int(self._cfg.autoRenderEveryNSteps))
        if step % n != 0:
            return
        req = self._preview_server.getLastCameraRequest()
        if req is None:
            return
        self._render_and_send(pl_module, req)

    def _render_and_send(self, pl_module, req: PreviewRequest) -> None:  # noqa: ANN001
        out = pl_module.renderPreviewFrame(req)  # expected {"image": np.ndarray, "error": str}
        image = out.get("image")
        error = str(out.get("error", ""))
        if image is None:
            return
        jpeg_quality = self._cfg.dragJpegQuality if req.isDragging else self._cfg.idleJpegQuality
        self._preview_server.sendFrame(
            image=image,
            request_id=req.requestId,
            is_dragging=req.isDragging,
            error=error,
            jpeg_quality=jpeg_quality,
        )


def _get_total_steps(trainer) -> int:  # noqa: ANN001
    max_steps = int(getattr(trainer, "max_steps", 0) or 0)
    if max_steps > 0:
        return max_steps
    est = getattr(trainer, "estimated_stepping_batches", None)
    try:
        return int(est) if est is not None else 0
    except Exception:
        return 0

