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
        # 使用实际训练步数（如果可用）
        step = self._get_actual_step(pl_module, trainer)
        self._emitter.progress("train", step, int(total))

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:  # noqa: ANN001
        # 使用实际训练步数（如果可用）
        step = self._get_actual_step(pl_module, trainer)
        if step % max(1, int(self._cfg.everyNSteps)) != 0:
            return
        total = _get_total_steps(trainer)
        self._emitter.progress("train", step, int(total))

    def _get_actual_step(self, pl_module, trainer) -> int:  # noqa: ANN001
        """获取实际训练步数（不受预览拖动影响）。"""
        # 优先使用模块的 actual_train_step 属性
        if hasattr(pl_module, 'actual_train_step'):
            return int(pl_module.actual_train_step)
        # 回退到 trainer.global_step
        return int(getattr(trainer, "global_step", 0))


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
        self._was_skipped = False

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx) -> None:  # noqa: ANN001
        req = self._preview_server.popLatestRequest()
        if req is not None:
            self._render_and_send(pl_module, req)
        is_dragging = self._preview_server.isDraggingActive()
        pl_module._preview_skip_train_batch = is_dragging  # noqa: SLF001
        self._was_skipped = is_dragging

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx) -> None:  # noqa: ANN001
        # 如果当前批次被跳过，修正 global_step
        if self._was_skipped:
            self._undo_global_step_increment(trainer)
            self._was_skipped = False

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

    def _undo_global_step_increment(self, trainer) -> None:  # noqa: ANN001
        """撤销因跳过批次而增加的 global_step。"""
        try:
            # PyTorch Lightning 1.x/2.x 兼容方式
            # 直接修改内部存储的 global_step
            loop = trainer.fit_loop
            if hasattr(loop, 'epoch_loop'):
                epoch_loop = loop.epoch_loop
                if hasattr(epoch_loop, 'global_step'):
                    current = int(epoch_loop.global_step)
                    epoch_loop.global_step = max(0, current - 1)
                elif hasattr(epoch_loop, '_global_step'):
                    current = int(epoch_loop._global_step)  # noqa: SLF001
                    epoch_loop._global_step = max(0, current - 1)  # noqa: SLF001
        except (AttributeError, TypeError):
            pass  # 如果修改失败，至少不会崩溃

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

