"""Debug utilities for DS3D algorithm.

This module provides a unified debug print function that properly handles
Chinese characters on Windows systems by ensuring UTF-8 encoding.
"""
from __future__ import annotations

import sys
import io


# 全局变量：确保UTF-8编码的stderr
_utf8_stderr = None


def _get_utf8_stderr():
    """Get a stderr wrapper with UTF-8 encoding."""
    global _utf8_stderr
    if _utf8_stderr is None:
        try:
            # 尝试重新包装stderr为UTF-8编码
            if hasattr(sys.stderr, 'buffer'):
                _utf8_stderr = io.TextIOWrapper(
                    sys.stderr.buffer,
                    encoding='utf-8',
                    errors='replace',
                    write_through=True
                )
            else:
                # 如果没有buffer属性，直接使用原始stderr
                _utf8_stderr = sys.stderr
        except Exception:
            _utf8_stderr = sys.stderr
    return _utf8_stderr


def debug_print(module: str, msg: str) -> None:
    """Print debug message to stderr with UTF-8 encoding support.

    Args:
        module: Module name for the debug prefix (e.g., "zero123", "pipeline")
        msg: Debug message to print (supports Chinese characters)
    """
    try:
        stderr = _get_utf8_stderr()
        output = f"[DEBUG {module}] {msg}\n"
        stderr.write(output)
        stderr.flush()
    except Exception:
        # 如果UTF-8输出失败，尝试ASCII安全输出
        try:
            safe_msg = msg.encode('ascii', errors='replace').decode('ascii')
            print(f"[DEBUG {module}] {safe_msg}", file=sys.stderr, flush=True)
        except Exception:
            pass


def create_debug_print(module: str):
    """Create a module-specific debug print function.

    Args:
        module: Module name for the debug prefix

    Returns:
        A function that takes a message and prints it with the module prefix
    """
    def _debug(msg: str) -> None:
        debug_print(module, msg)
    return _debug
