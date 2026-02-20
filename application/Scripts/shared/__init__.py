"""Shared utilities used across subprocess entrypoints.

Keep this module lightweight and dependency-free so it can be imported
from worker processes before heavy libraries (torch/transformers) load.
"""

