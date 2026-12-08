"""Qwen4-35B-A3B Verified Test-Time Compute Cookbook (zero external dependencies)."""

from .client import chat_completion, chat_stream_uncapped, extract_python_block
from .diffcluster import solve_coding_diffcluster
from .tir_rsa import solve_with_rsa_tir, solve_with_tir_python
from .tools_longctx import call_tools_low_think, prefilter_long_context

__all__ = [
    "chat_completion",
    "chat_stream_uncapped",
    "extract_python_block",
    "solve_with_tir_python",
    "solve_with_rsa_tir",
    "solve_coding_diffcluster",
    "call_tools_low_think",
    "prefilter_long_context",
]
