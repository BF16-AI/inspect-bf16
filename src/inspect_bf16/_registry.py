"""Inspect AI entry point registration for the bf16.ai Model API."""

from inspect_ai.model import modelapi


@modelapi(name="bf16")
def bf16():
    from .api import BF16API

    return BF16API
