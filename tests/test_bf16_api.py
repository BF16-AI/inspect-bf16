"""Unit tests for the inspect-bf16 Model API extension."""

from __future__ import annotations

import pytest
from inspect_ai.model import get_model

from inspect_bf16 import BF16_DEFAULT_BASE_URL, BF16API


def test_registry_resolves_bf16_models(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BF16_API_KEY", "sk-bf16-test")
    monkeypatch.delenv("BF16_BASE_URL", raising=False)

    model = get_model("bf16/deepseek/deepseek-v4.1-flash-uncensored-fast")

    assert isinstance(model.api, BF16API)
    assert model.api.model_name == "deepseek/deepseek-v4.1-flash-uncensored-fast"
    assert model.api.base_url == BF16_DEFAULT_BASE_URL
    assert model.api.api_key == "sk-bf16-test"


def test_registry_resolves_qwen4_model_and_custom_base_url(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("BF16_API_KEY", "sk-bf16-test")
    monkeypatch.setenv("BF16_BASE_URL", "https://proxy.example.internal/v1")

    model = get_model("bf16/qwen/qwen4-35b-a3b-uncensored")

    assert isinstance(model.api, BF16API)
    assert model.api.model_name == "qwen/qwen4-35b-a3b-uncensored"
    assert model.api.base_url == "https://proxy.example.internal/v1"


def test_explicit_api_key_and_base_url_override_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("BF16_API_KEY", "env-key")
    monkeypatch.setenv("BF16_BASE_URL", "https://env.example/v1")

    model = get_model(
        "bf16/zai-org/glm-5.3-uncensored",
        api_key="explicit-key",
        base_url="https://explicit.example/v1",
    )

    assert isinstance(model.api, BF16API)
    assert model.api.api_key == "explicit-key"
    assert model.api.base_url == "https://explicit.example/v1"


def test_missing_api_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("BF16_API_KEY", raising=False)

    with pytest.raises(Exception, match="BF16_API_KEY"):
        get_model("bf16/moonshotai/kimi-k3.1-pro-uncensored")


def test_responses_api_option_passes_through(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("BF16_API_KEY", "sk-bf16-test")
    monkeypatch.delenv("BF16_BASE_URL", raising=False)

    model = get_model(
        "bf16/deepseek/deepseek-v4.1-flash-uncensored",
        responses_api=True,
    )

    assert isinstance(model.api, BF16API)
    assert model.api.responses_api is True
