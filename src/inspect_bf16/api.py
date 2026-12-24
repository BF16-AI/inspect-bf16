"""bf16.ai ModelAPI provider for Inspect AI."""

from __future__ import annotations

from typing import Any, Literal

from inspect_ai.model import GenerateConfig
from inspect_ai.model._providers.openai_compatible import OpenAICompatibleAPI

BF16_DEFAULT_BASE_URL = "https://api.bf16.ai/v1"


class BF16API(OpenAICompatibleAPI):
    """Inspect AI provider targeting bf16.ai's OpenAI-compatible inference API.

    Use model names of the form ``bf16/<model-id>``, for example:

    - ``bf16/deepseek/deepseek-v4.1-flash-uncensored``
    - ``bf16/deepseek/deepseek-v4.1-flash-uncensored-fast``
    - ``bf16/zai-org/glm-5.3-uncensored``
    - ``bf16/zai-org/glm-5.4-uncensored``
    - ``bf16/zai-org/glm-5.3-flash-uncensored``
    - ``bf16/moonshotai/kimi-k3.1-pro-uncensored``
    - ``bf16/qwen/qwen4-35b-a3b-uncensored``

    Configure ``BF16_API_KEY`` in the environment (and optionally override the
    endpoint with ``BF16_BASE_URL``).
    """

    def __init__(
        self,
        model_name: str,
        base_url: str | None = None,
        api_key: str | None = None,
        config: GenerateConfig = GenerateConfig(),
        emulate_tools: bool = False,
        responses_api: bool | None = None,
        responses_store: bool | None = None,
        stream: bool | Literal["auto"] | None = None,
        strict_tools: bool = True,
        client_timeout: float | None = None,
        **model_args: Any,
    ) -> None:
        super().__init__(
            model_name=model_name,
            base_url=base_url,
            api_key=api_key,
            config=config,
            service="bf16",
            service_base_url=BF16_DEFAULT_BASE_URL,
            api_key_var="BF16_API_KEY",
            emulate_tools=emulate_tools,
            responses_api=responses_api,
            responses_store=responses_store,
            stream=stream,
            strict_tools=strict_tools,
            client_timeout=client_timeout,
            **model_args,
        )
