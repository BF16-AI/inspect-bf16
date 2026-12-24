# inspect-bf16

[Inspect AI](https://inspect.aisi.org.uk/) Model API extension for [bf16.ai](https://bf16.ai) — 1M-context uncensored open-weight inference with zero prompt/response retention (ZDR), tool calling, reasoning, and vision support.

## Installation

```bash
pip install git+https://github.com/BF16-AI/inspect-bf16.git
```

## Configuration

Create an API key at [bf16.ai/dashboard/keys](https://bf16.ai/dashboard/keys) and export it:

```bash
export BF16_API_KEY="sk-bf16-v1-..."
# Optional base URL override (defaults to https://api.bf16.ai/v1):
# export BF16_BASE_URL="https://api.bf16.ai/v1"
```

## Usage

Once installed, Inspect AI automatically discovers the `bf16` model provider via its `inspect_ai` entry point:

```bash
inspect eval eval.py --model bf16/deepseek/deepseek-v4.1-flash-uncensored-fast
```

Or from Python:

```python
from inspect_ai.model import get_model

model = get_model("bf16/qwen/qwen4-35b-a3b-uncensored")
```

### Supported Models

All live models from `GET https://api.bf16.ai/v1/models` work directly with the `bf16/` prefix, including:

- `bf16/deepseek/deepseek-v4.1-flash-uncensored-fast`
- `bf16/deepseek/deepseek-v4.1-flash-uncensored`
- `bf16/zai-org/glm-5.3-flash-uncensored`
- `bf16/zai-org/glm-5.3-uncensored`
- `bf16/zai-org/glm-5.4-uncensored` (slower output than GLM-5.3)
- `bf16/moonshotai/kimi-k3.1-pro-uncensored`
- `bf16/qwen/qwen4-35b-a3b-uncensored`

Both Chat Completions (`/v1/chat/completions`, default) and Responses API (`-M responses_api=true`) are supported.

## Development

```bash
pip install -e . pytest
pytest -v
```

## License

MIT — see [LICENSE](LICENSE).
