# Usage Guide

This document covers running `llm-infer` as a local inference server: install path per engine,
configuration, CLI commands, and the OpenAI-compatible HTTP API.

For using `llm-infer` as a Python client library against remote LLM endpoints (OpenAI, Anthropic,
Vertex, or a running `llm-infer` server), see [client.md](client.md).

## Getting Started

`llm-infer serve` runs a local inference server that exposes an OpenAI-compatible HTTP API on
port 8000. Five engines are available; each has different prerequisites.

| Engine        | Extras      | External prereqs                                | Best for                     |
|---------------|-------------|-------------------------------------------------|------------------------------|
| `ollama`      | `[runtime]` | Ollama binary; model pulled                     | Getting started; CPU or GPU  |
| `vllm-server` | `[cuda]`    | CUDA-capable GPU + drivers                      | Production (recommended)     |
| `vllm`        | `[cuda]`    | CUDA-capable GPU + drivers                      | Dynamic LoRA adapters        |
| `native`      | `[runtime]` | CUDA GPU + drivers; local HF weights            | Learning; experimentation    |
| `peft`        | `[runtime]` | CUDA GPU + drivers; local HF weights            | PROMPT/PREFIX/P_TUNING       |

See [engines.md](engines.md) for the trade-offs between engines and how each one works.

### Serving with Ollama

Ollama is the simplest path and works on CPU or GPU. `llm-infer` starts and stops the Ollama
daemon itself — no need to run `ollama serve` separately.

```bash
# 1. Install the Ollama binary (one-time per machine)
curl -fsSL https://ollama.com/install.sh | sh

# 2. Pull the model
ollama pull qwen2.5:0.5b

# 3. Install llm-infer with the runtime extras
pip install 'llm-infer[runtime]'

# 4. Serve — llm-infer spawns `ollama serve` in the background
llm-infer serve --engine ollama --model qwen2.5:0.5b

# 5. Verify from another terminal
curl http://localhost:8000/v1/models
llm-infer query "What is 2 + 2?"
```

To connect to an already-running Ollama server instead of managing one, set
`engines.ollama.auto_start: false` in `etc/ollama.yaml` and point `engines.ollama.host` at it.

### Serving with vLLM Server (production)

`vllm-server` runs `vllm serve` as a subprocess and connects to it over its OpenAI-compatible HTTP
API. This is the recommended production path — all vLLM optimizations (continuous batching,
chunked prefill, prefix caching, speculative decoding, server-side tool-call parsing) are
available.

```bash
# 1. Install with GPU extras (requires CUDA-capable GPU + drivers)
pip install 'llm-infer[cuda]'

# 2. Serve — weights are pulled from HuggingFace on first run
llm-infer serve --engine vllm-server --model-path Qwen/Qwen2.5-7B-Instruct

# 3. Verify
curl http://localhost:8000/v1/models
```

Local model weights work too — pass the directory instead of the HuggingFace id:

```bash
llm-infer serve --engine vllm-server --model-path /path/to/model-dir
```

### Serving with vLLM (Python API)

Same install as `vllm-server`. Runs vLLM's `LLM` class in-process — simpler deployment (single
process) and supports dynamic LoRA adapter loading at request time, but lacks some optimizations
available in `vllm-server` (full continuous batching, chunked prefill, server-side tool-call
parsing). See [engines.md](engines.md#vllm-engine-python-api) for the comparison.

```bash
pip install 'llm-infer[cuda]'
llm-infer serve --engine vllm --model-path Qwen/Qwen2.5-7B-Instruct
```

### Serving with the native engine

The native engine is a custom PyTorch implementation with PagedAttention and FlashInfer, intended
for learning and experimentation. Full visibility into the inference pipeline (scheduler, KV
cache, attention backend, sampler).

```bash
# 1. Install with runtime extras (CUDA GPU + drivers required)
pip install 'llm-infer[runtime]'

# 2. Download model weights to a local directory
huggingface-cli download Qwen/Qwen2.5-1.5B-Instruct --local-dir ./models/qwen2.5-1.5b

# 3. Serve
llm-infer serve --engine native --model-path ./models/qwen2.5-1.5b
```

### Serving with the PEFT engine

The PEFT engine handles PROMPT_TUNING, PREFIX_TUNING, and P_TUNING adapters that vLLM's
`--enable-lora` doesn't support. Uses HuggingFace Transformers directly.

```bash
pip install 'llm-infer[runtime]'
llm-infer serve --engine peft --model-path /path/to/base-model
```

For LoRA adapters, use `vllm` or `vllm-server` instead — better performance.

### Customizing configuration

`llm-infer` ships a default `etc/` inside the package with sensible defaults for each engine. To
override — change ports, model locations, engine tuning, or add per-model entries — see
[Configuration](#configuration) below and [config.md](config.md).

## Configuration

Configuration uses YAML files with the primary config at `etc/llm-infer.yaml`.

### Configuration Priority

Model selection follows this priority:
1. CLI `--model-path` (absolute path)
2. CLI `--model` (model name; resolved from `models.locations` for local-file engines, or passed
   through directly for Ollama)
3. `models.default` in the config; `INFRA_MODELS_DEFAULT=<name>` overrides it at runtime

Embedding models are marked per model with `task: embed`; there is no separate embedding default.

### Main Configuration File

The packaged `etc/llm-infer.yaml` pulls each section from its own file with `!include`.
[`examples/llm-infer.yaml`](examples/llm-infer.yaml) is a complete configuration in one file,
with every section. A test loads it and fails on any key llm-infer doesn't read, so it stays
current. Use it with `llm-infer --etc-dir docs/examples serve`, or copy it as a starting point.
An excerpt:

```yaml
backends:
  engine: ollama                # ollama | vllm | vllm-server | native | peft

models:
  locations:
    - !path /srv/models
  default: qwen2.5-7b-instruct  # Served when --model / --model-path is omitted
  models:
    qwen2.5-7b-instruct:
      ollama: qwen2.5:7b        # Name in Ollama's registry
      vllm:                     # Applied to the vllm or vllm-server engine
        gpu_memory_gb: 20.0
    bge-small-en-v1.5:
      task: embed

dispatch:
  handler:
    primary: concurrent_http    # HTTP engines (vllm-server, ollama)
    fallback: bounded           # In-process engines (native, vllm)
  max_pending: 10

api:
  host: 0.0.0.0
  port: 8000
```

### Engine Selection

The default engine is **Ollama**. Override with `--engine`.

**Ollama Engine** (default) - Easiest to get started:
- Uses Ollama for model management and inference
- Auto-detects GPU/CPU - works on any machine
- Simple model setup: `ollama pull <model>`
- Auto-starts Ollama server if not running
- **Quickstart**: `llm-infer serve --engine ollama --model qwen2.5:0.5b`

**vLLM Engine** - For production (Python API):
- Production-grade PagedAttention and continuous batching
- Tensor parallelism for multi-GPU setups
- Prefix caching and speculative decoding
- Supports dynamic LoRA adapter loading
- **Install**: `pip install vllm`

**vLLM Server Engine** - For production (HTTP API):
- Same as vLLM but uses `vllm serve` subprocess
- OpenAI-compatible HTTP API internally
- Pre-registered LoRA adapters only (at startup)
- **Install**: `pip install vllm`

**Native Engine** - For learning and research:
- Full visibility into the inference pipeline
- Custom implementation using PyTorch and FlashInfer
- Best for understanding how inference works
- **Install**: `pip install 'llm-infer[runtime]'`

### Quantization

The system auto-detects quantization from model config. Supported formats:

| Format | Bits | Description |
|--------|------|-------------|
| AWQ | 4 | Activation-aware Weight Quantization |
| FP8 | 8 | 8-bit floating point |

For native engine, kernel selection:
- `marlin`: Fast Marlin kernels (recommended)
- `pytorch`: Reference PyTorch implementation

### Dispatch Handlers

`dispatch.handler.primary` is used for the HTTP engines (vllm-server, ollama),
`dispatch.handler.fallback` for the in-process engines (native, vllm).

| Handler | Behavior |
|---------|----------|
| `sequential` | One request at a time (simplest) |
| `bounded` | Bounded queue with backpressure (in-process engines) |
| `concurrent_http` | Parallel requests to the engine's HTTP server (vllm-server, ollama only) |

### Model-Specific Configuration

Per-model settings in `etc/models.yaml`:

```yaml
models:
  qwen3-4b-instruct:
    system_prompt: "You are a helpful assistant."
    think:
      default: false
      enable_suffix: " /think"
      disable_suffix: " /no_think"
      system_prompt: "Reason step by step in <think> tags."
      tags:
        open: ["<think>"]
        close: ["</think>"]

defaults:
  system_prompt: null
  think:
    default: false
```

## CLI Commands

### `llm-infer serve`

Start the inference server. Defaults to Ollama engine.

```bash
# With Ollama (default)
llm-infer serve --model qwen2.5:0.5b

# With vLLM
llm-infer serve --engine vllm --model-path /path/to/model

# With config file (a global option: before the subcommand)
llm-infer --config etc/llm-infer.yaml serve

# With model name (resolved from models.locations)
llm-infer serve --model qwen2.5-1.5b
```

Options:
- `--engine`: Inference backend (default: `ollama`): `ollama` | `vllm` | `vllm-server` |
  `native` | `peft`
- `--model-path`: Direct path to model directory
- `--model`: Model name to load
- `--models-dir`: Directory to resolve `--model` in (default: `models.locations`)
- `--model-template`: Use another configured model's settings for a model not in the config
- `--list-models`: List the configured models and exit
- `--handler`: Request handler type (`sequential` | `bounded`)
- `--port`: Override server port
- `--host`: Override server host
- `-o, --override KEY=VALUE`: Override a config value (e.g. `-o engines.vllm_server.port=8401`)
- `-- ARGS`: Arguments after `--` are passed to `vllm serve` (`vllm-server` engine only)

Global options go before the subcommand (`llm-infer [global options] serve ...`):
- `--config, -c`: Config file path; with `--etc-dir`, a file name in that directory
- `--etc-dir`: Configuration directory (default: project-local `etc/`, the user overlay, or the
  `llm_infer/etc/` shipped in the wheel)
- `--log-level, -l`: Log level

### `llm-infer query`

Send queries to a running server.

```bash
# Simple query
llm-infer query "What is 2+2?"

# With streaming
llm-infer query --stream "Explain quantum computing"

# Custom parameters
llm-infer query --max-tokens 200 --temperature 0.7 "Write a poem"

# Target specific server
llm-infer query --url http://localhost:8000 "Hello"
```

Options:
- `--stream, -s`: Stream response tokens
- `--max-tokens`: Maximum tokens to generate
- `--temperature`: Sampling temperature (0-2)
- `--url`: Server URL (default: `http://localhost:8000`)

### `llm-infer metrics`

Display server metrics.

```bash
llm-infer metrics
```

### `llm-infer compat`

Compatibility specification tools.

```bash
# Generate compat spec
llm-infer compat generate

# Check existing spec
llm-infer compat check
```

## API Reference

The server provides OpenAI-compatible endpoints.

### Chat Completions

```http
POST /v1/chat/completions
```

Request:
```json
{
  "model": "default",
  "messages": [
    {"role": "system", "content": "You are helpful."},
    {"role": "user", "content": "Hello!"}
  ],
  "max_tokens": 100,
  "temperature": 0.7,
  "stream": false,
  "stop": ["\n\n"]
}
```

Unset `temperature` and `top_p` default to 1.0, as in the OpenAI API; `top_k`, `min_p` and
`presence_penalty` are sent only when the request sets them. Fields llm-infer does not interpret,
such as `min_p`, `presence_penalty` or `thinking_token_budget`, go to the vLLM server or Ollama
as given; the backend decides what it accepts. `reasoning_effort` turns reasoning off (`none`) or
on (any other level) and is also sent as given. Reasoning the backend returns as its own field
(vLLM server with `reasoning_parser` set, Ollama's `thinking`) comes back in `reasoning` as is,
whatever `reasoning_effort` says; the model config's `think.tags` only split reasoning out of
text that carries it inline, and only when reasoning is on. On Ollama, llm-infer switches
reasoning only through the model config's think suffix and system prompt; it does not set
Ollama's own `think` field, so a model that thinks by default and has no configured suffix keeps
its default. For
Ollama, set
`temperature`, `top_p` and `top_k` as request fields, and other sampling settings inside
`options` (`"options": {"min_p": 0.05}`); a request's `options` are merged with the ones
llm-infer sets, and llm-infer's win.
`chat_template_kwargs` (vLLM server only) is merged with the model's; for models whose config
sets `enable_thinking`, `reasoning_effort` decides its value.

Response:
```json
{
  "id": "chatcmpl-abc123",
  "object": "chat.completion",
  "created": 1234567890,
  "model": "qwen2.5-1.5b",
  "choices": [{
    "index": 0,
    "message": {
      "role": "assistant",
      "content": "Hello! How can I help you today?"
    },
    "finish_reason": "stop"
  }],
  "usage": {
    "prompt_tokens": 12,
    "completion_tokens": 8,
    "total_tokens": 20
  }
}
```

### Text Completions (Legacy)

```http
POST /v1/completions
```

Request:
```json
{
  "model": "default",
  "prompt": "The capital of France is",
  "max_tokens": 50,
  "temperature": 0.0
}
```

### Streaming

Set `stream: true` in request. Response uses Server-Sent Events:

```
data: {"id":"chatcmpl-abc","choices":[{"delta":{"content":"Hello"}}]}

data: {"id":"chatcmpl-abc","choices":[{"delta":{"content":"!"}}]}

data: [DONE]
```

### Model List

```http
GET /v1/models
```

Response:
```json
{
  "object": "list",
  "data": [{
    "id": "qwen2.5-1.5b",
    "object": "model",
    "created": 1234567890,
    "owned_by": "local"
  }]
}
```

### Health Check

```http
GET /health
```

Response:
```json
{"status": "healthy"}
```

### Metrics

```http
GET /metrics
```

Returns structured JSON metrics (not Prometheus text-exposition).

## Using with OpenAI SDK

The API is compatible with the OpenAI Python SDK:

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="not-needed",  # No auth required
)

response = client.chat.completions.create(
    model="default", messages=[{"role": "user", "content": "Hello!"}], max_tokens=100
)

print(response.choices[0].message.content)
```

Streaming:

```python
stream = client.chat.completions.create(
    model="default",
    messages=[{"role": "user", "content": "Tell me a story"}],
    stream=True,
)

for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="")
```

## Environment Variables

| Variable | Description |
|----------|-------------|
| `CUDA_VISIBLE_DEVICES` | GPU selection |
| `HF_TOKEN` | HuggingFace token for gated models |

## Performance Tuning

### Native Engine

1. **Use FlashInfer**: Set `attention_backend: flashinfer` (default)
2. **Increase batch size**: Higher `max_batch_size` for throughput
3. **Adjust blocks**: More `num_blocks` for longer contexts
4. **Enable torch.compile**: For reduced CPU overhead (incompatible with FlashInfer)

### vLLM Engine

1. **Memory utilization**: Increase `gpu_memory_utilization` (default 0.9)
2. **Prefix caching**: Enable for repeated prefixes
3. **Tensor parallelism**: Use multiple GPUs with `tensor_parallel_size`
4. **Speculative decoding**: Configure draft model for faster decoding

### Ollama Engine

1. **Context size**: Set `num_ctx` for larger context windows
2. **GPU layers**: Use `num_gpu: 0` for CPU-only, or specific number for partial offload
3. **Keep alive**: Adjust `keep_alive` to control model unloading (e.g., `"0"` to unload immediately)
4. **Auto-start**: Set `auto_start: false` to connect to external Ollama server

## Debugging

### Naive Attention Backend

For debugging attention issues:
```yaml
engines:
  native:
    attention_backend: naive
```

This uses pure PyTorch implementation instead of FlashInfer.

### Verbose Logging

Configure logging levels in config:
```yaml
third_party_logging:
  torch: debug
  transformers: info

logging:
  level: debug
```

### Memory Stats

Check memory usage via metrics endpoint or in code:
```python
engine.memory_stats()
# {'allocated': ..., 'reserved': ..., 'peak': ..., ...}
```
