# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Changed

- **Breaking:** reasoning uses the standard fields only. Requests send `reasoning_effort`
  (`none` turns it off); a request with `think` is rejected. Responses and streams return
  `reasoning` instead of `thinking`, and streams no longer carry `<think>` tags in `content`. The
  Python client follows: `reasoning_effort=` and `ChatResponse.reasoning` replace `think=` and
  `.thinking`. `ThinkTagNormalizer` is removed.
- vLLM server: reasoning from `reasoning_parser` is returned in `reasoning` whatever the model's
  `think.tags` and `reasoning_effort`, and is no longer put in `content`; `/v1/completions` and
  `/generate` leave it out of `text`.
- CLI: `query --no-stream` sends the same chat-completions request as streaming, so `--system`,
  `--effort` and the model's chat template apply, and `--repetition-penalty` is sent as
  `frequency_penalty`.
- **Breaking:** Anthropic backend needs `anthropic>=2.23,<3`: the key is sent as `Authorization:
  Bearer` (a gateway reading only `X-Api-Key` needs `api_key_header: x-api-key`), sampling keys
  are not sent, `reasoning_effort` is adaptive thinking (no `thinking_budget`), `response_format`
  is structured output (`json_object` raises), and `Factory.anthropic()` requires `default_model`.
- **Breaking:** Anthropic backend: a `json_schema` with an object that allows keys it does not list
  (a `dict` field, `extra="allow"`) raises `ValueError`, as the API cannot return those keys.

### Added

- Client: `Factory.scripted()` returns an `LLMClient` that answers from a script (responses,
  exceptions, mid-stream failures, or a callable) or, with no script, from the request,
  without a network or model. See the client README.

### Fixed

- Ollama: a thinking model's reasoning (Ollama's `thinking`) is returned in `reasoning`, streaming
  and not; it was dropped.
- serve exits at startup with an error when the vllm-server or Ollama address is its own API,
  instead of connecting to itself (vllm-server took it for a running vLLM and never started one).
- Client: one client or router used for async calls from several threads, each with its own
  event loop, no longer fails with `RuntimeError: Event loop is closed`; each loop gets its own
  connection pool.
- Anthropic backend: `extra_body` fields reach the API and the caller's `extra_body` is no longer
  changed; fields the backend handles itself are taken out (sampling keys, `stream`) or mapped
  (`reasoning_effort`, `response_format`, `thinking`, `output_config`).
- `FallbackClient` also moves to the next model on failures without a status code and on every 5xx,
  Anthropic's 529 included; among 5xx it did so only on 500, 502, 503 and 504.
- Anthropic backend: a timeout raises `BackendTimeoutError`, not `BackendUnavailableError`, so the
  backend's `retry` no longer applies to it, as with the OpenAI backend (the SDK still retries it
  twice, unless a stream has opened); an error inside a stream has its type's status, not 200.
- Callbacks: `SendContext.retry_reason` is `no_status`, not `timeout`, after a failure without a
  status code.
- Client: cancelling an async call that waits for its rate limit ends the wait at once and frees its
  slot; it kept a thread asleep until the slot came, which also held up the program's exit.
- Client: with the model `auto`, a model lookup that fails is retried and fallen back from as the
  request is; it was never repeated, and every later call asked for a model named "auto".
  Simultaneous first calls share one lookup, and an async call's no longer blocks the event loop.
  Until the lookup is done, `on_request` and `on_before_send` get the model `auto`.
- Client: when a custom routing strategy goes on to another backend, that backend is sent its own
  default model if the caller named none or the decision is a `DecisionType.FALLBACK`; it was sent
  the first backend's.
- Client: a routing strategy finds in `context.request` the model asked for by the caller or by its
  own last decision (`None` after a `FALLBACK`), also in `on_error()` and `on_result()`; it was the
  resolved one. The model sent is in `decision.updated_request`.
- Client: the model `default` means `auto` for a backend without a configured `model`, as
  documented; the request went out without a model.

## [0.9.0] - 2026-11-11

### Changed

- Dependencies: the `cuda` extra requires `vllm>=0.33.0` (was `>=0.30.0`) and
  `flashinfer-python>=0.7.2` (was `>=0.2.0`).
- Dependencies: requires `appinfra>=0.15.0` (was `>=0.14.0`).
- Building from source requires setuptools>=77.0.3 (was >=68.0).

### Fixed

- Native engine: `llm-infer serve --engine native` loads and generates with vLLM 0.33 and
  transformers 5.
- vLLM server: a request vLLM rejects (4xx, e.g. `max_tokens` above the context) is answered
  with vLLM's status and message instead of a 500.
- OpenAI endpoints: request fields llm-infer does not interpret (`min_p`, `presence_penalty`,
  `reasoning_effort`, `thinking_token_budget`, ...) reach the vLLM server and Ollama as given
  instead of being dropped; `top_k`, `chat_template_kwargs` and Ollama `options` are applied.
  Requests that set none of them are sent as before.
- vLLM server: reasoning returned in vLLM's `reasoning` field is kept (only `reasoning_content`
  was read, so the `thinking` field stayed empty).
- vLLM server: the `vllm serve` process llm-infer starts logs again (its logger output was
  dropped). New `engines.vllm_server.logging.mode` picks where its output goes: `stderr`
  (default), `stdout`, `vllm` (a vLLM logging config file), `drop`, or experimental `capture`
  (through llm-infer's logger).
- Docs: the configuration and usage guides describe `models.default` instead of the removed
  `selection` keys. New `docs/examples/llm-infer.yaml`: a complete configuration, tested to use
  only keys llm-infer reads.
- Docs: the usage guide lists the options `serve` accepts; `--config` is a global option and
  goes before the subcommand.
- `serve`: `third_party_logging` levels (torch, transformers) from the config file and from
  `-o third_party_logging.<lib>=<level>` take effect.

## [0.8.1] - 2026-11-01

### Changed

- Dependencies: requires `appinfra>=0.14.0` (was `>=0.12.0`); pydantic comes from
  `appinfra[validation]` and the `dev` extra is `appinfra[dev]`, so their ranges follow appinfra's.
  The base install no longer declares aiohttp, filelock, urllib3 or werkzeug, which llm-infer
  does not import.
- Development: `make check` and CI fail on duplicated code blocks, unused private definitions,
  and the ruff rule groups C90, SIM, RET, PIE, PERF, FURB and C4.
- Development: the Makefile uses appinfra 0.14's `APPINFRA_*` settings, and `make check` warns on
  tests outside their suite or leaking process-wide state.

### Fixed

- `import llm_infer` works with appinfra 0.14, which removes `appinfra.yaml.SecretStr`; client
  `api_key` parameters take `str` or `appinfra.Envelope`.

## [0.8.0] - 2026-10-25

### Added

- Serving: admin listener to release the vLLM server's GPU and reacquire it without restarting
  serve; inference answers 503 with `Retry-After` meanwhile, and reacquire rescans the LoRA
  adapter directory. Off by default; see the `admin` section in
  [docs/config.md](docs/config.md#admin-listener).

- vLLM server engine: pass any `vllm serve` argument through `llm-infer serve ... -- <args>`
  or the `extra_args` config list; `--port` and `--served-model-name` are rejected.

### Changed

- Dependencies: requires `appinfra>=0.12.0` (was `>=0.11.0`); the `saia` extra requires
  `llm-saia>=0.6.0` (was `>=0.2.0`).
- Serving: the vLLM server and Ollama engines send their warmup requests concurrently, up to
  `max_concurrent` (vLLM server: capped at `max_num_seqs`). In-process engines still warm up
  one request at a time.
- Serving: a chat request without `max_tokens` now generates up to the remaining context window
  instead of 256 tokens, matching OpenAI and vLLM. Ollama uses its own default when unset.
- Engine protocol: `max_tokens` accepts `None` (remaining context window), engines implement
  `resolve_max_tokens`, and `finish_reason` is a `FinishReason`.
- Dependencies: the `runtime` extra requires `transformers>=5.10.4,<6.0.0` (was `<5.0.0`), so
  the `cuda` extra installs with vLLM 0.30. transformers 4 is no longer supported.
- Dependencies: the `cuda` extra requires `vllm>=0.30.0` (was `>=0.7.0`).
- Dependencies: the `runtime` extra includes `peft>=0.21.0`, so `pip install 'llm-infer[runtime]'`
  installs everything the `peft` engine needs, as the README states.
- **Breaking:** vLLM engine config: `swap_space` is removed (vLLM 0.30 dropped it), and
  `speculative_model` / `num_speculative_tokens` are renamed to `spec_model` / `spec_tokens`.
  Config loading rejects the old keys.

### Fixed

- vLLM engine: the in-process engine starts on vLLM 0.30; it failed at construction with
  `unexpected keyword argument 'swap_space'`.
- CLI: `llm-infer` puts its interpreter's bin dir on `PATH` when it is missing, so vLLM and
  FlashInfer find the env's `ninja` when started without an activated env (e.g. from systemd).
- Serving: a chat reply that hits `max_tokens` now reports `finish_reason: "length"` even when it
  contains tool calls, so truncated tool-call arguments are no longer reported as `tool_calls`.
- Serving: a streaming request whose generation fails now ends with an SSE error event and
  `[DONE]` instead of a normal `finish_reason: "stop"`.
- Serving: `serve` stops within a few seconds while requests are running (also on an external vLLM
  server), instead of waiting for them; they get 503 "Server shutting down". New
  `dispatch.in_flight_join_timeout`, `dispatch.server_stop_timeout` and vLLM server `stop_timeout`
  (5 s, was a fixed 15 s).
- Serving: a request rejected at capacity returns 503 again (was 500); other failed non-streaming
  requests return 500 with the error message.
- vLLM server engine: a request that times out (504) or whose client disconnects is aborted in
  vLLM and frees its slot at once, instead of generating until done.

## [0.7.1] - 2026-09-08

### Changed

- CLI and examples now use appinfra 0.11 faceted builder API. Requires
  `appinfra>=0.11.0`.

### Fixed

- `/metrics` endpoint no longer returns 500 when queried (regression
  introduced in 0.7.0).
- CLI error messages now reference correct entry point (`llm-infer serve`
  instead of `inference serve`).

## [0.7.0] - 2026-09-03

### Changed

- **Breaking:** Model selection simplified to a single `models.default` field.
  The `--embed` flag, task-specific `selection.generate`/`selection.embed`
  blocks, and selection-file support (`selection.*.path`) are removed. Pass
  `--model <name>` explicitly for embedding models.
- Config loading now uses appinfra config-protocol v1: XDG overlay at
  `~/.config/llm-works/llm-infer.yaml` is merged over the bundled defaults.
  Requires `appinfra>=0.10.5`.

### Removed

- `llm_infer.cli.config` module (deprecated re-exports).
- `SelectionConfig` class and `ModelsConfig.get_selection()` method.

## [0.6.3] - 2026-08-31

### Fixed

- `llm-infer serve` now starts under Python 3.14 (POSIX default
  `multiprocessing` start method switched from `fork` to `forkserver`).
  Requires `appinfra>=0.10.3`.
- `examples/` now ships in the wheel as `llm_infer.examples`. Run the
  quickstart with `python -m llm_infer.examples.quickstart` and the
  interactive client / retry demo under
  `python -m llm_infer.examples.client.<module>`. CI wheel-smoke now
  drives the packaged path.

### Changed

- Default model search path in shipped `etc/models.yaml` is now
  `~/.local/share/llm-infer/models` (was `~/.cache/huggingface/hub`).
  Symlink the directory, override `locations:`, or pass `--models-dir`
  to reuse an existing snapshot layout.
- Package `description` (PyPI) and the top-level module docstring
  refreshed to describe the client library, native PagedAttention
  engine, and OpenAI-compatible serve wrapper (were server-only).

## [0.6.2] - 2026-08-29

### Added

- Python 3.13 and 3.14 declared and tested. CI unit-test matrix now covers
  3.11–3.14 on Linux; `pyproject.toml` classifiers reflect the same range.

### Fixed

- `pip install llm-infer` now runs `llm-infer serve` out of the box on a
  fresh venv. Adds `pydantic` as a base dependency (previously masked by
  extras) and ships default configs inside the wheel (previously required
  a local `./etc/`). Override via `--etc-dir /path/to/custom/etc/`.

### Changed

- `docs/usage.md` rewritten with per-engine step-by-step walkthroughs
  covering install extras, engine prerequisites, and the optional model
  catalog. Shipped `models.yaml` reduced to an empty catalog with
  commented examples; add per-deployment entries as needed.
- `README.md` rewritten to lead with the `llm_infer.client` library and
  frame `llm-infer serve` as a devops wrapper (not a serving platform).
  Corrects `/metrics` claim (JSON, not Prometheus) and fixes the client
  quick example (undefined `messages` and `load_config()`).

## [0.6.1] - 2026-08-27

### Changed

- `FallbackClient` no longer probes backend model catalogs at construction:
  bare refs are accepted without `list_models()` round-trips. Cross-backend
  collisions in declared configs still surface as `ModelConflictError`;
  runtime-discovered collisions are routed first-wins.
- Client docs refreshed to cover Gemini/Vertex backends, `LLMRouter`,
  `FallbackClient`, `EmbeddingClient`, and the `LLMCallbacks` hook set;
  corrected drifted `Factory.openai()`/`anthropic()` signatures.

### Removed

- **Breaking**: `FallbackAmbiguityError` (introduced in 0.6.0). No code
  path raises it after the probe removal above; catch `ModelConflictError`
  or `ConfigError` instead.

## [0.6.0] - 2026-08-05

### Added

- **`type: vertex_native` in the shared `backends:` yaml**: native Vertex
  entries live alongside chat backends, with `project` / `region` as yaml
  fields. Build via `Factory.vertex_natives_from_config(cfg)`; `from_config`
  skips these entries when constructing the router.
- **`model@backend` syntax in `FallbackClient` maps**: pin a fallback step
  to a specific backend when a model is served by more than one. Ambiguity
  in bare refs raises `FallbackAmbiguityError` at construction, listing the
  qualified alternatives.
- **`NativeVertexBackend`** + **`NativeVertexFactory`**: Vertex REST client
  for `cachedContents` + `generateContent` (sibling to `Backend`, not a
  subclass). Exposes `cache_create` / `generate_content` / `cache_delete`.
  `NativeVertexFactory(lg).create(cfg, project=..., region=...)` consumes
  the same yaml block shape as the OpenAI-compat Vertex path.
- **Explicit `provider:` in backend config**: yaml backend blocks can
  now set `provider: <name>` to override URL-based auto-detection
  (still the default when absent). Invalid names raise; explicit-vs-
  detected mismatch logs a WARN and honors the explicit value.
- **`on_retry` callback** on `LLMCallbacks` and `EmbeddingCallbacks`. Fires
  once per transient retry before the backoff sleep with
  `(request, exception, attempt, delay_seconds)` — raw exception, so callers
  can capture full 429/quota bodies past the internal warning truncation.
- **`EmbeddingClient` callbacks and `context=`**: `EmbeddingCallbacks`
  (`on_request`/`on_response`/`on_error`), `context=` on all `embed*`
  methods, and `with_callbacks()` — mirrors `LLMClient`.
- **`ToolCall.extra_content`**: preserves the wire's `extra_content` on
  tool calls (streaming and non-streaming). Required to round-trip
  Gemini 3.x `thought_signature`, without which the follow-up tool turn
  400s. Round-trip with `model_dump(exclude_none=True)`.
- **`EmbeddingClient` DEBUG progress logs** around all four public methods,
  matching the `ChatClient` request/response pattern.
- **Vertex AI Priority service tier** on `GeminiBackend`. Set
  `service_tier: priority` in the backend config to send the Vertex
  Priority header and body param; observed downgrades log at WARN.
- **`ChatResponse.headers`**: lowercased HTTP response headers, when the
  backend captured them. Lets callers read provider signals carried out
  of band (e.g. `x-gemini-service-tier`).
- **`ChatResponse.request`**: backreference to the originating `ChatRequest`
  (mirrors `httpx.Response.request`), so callers can correlate a response
  to its `ChatRequest.id` without wiring `on_response`.
- **`SAIAAdapter(streaming=...)`**: opt out of streaming for `abort_signal`
  calls. Defaults to `True` (unchanged). With `streaming=False`, the adapter
  uses `chat_async` and aborts by cancelling the pending task — simpler path
  for fast providers where TTFT is sub-second.
- **`SAIAAdapter` propagates `llm_request_id`**: `_convert_response` copies
  `ChatResponse.request.id` into `SAIAChatResponse.llm_request_id`, so SAIA
  tracers can join `Step.llm_call` records with backend `on_response`
  callback events on the same identifier instead of matching on timestamps.
- **HTTP-level send callbacks**: `on_before_send` and `on_after_send` in
  `LLMCallbacks` fire at actual HTTP send time (after backoff), providing
  accurate request timestamps. New `SendContext` carries attempt number,
  retry reason, and delay; `SendResult` carries status code and elapsed time.
- **Vertex AI support** for chat (`GeminiBackend`) and embedding
  (`GoogleEmbeddingBackend`) via GCP service-account auth. Selectable from
  config alone: `auth: {mode: gcp_sa, credentials_path: ...}` (defaults to
  `GOOGLE_APPLICATION_CREDENTIALS`). Token refresh is lazy and cached.
- **`AuthProvider` abstraction**: `StaticAPIKeyAuth`,
  `GoogleAPIKeyHeaderAuth`, `GCPServiceAccountAuth`. Backends accept an
  `auth=` parameter; existing `api_key=` still works. Async refresh is
  off-loop via `asyncio.to_thread`.
- **`base_url` override on `GoogleEmbeddingBackend`** so the same backend
  targets AI Studio (default) or a Vertex endpoint.
- **`[gcp]` optional extra** (`google-auth`). Folded into `[client]`.

### Changed

- **`SecretStr` accepted for `api_key`**: `Factory` config and backend
  constructors now accept `str | SecretStr` for `api_key`. Keys are coerced
  to `SecretStr` at the boundary and revealed only at the SDK/HTTP call site,
  so `str()`/`repr()`/logging never leaks the raw value.
- **Fallback on rate limit**: `FallbackClient` now falls back to the paired
  model when a 429 persists past the backend's retry budget (previously 429
  never triggered fallback). Without `retry`, fallback engages immediately.

### Removed

- **`Provider.AZURE`**: unused enum entry — no code branched on it and
  no Azure-specific dispatch existed. URL pattern for `openai.azure.com`
  removed alongside. Azure OpenAI endpoints still work via
  `OpenAICompatibleBackend` (they always did — the enum entry was
  passive metadata).

### Fixed

- **Streaming retry**: transient errors (429/5xx/529) before the first token
  are now retried with the same backoff policy as non-streaming calls (sync
  and async). Errors after the first token still raise immediately.
- **Vertex `reasoning_effort`**: `GeminiBackend` sends `"minimal"` on Vertex
  when thinking is disabled — Vertex's OpenAI-compat surface rejects
  `"none"`. AI Studio still gets `"none"` (fully disabled).
- **Vertex embedding body**: `GoogleEmbeddingBackend` omits the body `model`
  field on Vertex (the model is already in the URL path; Vertex rejects the
  conflict).

## [0.5.0] - 2026-06-06

### Added

- **`EmbeddingClient`**: sync/async wrapper with retry (5xx/429/529) and client-level `model` /
  `dimensions` defaults. Exported from `llm_infer.client` with `EmbeddingResult`.
- **Embedding backends**: OpenAI and Google providers with per-request `dimensions` and
  `count_tokens()` token counting.
- **`[embedding]` extra**: optional dependency for OpenAI token counting via tiktoken. Included
  in `[client]` extra.
- **`FallbackClient`**: Cross-provider model resilience. Wraps `LLMRouter` and falls back to
  equivalent models on transient errors. Fallbacks defined as pairs (A → B) that chain implicitly.
- **`DecisionType` enum**: Explicit decision type for routing decisions (`INITIAL`, `RETRY_SAME`,
  `FALLBACK`). Custom strategies should set this to control model resolution behavior.
- **`GeminiBackend`**: Specialized backend for Google Gemini via OpenAI-compatible API. Normalizes
  thinking behavior to match other providers (disabled by default, enabled via `think=True`).
- **Anthropic extended thinking**: `think=True` now enables extended thinking for Anthropic backend.
  Budget allocation configurable via `thinking_budget` (default 0.8 = 80% of `max_tokens`).
- **Debug logging**: `LLMClient` logs request/response at DEBUG level. `RetryHelper` logs retry
  attempts with provider/model; error messages collapse whitespace for log aggregator compatibility.
- **Request ID tracking**: `ChatRequest.id` field (8 hex chars) for log correlation across retries.

### Fixed

- **Router discovery from default model**: `ModelDiscovery` now registers the `model` field from
  backend configs for routing, not just the `models` list.
- **Gemini structured-output truncation**: `GeminiBackend` defaults `reasoning_effort: "none"` so
  thinking doesn't consume `max_output_tokens` and truncate JSON.
- **Gemini `think` field rejection**: `GeminiBackend` now maps `think=True` to
  `reasoning_effort: "medium"` and strips the `think` field from payloads.
- **Streaming error handler**: OpenAI backend now reads the error body inside the stream context —
  previously raised `ResponseNotRead`, masking the real error.

### Removed

- **`FallbackStrategy`**: Removed from router — fallback logic now lives in `FallbackClient`. Router
  only handles model → backend routing.

### Changed

- **`ChatResponse.finish_reason` widened to `FinishReason | str | None`**: unmapped provider
  values now pass through as `str` instead of collapsing to `None`. Applies to all backends
  (OpenAI-compatible, Anthropic). Exhaustive `match` over the enum needs a default arm.
- **Streaming usage reporting**: OpenAI-compatible backends now populate `response.usage` on
  streaming responses (was `None`, causing silent billing gaps).
- **Cross-provider fallback resolution**: router uses the target backend's `default_model` instead
  of the source model name (previously 404'd on e.g. grok → anthropic).
- **Chat response log includes `cached` tokens**: `LLMClient` "LLM chat response" debug log (sync,
  async, streaming) now emits `tokens[in[N] out[N] cached[N]]` for prompt-cache visibility.

## [0.4.0] - 2026-05-10

### Added

- **Pluggable routing strategies**: `LLMRouter` accepts a `RoutingStrategy` for custom backend
selection logic. Built-in strategies: `RoundRobinStrategy`, `RandomStrategy`,
`FirstAvailableStrategy`.
- **Routing kwargs binding**: `SAIAAdapter` and `LLMRouter` support `routing_kwargs` for passing
  strategy-specific parameters per request.
- **Streaming abort support**: `SAIAAdapter.chat()` accepts `abort_signal: asyncio.Event` parameter
  for fast pause during LLM calls. Uses streaming internally with task cancellation to abort
  immediately when signal fires, even during time-to-first-token. Raises `PauseRequested`.
- **Per-request stream response**: `chat_stream()` and `chat_stream_async()` now return
  objects implementing `ChatStreamSync`/`ChatStream` protocols that capture the response
  per-request. Access `stream.response` after iteration for usage statistics. This eliminates
  the thread-safety issues of the previous `client.last_response` pattern.
- **Request/response callbacks**: `LLMClient.with_callbacks()` enables observability hooks for cost
  tracking, logging, and tracing. Callbacks fire on request (with retry count), response, and error.
  Use `context` parameter to pass user data (e.g., `{"op": "planning"}`) through to callbacks.
- **Factory callbacks injection**: All factory methods (`from_config`, `from_backend_config`,
  `openai`, `anthropic`) accept `callbacks` parameter for observability at construction time.
- **Prompt caching support**: Anthropic backend now adds `cache_control: {"type": "ephemeral"}`
  to system prompts and tool definitions automatically, enabling prompt caching for agentic loops
- **Cache token tracking**: `ChatCompletionUsage.prompt_tokens_details.cached_tokens` now populated
  from OpenAI/xAI responses and Anthropic `cache_read_input_tokens`
- **Provider detection**: `Provider` enum and `ProviderDetector` class for accurate provider
  identification based on URL patterns (not user-assigned backend names)
- **Raw response access**: `ChatResponse.raw` field exposes the full provider API response for
  accessing provider-specific fields like `cost_in_usd_ticks`
- **Provider field**: `ChatResponse.provider` identifies the backend provider (anthropic, openai,
  xai, google, azure, local)

### Changed

- **BREAKING**: Restructured package extras for lighter installs. Base `pip install llm-infer` now
  only includes client dependencies (httpx, appinfra). Use extras for additional features:
  - `[anthropic]` — Claude API backend
  - `[saia]` — llm-saia verb vocabulary adapter
  - `[client]` — all client backends (anthropic + saia)
  - `[runtime]` — CPU serving (torch, transformers, FastAPI)
  - `[cuda]` — GPU serving (vLLM, includes runtime)
  - `[all]` — everything
  - **Migration**: If you use `llm-infer serve`, upgrade with `pip install "llm-infer[runtime]"`
    (CPU) or `"llm-infer[cuda]"` (GPU). Client-only users need no changes.
- **BREAKING**: `SAIAAdapter.chat()` now returns `llm_saia.core.ChatResponse` instead of
  `AgentResponse`, with the resolved `model` name and the raw llm-infer `ChatResponse` attached
  as `raw` so consumers can reach backend-specific fields (thinking, adapter info) without
  further adapter churn.
- **BREAKING**: `Backend.chat()` and related methods now take `ChatRequest` instead of individual
  parameters. Backend implementations must update their signatures accordingly.
- **BREAKING**: `Backend.__init__()` now requires a `name` parameter for backend identification
  in routing and discovery.
- **BREAKING**: `chat_stream()` and `chat_stream_async()` now return objects implementing
  `ChatStreamSync`/`ChatStream` protocols instead of raw `Iterator[str]`/`AsyncIterator[str]`.
  The streams are still iterable, but provide a `response` property for per-request response
  access after iteration. Removed `last_response` property from `ChatClient` ABC (was not
  concurrent-safe).

### Fixed

- `from_backend_config()` now extracts `rate_limit` and `retry` from the backend config
  (previously ignored, always used defaults)
- `aclose()` now waits for in-flight async requests before closing the httpx client, preventing
  `RuntimeError: Cannot send a request, as the client has been closed` during concurrent calls
- Anthropic backend multi-tool call failures: tool results now sent with correct structure
- `model` key in backend config now respected by factory methods (previously ignored)

### Internal

- Restructure backends: move provider implementations to `backends/providers/` subdirectory
- Split `base.py` into focused modules: `base.py` (Backend ABC), `context.py` (BackendContext,
  RetryConfig), `mixins.py` (AsyncRequestTrackingMixin)

## [0.3.0] - 2026-04-13

### Added

- OpenAI reasoning model compatibility: `developer` role, `max_completion_tokens`,
  `reasoning_effort`, content array format, and `CompletionTokensDetails` in usage response
- `chat_template_kwargs` support for vLLM-server engine — enables per-request thinking control
  for Qwen 3.5 models via `enable_thinking` in the chat template
- `reasoning_parser` config for vLLM-server — bridges vLLM's `reasoning_content` back into
  `<think>` tags for transparent handling by the existing parser pipeline
- `tool_call_parser: qwen3_xml` for Qwen 3.5 models (fixes `tool_choice: auto`)
- `SAIAAdapter.chat()` now accepts `temperature` parameter

### Fixed

- Ollama auto-start now uses configured `host` field (previously always bound to `localhost:11434`)
- Adapter refresh always performs full rescan, removing stale entries atomically
- Adapter scanner accepts directories with only `adapter_config.json` (no `config.yaml` required)
- `SAIAAdapter` import fix: use stable `llm_saia.core` API; bump `llm-saia` to `>=0.2.0,<0.3.0`

### Changed

- Remove hardcoded `max_tokens` / `max_completion_tokens` 4096 limit from API schema — backends
  now enforce limits based on actual model capabilities
- Update IPC calls for appinfra 0.6.0 API
- Default `enforce_eager: false` in vllm-server.yaml (enables CUDA graphs)

### Internal

- Raise unit test coverage threshold from 50% to 70%

## [0.2.0] - 2026-03-14

### Added

- **PEFT engine for PROMPT_TUNING adapters**: New `peft` engine type using HuggingFace Transformers
  + PEFT library for adapter types that vLLM's `--enable-lora` doesn't support (PROMPT_TUNING,
  PREFIX_TUNING, P_TUNING). Lazy-loads base model on first adapter request to minimize memory when
  coexisting with other engines.
- **Adapter peft_type detection**: AdapterManager reads `peft_type` from `adapter_config.json` and
  stores it in `LoadedAdapter.peft_type`. Enables routing to appropriate backend based on adapter
  type.
- **TraceMiddleware for API debugging**: Request/response logging at TRACE level for `/v1/`
  endpoints. Enable with `--log-level trace` to see full request bodies and responses.
- **Model warmup with EOS verification**: base model and LoRA adapters warmed up with token sweep
  (32, 128, 512, 2048 tokens) using prompts calibrated to each length. Adapters flagged if they
  hit max_tokens where base model produced EOS (indicates training issue). Note: EOS verification
  only works with vLLM-server engine.
- **Parallel HTTP requests** for vLLM server and Ollama engines: llm-infer now sends concurrent HTTP
  requests to leverage backend continuous batching, achieving near-linear speedup (4 requests in
  ~1.3s vs ~5s sequential)
- `max_concurrent` config option for HTTP engines: controls how many concurrent requests llm-infer
  sends to the backend (default: 4). Configure in `engines.vllm_server.max_concurrent` or
  `engines.ollama.max_concurrent`
- New `ConcurrentHttpHandler` for HTTP-based engines with thread pool execution
- Clean timeout error handling: request timeouts now log a single error line without stack traces
  and return proper 504 JSON response to clients
- `gpu_memory_gb` config option for vLLM engines: specify absolute GPU memory limit in GB instead
  of vLLM's fraction-based `gpu_memory_utilization` (e.g., `gpu_memory_gb: 8.0` for 8GB limit)
- vLLM added to `cuda` optional dependencies: `pip install llm-infer[cuda]` now includes vLLM
- `make setup` now installs `dev,runtime,cuda` extras by default
- `num_params_b` field in `ModelMetadata` for base model parameter count; used for adapter base
  model validation
- `--model-template` CLI flag: use another model's config as template for engine initialization
  (useful when model lacks proper HuggingFace config)

### Breaking Changes

- **Renamed `ConfigurationError` to `ConfigError`** for brevity

### Changed

- **Rate limiting moved to Backend layer**: Rate limiter is now injected into Backend and enforced
  on all HTTP requests (including `list_models()` for model discovery), not just chat calls. This
  ensures rate limiting applies uniformly to all external API calls.
- `dispatch.handler` config now supports primary/fallback structure: `handler.primary` for HTTP
  engines (vllm-server, ollama), `handler.fallback` for in-process engines (native, vllm). Legacy
  string format still supported for backward compatibility.
- `decoded` request lifecycle event moved from DEBUG to TRACE log level (reduces log noise)
- Refactored vLLM GPU memory resolution into shared `vllm_common.py` module
- Auto model resolution now retries on `BackendUnavailableError` if client has backoff configured,
  waiting for backend to come up before falling back. Logs expected errors without stack traces.
- **Internal**: Renamed `llm_infer.client.exceptions` module to `llm_infer.client.errors`. Public
  API unchanged (import from `llm_infer.client` as before)

### Fixed

- vLLM engines now correctly load PROMPT_TUNING adapters (previously failed with config mismatch)

## [0.1.1] - 2026-02-25

### Breaking Changes

- Wire protocol: `adapter_id` field renamed to `adapter` in request body
- Adapters now default to enabled (`enabled: true`) when config.yaml omits the field; previously
  required explicit `enabled: true`

### Added

- Versioned adapter resolution: multiple versions of an adapter can coexist using symlinks in
  format `{name}-{md5}` (12 hex chars); requests for base name resolve to latest version by mtime
- Model metadata extraction: `get_model_metadata()` detects quantization (BNB, GPTQ, AWQ, FP8) and
  precision from HuggingFace config.json for training parameter inference
- OpenAI compatibility: `model` field can select adapters (external clients can use standard
  `{"model": "my-adapter"}` pattern)
- Reserved model names (`auto`, `default`) always use base model, not adapter lookup
- Adapter metadata (md5, mtime) included in log messages and API responses
- Optional dependency `saia` for llm-saia integration (now available on PyPI)

### Changed

- Internal adapter representation uses `key` instead of `adapter_id`
- vllm-server engine: single source of truth for adapter scanning via AdapterManager (removed
  duplicate scanning)
- CI/CD: llm-saia installed via `[saia]` extra (single source of truth in pyproject.toml)

### Fixed

- Use relative imports consistently within package
- Entry point script (`llm-infer.py`) now prefers local source over installed package
- OpenAI backend: extract `extra_body` contents as top-level request keys (fixes `response_format`
  passed via `extra_body` being ignored)

## [0.1.0] - 2026-02-20

Initial public release.

### CLI & Server

- **Inference engines**: Ollama (default), vLLM, vLLM-server, and native torch
- **OpenAI-compatible API**: `/v1/chat/completions`, `/v1/completions`, `/v1/embeddings`
- **Model support**: Llama, Mistral, Qwen, Granite architectures
- **Quantization**: AWQ (4-bit) and FP8 (8-bit)
- **Function calling**: OpenAI-compatible tool/function call support
- **Structured output**: `response_format` for JSON mode
- **LoRA adapters**: Dynamic adapter loading with fallback (vLLM engine)
- **Thinking mode**: `think` parameter for extended reasoning with `<think>` tags
- **CLI tools**: `serve`, `query`, `metrics`, `compat`

### Client Library

- **Multiple backends**: OpenAI-compatible APIs, Anthropic Claude
- **All execution modes**: Sync, async, and streaming
- **Rate limiting**: Per-backend request throttling
- **Retry with backoff**: Configurable exponential backoff on transient errors
- **Multi-backend routing**: Route requests by model name via `LLMRouter`
- **Factory pattern**: `Factory.openai()`, `Factory.anthropic()` for easy client creation
- **Lazy discovery**: Backends discovered on first use (no import-time failures)

### Documentation

- Engine comparison guide (`docs/engines.md`)
- Configuration reference (`docs/config.md`)
- Client library guide (`docs/client.md`)
- Contributing guide (`CONTRIBUTING.md`)

[Unreleased]: https://github.com/llm-works/llm-infer/compare/v0.9.0...HEAD
[0.9.0]: https://github.com/llm-works/llm-infer/compare/v0.8.1...v0.9.0
[0.8.1]: https://github.com/llm-works/llm-infer/compare/v0.8.0...v0.8.1
[0.8.0]: https://github.com/llm-works/llm-infer/compare/v0.7.1...v0.8.0
[0.7.1]: https://github.com/llm-works/llm-infer/compare/v0.7.0...v0.7.1
[0.7.0]: https://github.com/llm-works/llm-infer/compare/v0.6.3...v0.7.0
[0.6.3]: https://github.com/llm-works/llm-infer/compare/v0.6.2...v0.6.3
[0.6.2]: https://github.com/llm-works/llm-infer/compare/v0.6.1...v0.6.2
[0.6.1]: https://github.com/llm-works/llm-infer/compare/v0.6.0...v0.6.1
[0.6.0]: https://github.com/llm-works/llm-infer/compare/v0.5.0...v0.6.0
[0.5.0]: https://github.com/llm-works/llm-infer/compare/v0.4.0...v0.5.0
[0.4.0]: https://github.com/llm-works/llm-infer/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/llm-works/llm-infer/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/llm-works/llm-infer/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/llm-works/llm-infer/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/llm-works/llm-infer/releases/tag/v0.1.0
