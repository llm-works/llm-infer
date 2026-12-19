# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-infer Authors

"""Configuration loading for inference server."""

from dataclasses import dataclass, field
from typing import Annotated, Any
from urllib.parse import SplitResult, urlsplit

from appinfra.app.fastapi import ApiConfig, UvicornConfig
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from ...models import ModelsConfig
from .config_overrides import CliOverrides, apply_standard_overrides


@dataclass
class LoRAConfig:
    """LoRA adapter configuration for vLLM engine."""

    enabled: bool = False  # Enable LoRA/QLoRA adapter support
    max_loras: int = 4  # Maximum concurrent adapters in GPU memory
    max_lora_rank: int = 128  # Maximum LoRA rank supported
    base_path: str | None = None  # Base directory for adapter weights


@dataclass
class NativeEngineConfig:
    """Native engine configuration."""

    num_blocks: int = 1024
    block_size: int = 16
    max_batch_size: int = 1
    device: str = "cuda"
    dtype: str = "float16"
    attention_backend: str = "auto"  # auto, flashinfer, naive
    torch_compile: bool = False  # Use torch.compile for reduced CPU overhead
    warmup: bool = False  # Run warmup query on startup


@dataclass
class DispatchConfig:
    """Dispatch configuration."""

    # Handler selection: primary is used for HTTP engines (vllm-server, ollama),
    # fallback is used for in-process engines (native, vllm)
    handler_primary: str = "concurrent_http"
    handler_fallback: str = "bounded"
    max_pending: int = 10
    poll_timeout: float = 0.01
    batch_streaming: bool = False  # Allow streaming requests in batched decode
    # Shutdown: wait for in-flight engine calls after the engine stopped, then
    # for the HTTP subprocess to exit before it is terminated and killed
    in_flight_join_timeout: float = 2.0
    server_stop_timeout: float = 2.0


class AdminConfig(BaseModel):
    """Admin listener: release and reacquire the backend's GPU (config key: admin).

    A listener of its own in the main process, never on the public API port,
    bound to an intranet address, with its own bearer tokens. Unknown keys and
    malformed values fail validation, so a bad section stops startup.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = False
    host: str = "127.0.0.1"  # An intranet address; never the public interface
    port: int = Field(default=8090, ge=1, le=65535)
    # Bearer tokens; none: every call gets 401
    tokens: list[Annotated[str, StringConstraints(min_length=1)]] = []
    # Retry-After (s) on inference answered 503 while the backend is released
    retry_after: int = Field(default=60, ge=0)


@dataclass
class BackendsConfig:
    """Backend selection configuration.

    Multi-level backend selection for flexibility in inference optimization:
    - engine: Full inference engine (native | vllm | vllm-server | ollama)
    - model: Model implementation (native | gptqmodel) - only if engine=native
    - linear: Kernel implementation (pytorch | marlin) - only if model=native

    Higher levels override lower levels.
    """

    engine: str = "ollama"  # native | vllm | vllm-server | ollama
    model: str = "native"  # native | gptqmodel
    linear: str = "pytorch"  # pytorch | marlin


def _parse_host(host: str) -> SplitResult:
    """Split a host setting; one without a scheme is taken as http."""
    return urlsplit(host if "://" in host else f"http://{host}")


@dataclass
class OllamaConfig:
    """Ollama engine configuration.

    Configuration for the Ollama backend. llm-infer will automatically
    start/stop the Ollama server with the configured models_path.
    """

    # Model name (as known to Ollama, e.g., "llama3.2", "qwen2.5:7b")
    model: str = ""

    # Task mode: "generate" for LLM, "embed" for embedding models
    task: str = "generate"

    # Server connection
    host: str = "http://localhost:11434"
    timeout: int = 300  # Request timeout in seconds

    # Model storage path (sets OLLAMA_MODELS when starting server)
    models_path: str | None = None

    # Model lifecycle
    keep_alive: str | None = (
        "5m"  # How long to keep model loaded (e.g., "5m", "1h", "0" to unload immediately)
    )

    # Generation options
    num_ctx: int | None = None  # Context window size (None = model default)
    num_gpu: int | None = None  # Number of GPU layers (None = auto, 0 = CPU only)

    # Warmup
    warmup: bool = True  # Run warmup query on startup

    # Server management
    auto_start: bool = True  # Automatically start Ollama server if not running
    binary_path: str = "ollama"  # Path to ollama binary

    # Concurrency (dispatch layer)
    max_concurrent: int = 4  # Max concurrent HTTP requests to Ollama server

    @property
    def address(self) -> tuple[str, int]:
        """The host name and port the engine connects to."""
        parsed = _parse_host(self.host)
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        return parsed.hostname or "", port

    @classmethod
    def from_dict(cls, data: dict[str, Any], model: str = "") -> "OllamaConfig":
        """Create config from dictionary (ollama section of config file).

        Args:
            data: Dictionary with Ollama config values.
            model: Model name (from CLI or config).

        Returns:
            OllamaConfig instance with values from dict, defaults for missing keys.
        """
        return cls(
            model=model or data.get("model", ""),
            task=data.get("task", "generate"),
            host=data.get("host", "http://localhost:11434"),
            timeout=data.get("timeout", 300),
            models_path=data.get("models_path"),
            keep_alive=data.get("keep_alive", "5m"),
            num_ctx=data.get("num_ctx"),
            num_gpu=data.get("num_gpu"),
            warmup=data.get("warmup", True),
            auto_start=data.get("auto_start", True),
            binary_path=data.get("binary_path", "ollama"),
            max_concurrent=data.get("max_concurrent", 4),
        )


# Keys that vLLM 0.30 removed or renamed. Both vLLM config parsers drop unknown
# keys, so these are rejected explicitly instead of silently disabling a feature.
_REMOVED_VLLM_KEYS: dict[str, str] = {
    "swap_space": "removed in vLLM 0.30; delete it",
    "speculative_model": "renamed to spec_model",
    "num_speculative_tokens": "renamed to spec_tokens",
}


def _reject_removed_vllm_keys(data: dict[str, Any]) -> None:
    """Raise ValueError if the vllm config section uses a removed or renamed key."""
    found = [
        f"{key} ({_REMOVED_VLLM_KEYS[key]})"
        for key in data
        if key in _REMOVED_VLLM_KEYS
    ]
    if found:
        raise ValueError(f"unsupported vllm config keys: {', '.join(found)}")


@dataclass
class VLLMConfig:
    """vLLM engine configuration.

    Comprehensive exposure of vLLM's AsyncEngineArgs for power users.
    Used both for configuration storage (engines.vllm in YAML) and
    runtime engine initialization.
    """

    # Model path (set at runtime, not in YAML config)
    model_path: str = ""

    # Task mode: "generate" for LLM, "embed" for embedding models
    task: str = "generate"

    # Memory management
    # Use gpu_memory_gb for absolute limit (e.g., 8.0 for 8GB)
    # Use gpu_memory_utilization for fraction of total VRAM (e.g., 0.9 for 90%)
    # If both set, gpu_memory_gb takes precedence
    gpu_memory_gb: float | None = None
    gpu_memory_utilization: float = 0.9
    cpu_offload_gb: float = 0.0
    max_model_len: int | None = None  # Max context length (None = use model default)

    # Parallelism
    tensor_parallel_size: int = 1
    pipeline_parallel_size: int = 1

    # Scheduling
    max_num_seqs: int = 256
    max_num_batched_tokens: int | None = None  # Auto-calculated if None
    scheduling_policy: str = "fcfs"  # fcfs, priority

    # Caching
    enable_prefix_caching: bool = True
    kv_cache_dtype: str = "auto"

    # Performance tuning
    enforce_eager: bool = False  # Disable CUDA graph for debugging
    disable_custom_all_reduce: bool = False
    disable_log_stats: bool = False  # False=stats enabled (for get_metrics() API)
    max_cudagraph_capture_size: int | None = (
        None  # Limit batch sizes for CUDA graph capture (lower = faster startup)
    )

    # Quantization (auto-detected from model, but can override)
    quantization: str | None = None  # awq, gptq, fp8, etc.

    # Speculative decoding (advanced)
    spec_model: str | None = None
    spec_tokens: int | None = None

    # Dtype
    dtype: str = "auto"  # auto, float16, bfloat16, float32

    # Trust remote code
    trust_remote_code: bool = True

    # Warmup
    warmup: bool = True  # Run warmup query on startup to eliminate cold-start latency

    # LoRA adapter support (nested config)
    lora: LoRAConfig = field(default_factory=LoRAConfig)

    @classmethod
    def from_dict(cls, data: dict[str, Any], model_path: str = "") -> "VLLMConfig":
        """Create config from dictionary (vllm section of config file).

        Args:
            data: Dictionary with vLLM config values.
            model_path: Path to model weights.

        Returns:
            VLLMConfig instance with values from dict, defaults for missing keys.
        """
        from dataclasses import fields

        _reject_removed_vllm_keys(data)
        kwargs: dict[str, Any] = {"model_path": model_path}
        for f in fields(cls):
            if f.name != "model_path" and f.name in data:
                kwargs[f.name] = data[f.name]
        return cls(**kwargs)

    def to_llm_kwargs(self) -> dict[str, Any]:
        """Convert to kwargs for vLLM LLM constructor.

        Returns a dict suitable for passing to vLLM's LLM(**kwargs).
        Note: vLLM availability is checked by VLLMEngineFactory before this is called.
        """
        kwargs: dict[str, Any] = {
            "model": self.model_path,
            "dtype": self.dtype,
            "gpu_memory_utilization": self.gpu_memory_utilization,
            "cpu_offload_gb": self.cpu_offload_gb,
            "tensor_parallel_size": self.tensor_parallel_size,
            "pipeline_parallel_size": self.pipeline_parallel_size,
            "max_num_seqs": self.max_num_seqs,
            "scheduling_policy": self.scheduling_policy,
            "enable_prefix_caching": self.enable_prefix_caching,
            "kv_cache_dtype": self.kv_cache_dtype,
            "enforce_eager": self.enforce_eager,
            "disable_custom_all_reduce": self.disable_custom_all_reduce,
            "disable_log_stats": self.disable_log_stats,
            "trust_remote_code": self.trust_remote_code,
        }
        self._add_optional_kwargs(kwargs)
        return kwargs

    def _add_optional_kwargs(self, kwargs: dict[str, Any]) -> None:
        """Add optional and conditional vLLM kwargs.

        Handles fields that are only set when:
        - Not None (vLLM auto-calculates these when omitted)
        - Conditionally enabled (task mode, LoRA)
        """
        # Fields that vLLM auto-calculates when None
        optional_fields = {
            "max_cudagraph_capture_size": self.max_cudagraph_capture_size,
            "max_model_len": self.max_model_len,
            "max_num_batched_tokens": self.max_num_batched_tokens,
            "quantization": self.quantization,
            "spec_model": self.spec_model,
            "spec_tokens": self.spec_tokens,
        }
        kwargs.update({k: v for k, v in optional_fields.items() if v is not None})

        # Task mode for embedding models (vLLM <0.14 only, now auto-detected)
        # if self.task == "embed":
        #     kwargs["task"] = "embed"

        # LoRA settings (not supported for embedding models)
        if self.lora.enabled and self.task != "embed":
            kwargs["enable_lora"] = True
            kwargs["max_loras"] = self.lora.max_loras
            kwargs["max_lora_rank"] = self.lora.max_lora_rank


VLLM_LOGGING_MODES = ("capture", "stdout", "stderr", "vllm", "drop")
# Levels vLLM's INFO records can be logged at in capture mode (Logger methods)
VLLM_DEMOTE_INFO_LEVELS = ("info", "debug", "trace")


@dataclass
class VLLMServerLoggingConfig:
    """Logging of the `vllm serve` process serve starts.

    serve disables vLLM's logging setup in its own process (vLLM's dictConfig
    would close serve's file handlers); the `vllm serve` process gets these
    settings instead. The modes are described in engines/vllm_server_output.py.
    """

    # Where the process's output goes: stderr, stdout, vllm (its logging config
    # file), drop (vLLM's logger output dropped), capture (experimental: logged
    # through serve's logger)
    mode: str = "stderr"
    # Mode vllm: vLLM's logging config (JSON, Python dictConfig), used in place
    # of vLLM's default (a stdout handler)
    config_file: str | None = None
    # Mode capture: our level for vLLM's INFO records (its warnings and errors
    # keep theirs); debug keeps vLLM's progress out of serve's info level.
    # Ignored by the other modes, so a -o mode switch works without it.
    demote_info: str = "info"

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Reject invalid settings; again at server start, after -o overrides."""
        if self.mode not in VLLM_LOGGING_MODES:
            raise ValueError(
                f"vllm_server.logging.mode must be one of "
                f"{', '.join(VLLM_LOGGING_MODES)}, got {self.mode!r}"
            )
        if self.demote_info not in VLLM_DEMOTE_INFO_LEVELS:
            raise ValueError(
                f"vllm_server.logging.demote_info must be one of "
                f"{', '.join(VLLM_DEMOTE_INFO_LEVELS)}, got {self.demote_info!r}"
            )
        if self.mode == "vllm" and self.config_file is None:
            raise ValueError("vllm_server.logging: mode vllm requires config_file")
        if self.mode != "vllm" and self.config_file is not None:
            raise ValueError("vllm_server.logging: config_file requires mode vllm")

    @classmethod
    def from_dict(cls, data: dict[str, Any] | None) -> "VLLMServerLoggingConfig":
        data = data or {}
        config_file = data.get("config_file")
        return cls(
            mode=str(data.get("mode", "stderr")),
            config_file=None if config_file is None else str(config_file),
            demote_info=str(data.get("demote_info", "info")),
        )


@dataclass
class VLLMServerConfig:
    """vLLM server engine configuration.

    Configuration for the vllm-server backend, which connects to a `vllm serve`
    process via its OpenAI-compatible HTTP API. The server can be auto-started
    as a subprocess (like Ollama) or connected to externally.
    """

    # Model path (set at runtime, not in YAML config)
    model_path: str = ""

    # Task mode: "generate" for LLM, "embed" for embedding models
    task: str = "generate"

    # Server connection/management
    host: str = "http://localhost"
    port: int = 8100  # Different from API port (8000) and Ollama (11434)
    auto_start: bool = True
    binary_path: str = "vllm"
    timeout: int = 300  # Request timeout in seconds
    startup_timeout: int = 300  # Server startup timeout (vllm is slow to load)
    # Wait after SIGTERM before SIGKILL when stopping an auto-started server.
    # Keeps the whole serve shutdown inside a service manager's stop timeout.
    stop_timeout: float = 5.0

    # Served model name (alias for API requests, None = use model directory name)
    served_model_name: str | None = None

    # vLLM engine settings (passed as CLI flags to `vllm serve`)
    gpu_memory_gb: float | None = None  # Absolute GB limit (converted to utilization)
    gpu_memory_utilization: float = 0.95
    max_model_len: int | None = None
    max_num_seqs: int = 16
    tensor_parallel_size: int = 1
    enforce_eager: bool = False
    dtype: str = "auto"
    quantization: str | None = None
    trust_remote_code: bool = True
    enable_prefix_caching: bool = True

    # LoRA settings
    lora: LoRAConfig = field(default_factory=LoRAConfig)

    # Tool calling
    tool_call_parser: str = "hermes"  # hermes, llama, mistral, etc.

    # Reasoning parser (passed as --reasoning-parser to vllm serve)
    # Extracts thinking/reasoning into a separate field in the response.
    # e.g., "qwen3" for Qwen 3/3.5 models. None = disabled.
    reasoning_parser: str | None = None

    # Chat template kwargs (passed to vLLM as --default-chat-template-kwargs)
    # e.g., {"enable_thinking": false} for Qwen 3.5 to suppress CoT output
    chat_template_kwargs: dict[str, Any] = field(default_factory=dict)

    # Extra `vllm serve` arguments, appended last (CLI: `llm-infer serve ... -- <args>`)
    # e.g., ["--speculative-config", '{"method": "mtp", "num_speculative_tokens": 3}']
    extra_args: list[str] = field(default_factory=list)

    # Logging of the `vllm serve` process
    logging: VLLMServerLoggingConfig = field(default_factory=VLLMServerLoggingConfig)

    # Warmup
    warmup: bool = True

    # Concurrency (dispatch layer)
    max_concurrent: int = 4  # Max concurrent HTTP requests to vLLM server

    @property
    def address(self) -> tuple[str, int]:
        """The host name and port the engine connects to; a port in host is ignored."""
        parsed = _parse_host(self.host)
        return parsed.hostname or parsed.netloc.split(":")[0], self.port

    @property
    def base_url(self) -> str:
        """The server's URL, built from address and host's scheme."""
        hostname, port = self.address
        return f"{_parse_host(self.host).scheme or 'http'}://{hostname}:{port}"

    @classmethod
    def from_dict(
        cls, data: dict[str, Any], model_path: str = ""
    ) -> "VLLMServerConfig":
        """Create config from dictionary (vllm_server section of config file).

        Args:
            data: Dictionary with vllm-server config values.
            model_path: Path to model weights.

        Returns:
            VLLMServerConfig instance with values from dict, defaults for missing keys.
        """
        from dataclasses import fields

        kwargs: dict[str, Any] = {"model_path": model_path}
        for f in fields(cls):
            if f.name == "lora" and "lora" in data:
                # Parse lora config using existing helper
                lora_data = data["lora"] or {}
                kwargs["lora"] = LoRAConfig(
                    enabled=lora_data.get("enabled", False),
                    max_loras=lora_data.get("max_loras", 4),
                    max_lora_rank=lora_data.get("max_lora_rank", 128),
                    base_path=lora_data.get("base_path"),
                )
            elif f.name == "logging" and "logging" in data:
                kwargs["logging"] = VLLMServerLoggingConfig.from_dict(data["logging"])
            elif f.name != "model_path" and f.name in data:
                kwargs[f.name] = data[f.name]
        return cls(**kwargs)


@dataclass
class PEFTEngineConfig:
    """PEFT engine configuration for PROMPT_TUNING and other PEFT adapters.

    This engine uses HuggingFace Transformers + PEFT library directly,
    as vLLM's --enable-lora only supports LoRA adapters.

    Use with backends.engine=peft for PROMPT_TUNING adapter inference.
    For LoRA adapters in production, use vllm-server instead.
    """

    device: str = "cuda"  # Device to load model on
    dtype: str = "auto"  # Model dtype (auto, float16, bfloat16)
    max_cached_adapters: int = 4  # LRU cache size for loaded adapters
    warmup: bool = True  # Run warmup on first adapter load
    load_in_4bit: bool = False  # Use bitsandbytes 4-bit quantization
    adapter_base_path: str | None = None  # Base directory for adapter weights


@dataclass
class EnginesConfig:
    """Engine configurations container.

    Contains configuration for all available engine backends.
    The active engine is selected via backends.engine.
    """

    native: NativeEngineConfig = field(default_factory=NativeEngineConfig)
    vllm: VLLMConfig = field(default_factory=VLLMConfig)
    ollama: OllamaConfig = field(default_factory=OllamaConfig)
    vllm_server: VLLMServerConfig = field(default_factory=VLLMServerConfig)
    peft: PEFTEngineConfig = field(default_factory=PEFTEngineConfig)


@dataclass
class ThirdPartyLoggingConfig:
    """Third-party library logging levels.

    Controls log verbosity for external libraries:
    - torch: PyTorch (C++ core, Python bindings) - inductor, dynamo, distributed
    - transformers: HuggingFace transformers (Python)

    Note: HuggingFace tokenizers (Rust) prints to stdout and cannot be controlled.
    """

    torch: str = "warning"  # Suppresses inductor/dynamo noise
    transformers: str = "error"  # Suppresses "Special tokens" warning

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ThirdPartyLoggingConfig":
        """Create from the third_party_logging section."""
        return cls(
            torch=data.get("torch", "warning"),
            transformers=data.get("transformers", "error"),
        )


@dataclass
class InferenceConfig:
    """Complete inference server configuration."""

    models: ModelsConfig = field(default_factory=ModelsConfig)
    backends: BackendsConfig = field(default_factory=BackendsConfig)
    engines: EnginesConfig = field(default_factory=EnginesConfig)
    dispatch: DispatchConfig = field(default_factory=DispatchConfig)
    api: ApiConfig = field(default_factory=ApiConfig)
    admin: AdminConfig = field(default_factory=AdminConfig)
    third_party_logging: ThirdPartyLoggingConfig = field(
        default_factory=ThirdPartyLoggingConfig
    )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "InferenceConfig":
        """Create config from dictionary."""
        backends = data.get("backends", {}) or {}
        dispatch = data.get("dispatch", {}) or {}

        return cls(
            models=ModelsConfig.from_dict(data.get("models", {}) or {}),
            backends=BackendsConfig(
                engine=backends.get("engine", "ollama"),
                model=backends.get("model", "native"),
                linear=backends.get("linear", "pytorch"),
            ),
            engines=cls._parse_engines_config(data.get("engines", {}) or {}),
            dispatch=cls._parse_dispatch_config(dispatch),
            api=cls._parse_api_config(data.get("api", {}) or {}),
            admin=AdminConfig.model_validate(data.get("admin") or {}),
            third_party_logging=ThirdPartyLoggingConfig.from_dict(
                data.get("third_party_logging") or {}
            ),
        )

    @classmethod
    def _parse_dispatch_config(cls, dispatch: dict[str, Any]) -> DispatchConfig:
        """Parse dispatch config with handler primary/fallback support."""
        handler = dispatch.get("handler", {})

        # Support both dict (primary/fallback) and string (legacy) formats
        if isinstance(handler, dict):
            handler_primary = handler.get("primary", "concurrent_http")
            handler_fallback = handler.get("fallback", "bounded")
        else:
            # Legacy string format: use as fallback, default primary to concurrent_http
            handler_primary = "concurrent_http"
            handler_fallback = handler or "bounded"

        return DispatchConfig(
            handler_primary=handler_primary,
            handler_fallback=handler_fallback,
            max_pending=dispatch.get("max_pending", 10),
            poll_timeout=dispatch.get("poll_timeout", 0.01),
            batch_streaming=dispatch.get("batch_streaming", False),
            in_flight_join_timeout=dispatch.get("in_flight_join_timeout", 2.0),
            server_stop_timeout=dispatch.get("server_stop_timeout", 2.0),
        )

    @classmethod
    def _parse_api_config(cls, api_data: dict[str, Any]) -> ApiConfig:
        """Parse API config including nested uvicorn config."""
        uvicorn_data = api_data.get("uvicorn", {}) or {}

        uvicorn_config = UvicornConfig(
            workers=uvicorn_data.get("workers", 1),
            timeout_keep_alive=uvicorn_data.get("timeout_keep_alive", 5),
            limit_concurrency=uvicorn_data.get("limit_concurrency"),
            limit_max_requests=uvicorn_data.get("limit_max_requests"),
            backlog=uvicorn_data.get("backlog", 2048),
            log_level=uvicorn_data.get("log_level", "warning"),
            access_log=uvicorn_data.get("access_log", False),
            ssl_keyfile=uvicorn_data.get("ssl_keyfile"),
            ssl_certfile=uvicorn_data.get("ssl_certfile"),
        )

        return ApiConfig(
            host=api_data.get("host", "0.0.0.0"),
            port=api_data.get("port", 8000),
            title="Inference Server",
            description="LLM inference with process isolation and OpenAI API compatibility",
            version="0.1.0",
            response_timeout=api_data.get("response_timeout", 300.0),
            log_file=api_data.get("log_file"),
            uvicorn=uvicorn_config,
        )

    @classmethod
    def _parse_native_config(cls, data: dict[str, Any]) -> NativeEngineConfig:
        """Parse native engine configuration."""
        return NativeEngineConfig(
            num_blocks=data.get("num_blocks", 1024),
            block_size=data.get("block_size", 16),
            max_batch_size=data.get("max_batch_size", 1),
            device=data.get("device", "cuda"),
            dtype=data.get("dtype", "float16"),
            attention_backend=data.get("attention_backend", "auto"),
            torch_compile=data.get("torch_compile", False),
            warmup=data.get("warmup", False),
        )

    @classmethod
    def _parse_vllm_config(cls, data: dict[str, Any]) -> VLLMConfig:
        """Parse vLLM engine configuration."""
        _reject_removed_vllm_keys(data)
        return VLLMConfig(
            task=data.get("task", "generate"),
            gpu_memory_gb=data.get("gpu_memory_gb"),
            gpu_memory_utilization=data.get("gpu_memory_utilization", 0.9),
            cpu_offload_gb=data.get("cpu_offload_gb", 0.0),
            max_model_len=data.get("max_model_len"),
            tensor_parallel_size=data.get("tensor_parallel_size", 1),
            pipeline_parallel_size=data.get("pipeline_parallel_size", 1),
            max_num_seqs=data.get("max_num_seqs", 256),
            max_num_batched_tokens=data.get("max_num_batched_tokens"),
            scheduling_policy=data.get("scheduling_policy", "fcfs"),
            enable_prefix_caching=data.get("enable_prefix_caching", True),
            kv_cache_dtype=data.get("kv_cache_dtype", "auto"),
            enforce_eager=data.get("enforce_eager", False),
            disable_custom_all_reduce=data.get("disable_custom_all_reduce", False),
            disable_log_stats=data.get("disable_log_stats", False),
            max_cudagraph_capture_size=data.get("max_cudagraph_capture_size"),
            quantization=data.get("quantization"),
            spec_model=data.get("spec_model"),
            spec_tokens=data.get("spec_tokens"),
            dtype=data.get("dtype", "auto"),
            trust_remote_code=data.get("trust_remote_code", True),
            warmup=data.get("warmup", True),
            lora=cls._parse_lora_config(data.get("lora", {}) or {}),
        )

    @classmethod
    def _parse_lora_config(cls, data: dict[str, Any]) -> LoRAConfig:
        """Parse LoRA configuration section."""
        return LoRAConfig(
            enabled=data.get("enabled", False),
            max_loras=data.get("max_loras", 4),
            max_lora_rank=data.get("max_lora_rank", 128),
            base_path=data.get("base_path"),
        )

    @classmethod
    def _parse_ollama_config(cls, data: dict[str, Any]) -> OllamaConfig:
        """Parse Ollama engine configuration."""
        return OllamaConfig.from_dict(data)

    @classmethod
    def _parse_vllm_server_config(cls, data: dict[str, Any]) -> VLLMServerConfig:
        """Parse vLLM server engine configuration."""
        return VLLMServerConfig.from_dict(data)

    @classmethod
    def _parse_peft_config(cls, data: dict[str, Any]) -> PEFTEngineConfig:
        """Parse PEFT engine configuration."""
        return PEFTEngineConfig(
            device=data.get("device", "cuda"),
            dtype=data.get("dtype", "auto"),
            max_cached_adapters=data.get("max_cached_adapters", 4),
            warmup=data.get("warmup", True),
            load_in_4bit=data.get("load_in_4bit", False),
            adapter_base_path=data.get("adapter_base_path"),
        )

    @classmethod
    def _parse_engines_config(cls, engines_data: dict[str, Any]) -> EnginesConfig:
        """Parse engines configuration section."""
        return EnginesConfig(
            native=cls._parse_native_config(engines_data.get("native", {}) or {}),
            vllm=cls._parse_vllm_config(engines_data.get("vllm", {}) or {}),
            ollama=cls._parse_ollama_config(engines_data.get("ollama", {}) or {}),
            vllm_server=cls._parse_vllm_server_config(
                engines_data.get("vllm_server", {}) or {}
            ),
            peft=cls._parse_peft_config(engines_data.get("peft", {}) or {}),
        )

    def apply_env_overrides(self) -> "InferenceConfig":
        """Apply environment variable overrides.

        Uses EnvConfigOverride strategy for env -> config mapping.
        """
        return apply_standard_overrides(self, cli_overrides=None)

    def apply_cli_overrides(
        self,
        host: str | None = None,
        port: int | None = None,
        handler: str | None = None,
        log_file: str | None = None,
        model_path: str | None = None,
        engine: str | None = None,
        overrides: dict[str, str] | None = None,
    ) -> "InferenceConfig":
        """Apply CLI argument overrides.

        Uses CliConfigOverride strategy. CLI takes precedence over env.

        Args:
            overrides: Generic key=value overrides using dotted paths,
                e.g. {"engines.vllm.gpu_memory_utilization": "0.05"}
        """
        cli = CliOverrides(
            host=host,
            port=port,
            handler=handler,
            log_file=log_file,
            model_path=model_path,
            engine=engine,
            generic=overrides,
        )
        return apply_standard_overrides(self, cli_overrides=cli)
