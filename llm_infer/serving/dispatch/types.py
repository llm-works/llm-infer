# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-infer Authors

"""Internal data types for request dispatch."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING, Any, Protocol

from ...engines.protocol import EngineRequestError
from ...schemas.openai import FinishReason

if TYPE_CHECKING:
    from ...context import RequestContext


@dataclass
class ResponseAdapterInfo:
    """LoRA adapter info for internal response types."""

    requested: str | None = None
    actual: str | None = None
    fallback: bool = False
    mtime: str | None = None
    md5: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Convert to dict for JSON serialization."""
        return {
            "requested": self.requested,
            "actual": self.actual,
            "fallback": self.fallback,
            "mtime": self.mtime,
            "md5": self.md5,
        }


class RequestStatus(Enum):
    """Status of an inference request."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    REJECTED = "rejected"
    FAILED = "failed"
    UNAVAILABLE = "unavailable"  # Answered without a result: server shutting down
    RELEASED = "released"  # Answered without a result: backend released by an admin


@dataclass
class Request:
    """Internal inference request (queue message)."""

    id: str
    prompt: str
    # None = no cap: the engine generates up to the remaining context window
    max_tokens: int | None
    context: RequestContext | None = None  # Shared context for logging/timing
    # None = not set by the caller: the engine's default applies (vLLM and
    # Ollama: the model's own generation settings)
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    repetition_penalty: float = 1.1
    stream: bool = False
    use_chat_template: bool | None = None
    stop_sequences: list[str] | None = None
    messages: list[dict[str, Any]] | None = None  # Chat messages for multi-turn
    model: str | None = None  # Requested model (may be adapter key for compatibility)
    adapter: str | None = None  # Explicit LoRA adapter key (takes priority over model)
    # Tool calling support
    tools: list[dict[str, Any]] | None = None  # OpenAI-format tool definitions
    tool_choice: str | dict[str, Any] | None = (
        None  # "auto", "none", "required", or object
    )
    # Structured output support
    response_format: dict[str, Any] | None = None  # {"type": "json_object"} or schema
    # Chat template kwargs (e.g., {"enable_thinking": true/false} for Qwen 3.5)
    chat_template_kwargs: dict[str, Any] | None = None
    # Request fields for the backend (min_p, ...): those llm-infer does not
    # interpret, plus reasoning_effort, which it also reads; engines that call a
    # backend API forward them as given
    extra_body: dict[str, Any] | None = None

    def sampling(self) -> dict[str, Any]:
        """Sampling settings the caller set; the others keep the engine's default."""
        values = {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "top_k": self.top_k,
        }
        return {k: v for k, v in values.items() if v is not None}


@dataclass(frozen=True, slots=True)
class EngineResult:
    """An engine's generate() result, whether it returned text or a dict."""

    content: str
    reasoning: str  # "" when the engine returned none apart from content
    tool_calls: list[dict[str, Any]] | None
    usage: dict[str, Any] | None
    adapter: dict[str, Any] | None  # requested/actual/fallback/mtime/md5
    finish_reason: FinishReason | None


@dataclass
class Response:
    """Internal inference response (queue message)."""

    id: str
    status: RequestStatus
    result: str | None = None
    # Reasoning the engine returned apart from the result; "" if none
    reasoning: str = ""
    error: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    # Tool calling response (list of tool call dicts if model requested tool calls)
    tool_calls: list[dict[str, Any]] | None = None
    # LoRA adapter info (when adapter was requested)
    adapter: ResponseAdapterInfo | None = None
    # Engine-reported reason; None if the engine didn't report one
    finish_reason: FinishReason | None = None
    # HTTP status to answer a failure with; None answers 500
    http_status: int | None = None


def failure_response(request_id: str, error: Exception) -> Response:
    """A FAILED response for `error`.

    A request the backend rejected (4xx) keeps that status for the API to
    answer with; any other error is reported as a server failure.
    """
    http_status = None
    if isinstance(error, EngineRequestError) and 400 <= error.status_code < 500:
        http_status = error.status_code
    return Response(
        id=request_id,
        status=RequestStatus.FAILED,
        error=str(error),
        http_status=http_status,
    )


@dataclass
class StreamChunk:
    """
    Streaming token chunk (queue message).

    Sent incrementally during streaming generation.
    The final chunk has is_final=True and includes token counts.
    """

    id: str  # Request ID this chunk belongs to
    token: str  # The token text
    reasoning: str = ""  # Reasoning text the engine returned apart from tokens
    is_final: bool = False  # True for the last chunk
    finish_reason: FinishReason | None = None  # Only on final
    error: str | None = None  # Set on the final chunk when generation failed
    prompt_tokens: int | None = None  # Only set on final chunk
    completion_tokens: int | None = None  # Only set on final chunk
    # Tool calling support for streaming
    tool_calls: list[dict[str, Any]] | None = (
        None  # Tool calls (streamed incrementally)
    )
    # LoRA adapter info (when adapter was requested)
    adapter: ResponseAdapterInfo | None = None


class ReplySink(Protocol):
    """Where a handler puts its replies and stream chunks."""

    def put(self, item: Any) -> None: ...


class ResponseError(Exception):
    """The engine side answered with an error; ``response`` is its reply."""

    def __init__(self, response: Any) -> None:
        super().__init__(response)  # args are what unpickling passes back
        self.response = response

    def __str__(self) -> str:
        return f"Request failed: {self.response.error}"


def refusal_message(
    request: Request, status: RequestStatus, message: str
) -> Response | StreamChunk:
    """Build the message that answers a request without running it.

    Streaming requests get a final chunk carrying `message` as its error; the
    engine loop fails the request with it as ResponseError, which the
    streaming generator turns into an SSE error event. Blocking requests get a
    bare `status` response: an `error` there would also become a ResponseError
    and lose the status, whose HTTP code and message come from the API layer's
    status mapping instead.
    """
    if request.stream:
        return StreamChunk(id=request.id, token="", is_final=True, error=message)
    return Response(id=request.id, status=status)


@dataclass
class CancelRequest:
    """Stop work on an inference request the API side gave up on (queue message).

    Sent when a client's request timed out or the client disconnected.
    """

    id: str  # Id of this message (for the acknowledgement)
    request_id: str  # Id of the inference request to cancel


@dataclass
class CancelResponse:
    """Acknowledges a CancelRequest (queue message)."""

    id: str
    found: bool  # False: already finished, or unknown


@dataclass
class MetricsRequest:
    """Request for server metrics (sent from API subprocess)."""

    id: str
    reset_peak: bool = False  # If True, reset peak memory after reading


@dataclass
class MetricsResponse:
    """Response with server metrics."""

    id: str
    # GPU memory (torch - per-process)
    gpu_allocated_bytes: int
    gpu_reserved_bytes: int
    gpu_peak_bytes: int
    # GPU memory (pynvml - device-level, for vLLM)
    gpu_device_used_bytes: int = 0
    gpu_device_total_bytes: int = 0
    gpu_device_free_bytes: int = 0
    # Model memory (estimated from GPU delta during load)
    gpu_model_memory_bytes: int = 0
    # KV cache
    kv_cache_bytes: int = 0
    kv_cache_usage_perc: float = 0.0  # vLLM real-time usage (0-1)
    kv_blocks_used: int = 0
    kv_blocks_total: int = 0
    kv_block_size: int = 0
    # Sequences
    active_sequences: int = 0
    total_sequence_tokens: int = 0
    # Request queue
    pending_requests: int = 0


@dataclass
class EmbeddingRequest:
    """Internal embedding request (queue message)."""

    id: str
    inputs: list[str]  # Texts to embed
    dimensions: int | None = None  # Output dimensions (for Matryoshka embeddings)


@dataclass
class EmbeddingResponse:
    """Internal embedding response (queue message)."""

    id: str
    status: RequestStatus
    embeddings: list[list[float]] | None = None
    total_tokens: int = 0
    error: str | None = None


# ---------------------------------------------------------------------------
# Adapter control requests (for LoRA adapter management via IPC)
# ---------------------------------------------------------------------------


@dataclass
class AdapterInfo:
    """Serializable adapter information for IPC responses."""

    key: str
    name: str  # Logical name without version suffix
    loaded_at: str  # ISO timestamp
    description: str | None = None
    md5: str | None = None
    mtime: str | None = None


@dataclass
class AdapterListRequest:
    """Request to list loaded adapters (sent from API subprocess)."""

    id: str


@dataclass
class AdapterListResponse:
    """Response containing adapter list."""

    id: str
    adapters: list[AdapterInfo]


@dataclass
class AdapterRefreshRequest:
    """Request to refresh adapters (sent from API subprocess)."""

    id: str
    key: str | None = None  # None = full rescan, else refresh single adapter


@dataclass
class AdapterRefreshResponse:
    """Response from adapter refresh operation."""

    id: str
    key: str | None  # Echo back which adapter (None if full scan)
    adapters_loaded: int  # Count of enabled adapters after refresh
    status: str  # 'loaded', 'unloaded', or 'scanned'
