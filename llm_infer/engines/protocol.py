# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-infer Authors

"""Protocol interfaces for inference engines.

These protocols define the contracts for inference engines, enabling:
- Engine-agnostic handlers and serving layer
- Swappable engine implementations (native, vLLM, Ollama)
- Clear API boundaries
"""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

from ..schemas.openai import FinishReason

if TYPE_CHECKING:
    from ..context import RequestContext
    from .native.scheduler import Request


# ---------------------------------------------------------------------------
# Streaming Result Protocol
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Reasoning:
    """Reasoning text from a backend that returns it apart from the answer."""

    text: str


# What a stream yields: answer text, or reasoning the backend kept separate
StreamItem = str | Reasoning


@runtime_checkable
class StreamingResultProtocol(Protocol):
    """Protocol for streaming generation results.

    Implementations yield text one piece at a time and track generation
    metadata. A backend that returns reasoning as its own field yields it as
    Reasoning; any other text is the answer, as the model wrote it.
    """

    @property
    def prompt_tokens(self) -> int:
        """Number of prompt tokens."""
        ...

    @property
    def completion_tokens(self) -> int:
        """Number of completion tokens generated so far."""
        ...

    @property
    def finish_reason(self) -> FinishReason | None:
        """Reason generation stopped; None until generation finishes."""
        ...

    def __iter__(self) -> Iterator[StreamItem]:
        """Iterate over generated text."""
        ...

    def __next__(self) -> StreamItem:
        """Get the next piece of generated text."""
        ...


# ---------------------------------------------------------------------------
# Inference Engine Protocol
# ---------------------------------------------------------------------------


@runtime_checkable
class InferenceEngineProtocol(Protocol):
    """Protocol for inference engine abstraction.

    This protocol defines the contract between request handlers and the engine,
    enabling decoupling and testability. Handlers should depend on this protocol
    rather than the concrete InferenceEngine class.
    """

    @property
    def eos_token_id(self) -> int | None:
        """End-of-sequence token ID."""
        ...

    def should_use_chat_template(self) -> bool:
        """Check if chat template should be used based on model name."""
        ...

    def supports_embeddings(self) -> bool:
        """Check if engine supports embeddings."""
        ...

    def embed(
        self,
        inputs: list[str],
        dimensions: int | None = None,
    ) -> tuple[list[list[float]], int]:
        """Generate embeddings for input texts.

        Args:
            inputs: List of texts to embed.
            dimensions: Optional output dimensions (for Matryoshka embeddings).

        Returns:
            Tuple of (embeddings list, total tokens).
        """
        ...

    def count_tokens(self, text: str, use_chat_template: bool | None = None) -> int:
        """Count tokens in text.

        Args:
            text: Input text.
            use_chat_template: Whether to apply chat template. None = auto-detect.

        Returns:
            Number of tokens.
        """
        ...

    def tokenize(self, text: str, use_chat_template: bool | None = None) -> list[int]:
        """Tokenize text.

        Args:
            text: Input text.
            use_chat_template: Whether to apply chat template. None = auto-detect.

        Returns:
            List of token IDs.
        """
        ...

    def decode_tokens(self, tokens: list[int]) -> str:
        """Decode token IDs to text.

        Args:
            tokens: List of token IDs.

        Returns:
            Decoded text.
        """
        ...

    def build_stop_token_ids(self, stop_sequences: list[str] | None) -> set[int]:
        """Build set of stop token IDs from EOS and stop sequences.

        Args:
            stop_sequences: Optional list of stop strings.

        Returns:
            Set of token IDs that should stop generation.
        """
        ...

    def resolve_max_tokens(self, max_tokens: int | None, prompt_len: int) -> int:
        """Return the generation budget for a batched request.

        Args:
            max_tokens: Requested cap, or None for the remaining context window.
            prompt_len: Prompt length in tokens.

        Returns:
            Concrete max_tokens for the engine request.
        """
        ...

    def prefill_request(self, request: "Request") -> None:
        """Run prefill phase for a request.

        Allocates KV cache and runs the prefill forward pass.

        Args:
            request: Request with prompt_tokens set.
        """
        ...

    def step_decode(self, requests: "list[Request]") -> list[int | None]:
        """Run one batched decode step.

        Args:
            requests: List of requests (must have completed prefill).

        Returns:
            List of generated token IDs (None for finished/skipped).
        """
        ...

    def free_request(self, request: "Request") -> None:
        """Free resources (KV cache) for a completed request.

        Args:
            request: The request to free.
        """
        ...

    def generate(
        self,
        prompt: str,
        max_tokens: int | None = 100,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = 0,
        repetition_penalty: float = 1.0,
        use_chat_template: bool | None = None,
        stop_sequences: list[str] | None = None,
        context: "RequestContext | None" = None,
        messages: list[dict[str, str]] | None = None,
        **kwargs: Any,
    ) -> str | dict[str, Any]:
        """Generate text from a prompt (blocking).

        Args:
            prompt: Input text prompt.
            max_tokens: Maximum tokens to generate; defaults to 100. Pass None
                to generate up to the remaining context window.
            temperature: Sampling temperature.
            top_p: Nucleus sampling threshold.
            top_k: Top-k sampling.
            repetition_penalty: Penalty for repeating tokens.
            use_chat_template: Whether to apply chat template. None = auto-detect.
            stop_sequences: Optional list of strings that stop generation.
            context: Optional request context for logging.
            messages: Optional list of chat messages (for multi-turn/system).

        Returns:
            Generated text, or a dict with "content" plus any of "reasoning"
            (from a backend that returns it apart from the answer),
            "tool_calls", "usage", "adapter" and "finish_reason" (a FinishReason).
        """
        ...

    def generate_stream_sync(
        self,
        prompt: str,
        max_tokens: int | None = 100,
        temperature: float = 1.0,
        top_p: float = 1.0,
        top_k: int = 0,
        repetition_penalty: float = 1.0,
        use_chat_template: bool | None = None,
        stop_sequences: list[str] | None = None,
        context: "RequestContext | None" = None,
        messages: list[dict[str, str]] | None = None,
        **kwargs: Any,
    ) -> "StreamingResultProtocol":
        """Stream generated tokens (sync version).

        Args:
            prompt: Input text prompt.
            max_tokens: Maximum tokens to generate; defaults to 100. Pass None
                to generate up to the remaining context window.
            temperature: Sampling temperature.
            top_p: Nucleus sampling threshold.
            top_k: Top-k sampling.
            repetition_penalty: Penalty for repeating tokens.
            use_chat_template: Whether to apply chat template. None = auto-detect.
            stop_sequences: Optional list of strings that stop generation.
            context: Optional request context for logging.
            messages: Optional list of chat messages (for multi-turn/system).

        Returns:
            StreamingResult that yields tokens and tracks metadata.
        """
        ...

    def memory_stats(self) -> dict[str, int | float]:
        """Return GPU and KV cache memory statistics.

        Returns:
            Dict with GPU memory (bytes) and KV cache block stats.
            Some fields (e.g., usage percentages) may be floats.
        """
        ...

    def reset_peak_memory(self) -> None:
        """Reset peak memory tracking (useful between benchmark runs)."""
        ...

    def shutdown(self) -> None:
        """Shutdown the engine and release resources.

        Called during graceful shutdown. Implementations should:
        - Stop any background workers
        - Release GPU memory
        - Clean up distributed process groups
        """
        ...


class BackendNotManagedError(RuntimeError):
    """The engine's backend runs outside serve, which can't stop or start it."""


class EngineRequestError(RuntimeError):
    """The backend answered a request with an HTTP error status.

    Keeps the status so a request the backend rejected (4xx) is not reported
    to the caller as a server failure.
    """

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.message = message


@runtime_checkable
class ReleasableEngineProtocol(Protocol):
    """Engine whose backend can be stopped and started again while serve runs.

    Lets an admin free the GPU (e.g. for training) without restarting serve.
    Both methods block until done and raise BackendNotManagedError when serve
    doesn't own the backend.
    """

    @property
    def manages_backend(self) -> bool:
        """Whether serve started the backend, and so can stop and start it."""
        ...

    def release(self) -> None:
        """Stop the backend; returns once its GPU memory is freed."""
        ...

    def reacquire(self) -> None:
        """Start the backend again; returns once it can serve."""
        ...


@runtime_checkable
class AbortableEngineProtocol(Protocol):
    """Engine that can abort one in-flight request by its id.

    The id is the RequestContext id passed to generate() / generate_stream_sync().
    The aborted call raises inflight.RequestAbortedError in the thread running it.
    """

    def abort(self, request_id: str) -> None:
        """Abort the request now, or as soon as its call starts."""
        ...

    def forget_abort(self, request_id: str) -> None:
        """Drop abort state once the request's work has ended.

        Needed when the work ended without reaching the backend (e.g. it failed
        before its call), which would otherwise leave the abort recorded.
        """
        ...
