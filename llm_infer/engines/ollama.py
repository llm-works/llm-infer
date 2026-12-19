# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright 2026 The llm-infer Authors

"""Ollama-backed inference engine.

This module provides an inference engine that connects to an Ollama server,
enabling use of Ollama-managed models through llm-infer's unified interface.

The engine can automatically start/stop the Ollama server process with the
configured models_path, or connect to an already-running server.
"""

from __future__ import annotations

import contextlib
import json
import os
import signal
import subprocess
import time
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import httpx
from appinfra.log import Logger

from ..schemas.openai import FinishReason
from .protocol import Reasoning, StreamItem
from .remote import LineStream, RemoteEngine, add_extra_body, truncate_embedding

if TYPE_CHECKING:
    from ..context import RequestContext
    from ..serving.dispatch.config import OllamaConfig


def _convert_tool_call_to_ollama(tc: dict[str, Any]) -> dict[str, Any]:
    """Convert a single OpenAI tool_call to Ollama format.

    OpenAI: {"id": "...", "type": "function", "function": {"name": "...", "arguments": "{...}"}}
    Ollama: {"function": {"name": "...", "arguments": {...}}}
    """
    func = tc.get("function") or {}
    if not isinstance(func, dict):
        func = {}
    args = func.get("arguments", {})

    # OpenAI sends arguments as JSON string, Ollama expects dict
    if isinstance(args, str):
        try:
            args = json.loads(args) if args else {}
        except json.JSONDecodeError:
            args = {}
    elif not isinstance(args, dict):
        args = {}

    return {"function": {"name": func.get("name", ""), "arguments": args}}


def _build_tool_call_id_mapping(messages: list[dict[str, Any]]) -> dict[str, str]:
    """Build mapping of tool_call_id -> function_name from assistant messages."""
    id_to_name: dict[str, str] = {}
    for msg in messages:
        tool_calls = msg.get("tool_calls")
        if (
            msg.get("role") == "assistant"
            and isinstance(tool_calls, list)
            and tool_calls
        ):
            for tc in tool_calls:
                if not isinstance(tc, dict):
                    continue
                func = tc.get("function")
                if not isinstance(func, dict):
                    continue
                tc_id = tc.get("id", "")
                func_name = func.get("name", "")
                if tc_id and func_name:
                    id_to_name[tc_id] = func_name
    return id_to_name


def _ollama_finish_reason(data: dict[str, Any], has_tool_calls: bool) -> FinishReason:
    """Map an Ollama final response to an OpenAI finish_reason.

    Length wins over tool_calls: arguments cut off at the token limit must not
    look like a complete call.
    """
    if data.get("done_reason") == FinishReason.LENGTH:
        return FinishReason.LENGTH
    return FinishReason.TOOL_CALLS if has_tool_calls else FinishReason.STOP


def _add_ollama_extra_body(
    payload: dict[str, Any], extra_body: dict[str, Any] | None
) -> None:
    """Forward the request's backend fields (`extra_body`) to Ollama.

    Ollama reads sampling settings (min_p, ...) from `options`, which llm-infer
    always generates, so a caller's `options` are merged into it; the keys
    llm-infer set win.
    """
    extra = dict(extra_body or {})
    requested = extra.pop("options", None)
    if isinstance(requested, dict):
        for key, value in requested.items():
            payload["options"].setdefault(key, value)
    add_extra_body(payload, extra)


def _convert_single_message(
    msg: dict[str, Any], id_to_name: dict[str, str]
) -> dict[str, Any]:
    """Convert a single message from OpenAI to Ollama format."""
    tool_calls = msg.get("tool_calls")
    if msg.get("role") == "assistant" and isinstance(tool_calls, list) and tool_calls:
        return {
            "role": "assistant",
            "content": msg.get("content") or "",
            "tool_calls": [
                _convert_tool_call_to_ollama(tc)
                for tc in tool_calls
                if isinstance(tc, dict)
            ],
        }
    if msg.get("role") == "tool" and msg.get("tool_call_id"):
        tool_name = id_to_name.get(msg["tool_call_id"], "")
        converted: dict[str, Any] = {
            "role": "tool",
            "content": msg.get("content") or "",
        }
        if tool_name:
            converted["tool_name"] = tool_name
        return converted
    return msg


def _convert_messages_to_ollama_format(
    messages: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Convert OpenAI-format messages to Ollama format.

    Key differences:
    - Tool calls: Ollama has no 'id'/'type', arguments is dict not JSON string
    - Tool responses: Ollama uses 'tool_name' instead of 'tool_call_id'
    """
    id_to_name = _build_tool_call_id_mapping(messages)
    return [_convert_single_message(msg, id_to_name) for msg in messages]


def _reasoning_and_text(data: dict[str, Any]) -> tuple[str, str]:
    """Return (reasoning, text) of an Ollama response or stream line.

    /api/chat: {"message": {"thinking": ..., "content": ...}};
    /api/generate: {"thinking": ..., "response": ...}.
    """
    message = data.get("message")
    if isinstance(message, dict):
        return message.get("thinking") or "", message.get("content") or ""
    return data.get("thinking") or "", data.get("response") or ""


def _blocking_result(data: dict[str, Any]) -> dict[str, Any]:
    """Return the engine result of a non-streaming Ollama response."""
    reasoning, text = _reasoning_and_text(data)
    message = data.get("message")
    tool_calls = message.get("tool_calls") if isinstance(message, dict) else None
    result: dict[str, Any] = {
        "content": text,
        "finish_reason": _ollama_finish_reason(data, bool(tool_calls)),
    }
    if reasoning:
        result["reasoning"] = reasoning
    if tool_calls:
        result["tool_calls"] = tool_calls
    return result


def _stream_items(data: dict[str, Any]) -> list[StreamItem]:
    """Return a stream line's reasoning (as Reasoning) and text, in that order."""
    reasoning, text = _reasoning_and_text(data)
    items: list[StreamItem] = []
    if reasoning:
        items.append(Reasoning(reasoning))
    if text:
        items.append(text)
    return items


class OllamaStreamingIterator(LineStream):
    """True streaming iterator using Ollama's streaming API.

    Yields text chunks, and reasoning as Reasoning, as they arrive from
    Ollama's newline-delimited JSON stream.
    """

    _server_name = "Ollama"
    _malformed_message = "malformed JSON in stream response"

    def _handle_completion(self, data: dict[str, Any]) -> list[StreamItem]:
        """Handle stream completion, returning the final line's items."""
        self._finished = True
        self.prompt_tokens = data.get("prompt_eval_count", 0)
        self.completion_tokens = data.get("eval_count", 0)

        message = data.get("message", {})
        has_tool_calls = isinstance(message, dict) and bool(message.get("tool_calls"))
        if has_tool_calls:
            self.tool_calls = message["tool_calls"]
        self.finish_reason = _ollama_finish_reason(data, has_tool_calls)

        return _stream_items(data)

    def _process_line(self, line: str) -> list[StreamItem]:
        """Process a single stream line, returning its stream items.

        Raises:
            json.JSONDecodeError: If line contains malformed JSON.
        """
        if not line.strip():
            return []
        data = json.loads(line)
        if data.get("done", False):
            if items := self._handle_completion(data):
                return items
            raise StopIteration
        return _stream_items(data)


class OllamaEngine(RemoteEngine):
    """Ollama-backed inference engine implementing InferenceEngineProtocol.

    This engine connects to an Ollama server and proxies requests through
    its HTTP API. Ollama handles model loading, GPU memory management,
    and inference internally.

    If auto_start is enabled (default), the engine will automatically start
    the Ollama server process with the configured models_path and stop it
    on shutdown.
    """

    def __init__(self, lg: Logger, config: OllamaConfig):
        """Initialize Ollama engine.

        Args:
            lg: Logger instance.
            config: Ollama configuration.
        """
        self._lg = lg
        self._config = config
        self._process: subprocess.Popen[bytes] | None = None
        self._owns_process = False  # True if we started the server
        self._tokenize_available: bool | None = (
            None  # None=unknown, False=not supported
        )

        # HTTP client with configured timeout
        self._client = httpx.Client(
            base_url=config.host,
            timeout=httpx.Timeout(config.timeout, connect=10.0),
        )

        # Initialize server and verify connection, cleaning up on failure
        try:
            if config.auto_start and not self._is_server_running():
                self._start_server()

            self._verify_connection()
            self._model_info = self._fetch_model_info()
            self._eos_token_id = self._extract_eos_token_id()
        except Exception:
            self._client.close()
            if self._owns_process:
                self._stop_server()
            raise

    def _is_server_running(self) -> bool:
        """Check if Ollama server is already running."""
        try:
            response = self._client.get("/api/tags")
            # Use raise_for_status() instead of checking status_code or is_success
            # to avoid mypy [no-any-return] when httpx types aren't available
            response.raise_for_status()
            return True
        except httpx.HTTPError:
            return False

    def _build_server_env(self) -> dict[str, str]:
        """Build environment variables for the Ollama server subprocess."""
        env = os.environ.copy()
        env["OLLAMA_HOST"] = self._config.host
        if self._config.models_path:
            env["OLLAMA_MODELS"] = os.path.expanduser(self._config.models_path)
        return env

    def _start_server(self) -> None:
        """Start the Ollama server process."""
        env = self._build_server_env()

        extra: dict[str, str] = {"host": self._config.host}
        if self._config.models_path:
            extra["models_path"] = self._config.models_path
        self._lg.info("starting ollama server", extra=extra)

        self._process = subprocess.Popen(
            [self._config.binary_path, "serve"],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            start_new_session=True,  # Detach from parent process group
        )
        # Mark ownership immediately so cleanup works if _wait_for_server() fails
        self._owns_process = True

        self._wait_for_server()

    def _wait_for_server(self, timeout: float = 30.0) -> None:
        """Wait for the Ollama server to be ready."""
        start = time.monotonic()
        while time.monotonic() - start < timeout:
            if self._is_server_running():
                self._lg.info("ollama server is ready")
                return
            time.sleep(0.5)

        raise RuntimeError(
            f"Ollama server failed to start within {timeout}s. "
            f"Check that '{self._config.binary_path}' is installed and working."
        )

    def _stop_server(self) -> None:
        """Stop the Ollama server process if we started it."""
        if self._process is None:
            return

        self._lg.info("stopping ollama server")

        # Send SIGTERM to the process group
        with contextlib.suppress(ProcessLookupError, PermissionError):
            os.killpg(os.getpgid(self._process.pid), signal.SIGTERM)

        # Wait for graceful shutdown
        try:
            self._process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            # Force kill if it doesn't stop
            self._lg.warning("ollama server did not stop gracefully, force killing")
            with contextlib.suppress(ProcessLookupError, PermissionError):
                os.killpg(os.getpgid(self._process.pid), signal.SIGKILL)

        self._process = None

    def _verify_connection(self) -> None:
        """Verify Ollama server is reachable."""
        try:
            response = self._client.get("/api/tags")
            response.raise_for_status()
            self._lg.info(
                "connected to ollama",
                extra={"host": self._config.host},
            )
        except httpx.HTTPError as e:
            raise ConnectionError(
                f"Failed to connect to Ollama at {self._config.host}. Error: {e}"
            ) from e

    def _fetch_model_info(self) -> dict[str, Any]:
        """Fetch model information from Ollama."""
        try:
            response = self._client.post(
                "/api/show",
                json={"name": self._config.model},
            )
            response.raise_for_status()
            info: dict[str, Any] = response.json()
            self._lg.info(
                "loaded model info",
                extra={
                    "model": self._config.model,
                    "family": info.get("details", {}).get("family", "unknown"),
                    "parameter_size": info.get("details", {}).get(
                        "parameter_size", "unknown"
                    ),
                },
            )
            return info
        except httpx.HTTPError as e:
            self._lg.warning(
                "failed to fetch model info",
                extra={"model": self._config.model, "exception": e},
            )
            return {}

    def _extract_eos_token_id(self) -> int | None:
        """Extract EOS token ID from model info if available."""
        # Ollama doesn't directly expose this, but we can try to get it
        # from the model parameters or use a common default
        model_info = self._model_info.get("model_info", {})
        # Check for common parameter names
        for key in ["eos_token_id", "eos_id"]:
            if key in model_info:
                return int(model_info[key])
        return None

    @property
    def model_name(self) -> str:
        """Return model name."""
        return self._config.model

    @property
    def eos_token_id(self) -> int | None:
        """End-of-sequence token ID."""
        return self._eos_token_id

    # -------------------------------------------------------------------------
    # InferenceEngineProtocol: Tokenization methods
    # -------------------------------------------------------------------------

    def count_tokens(self, text: str, use_chat_template: bool | None = None) -> int:
        """Count tokens in text using Ollama's tokenize API."""
        tokens = self.tokenize(text, use_chat_template)
        return len(tokens)

    def tokenize(self, text: str, use_chat_template: bool | None = None) -> list[int]:
        """Tokenize text using Ollama's tokenize API.

        Note: When Ollama's tokenize API is unavailable (common), returns an
        estimated token count as a list of sequential integers. These are NOT
        real token IDs - only use len() of the result for counting purposes.
        """
        # Skip if we already know tokenize is not supported (expected for Ollama)
        if self._tokenize_available is False:
            # Return sequential ints for length estimation only - not real token IDs
            return list(range(len(text) // 4))

        # Note: use_chat_template is handled by Ollama internally based on model
        try:
            response = self._client.post(
                "/api/tokenize",
                json={"model": self._config.model, "text": text},
            )
            response.raise_for_status()
            self._tokenize_available = True
            data = response.json()
            tokens_result: list[int] = data.get("tokens", [])
            return tokens_result
        except httpx.HTTPError:
            # Ollama doesn't support tokenize API - this is expected, use estimates
            if self._tokenize_available is None:
                self._lg.debug("tokenize not available, using estimates")
                self._tokenize_available = False
            return list(range(len(text) // 4))

    def decode_tokens(self, tokens: list[int]) -> str:
        """Decode token IDs to text using Ollama's detokenize API."""
        try:
            response = self._client.post(
                "/api/detokenize",
                json={"model": self._config.model, "tokens": tokens},
            )
            response.raise_for_status()
            data = response.json()
            text_result: str = data.get("text", "")
            return text_result
        except httpx.HTTPError as e:
            self._lg.warning(
                "detokenize failed",
                extra={"exception": e},
            )
            return ""

    def build_stop_token_ids(self, stop_sequences: list[str] | None) -> set[int]:
        """Build set of stop token IDs from EOS and stop sequences."""
        stop_ids: set[int] = set()

        if self._eos_token_id is not None:
            stop_ids.add(self._eos_token_id)

        # Only tokenize stop sequences if real tokenizer is available
        # (fallback returns fake sequential IDs starting at 0, which would be wrong)
        if stop_sequences and self._tokenize_available:
            for seq in stop_sequences:
                tokens = self.tokenize(seq, use_chat_template=False)
                if tokens:
                    stop_ids.add(tokens[0])

        return stop_ids

    def should_use_chat_template(self) -> bool:
        """Check if chat template should be used.

        Ollama handles chat templates internally, so we return True
        for chat/instruct models.
        """
        model_lower = self._config.model.lower()
        return "instruct" in model_lower or "chat" in model_lower

    def _post_json(self, endpoint: str, payload: dict[str, Any], operation: str) -> Any:
        """POST JSON to Ollama API with error handling.

        Args:
            endpoint: API endpoint (e.g., "/api/generate").
            payload: JSON payload to send.
            operation: Operation name for error messages (e.g., "generate").

        Returns:
            Parsed JSON response.

        Raises:
            RuntimeError: If the request fails.
        """
        try:
            response = self._client.post(endpoint, json=payload)
            response.raise_for_status()
        except httpx.HTTPError as e:
            self._lg.error(f"{operation} request failed", extra={"exception": e})
            raise RuntimeError(f"Ollama {operation} failed: {e}") from e
        return response.json()

    # -------------------------------------------------------------------------
    # InferenceEngineProtocol: Generation methods
    # -------------------------------------------------------------------------

    def generate(
        self,
        prompt: str,
        max_tokens: int | None = 100,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        repetition_penalty: float = 1.0,
        use_chat_template: bool | None = None,
        stop_sequences: list[str] | None = None,
        context: RequestContext | None = None,
        messages: list[dict[str, Any]] | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
        extra_body: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        """Generate text completion (blocking).

        Args:
            prompt: Input prompt text.
            max_tokens: Maximum tokens to generate.
            temperature: Sampling temperature.
            top_p: Nucleus sampling parameter.
            top_k: Top-k sampling parameter.
            repetition_penalty: Repetition penalty.
            use_chat_template: Whether to apply chat template (Ollama handles this).
            stop_sequences: Sequences that stop generation.
            context: Request context for logging.
            messages: Chat messages (alternative to prompt).
            tools: List of tool definitions for function calling.
            tool_choice: Controls tool usage ("auto", "none", "required", or specific).
            response_format: Structured output format (json_object or json_schema).
            extra_body: Request fields for the backend, sent as given.

        Returns:
            Dict with "content" and "finish_reason", plus "reasoning" when
            Ollama returns the model's thinking and "tool_calls" when the model
            returns tool calls.
        """
        if messages:
            return self._generate_chat(
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
                stop_sequences=stop_sequences,
                tools=tools,
                tool_choice=tool_choice,
                response_format=response_format,
                extra_body=extra_body,
            )

        payload = self._build_generate_payload(
            prompt=prompt,
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            stop_sequences=stop_sequences,
            stream=False,
            response_format=response_format,
        )
        _add_ollama_extra_body(payload, extra_body)
        return self._post_generate(payload)

    def _post_generate(self, payload: dict[str, Any]) -> dict[str, Any]:
        """POST a prompt request to /api/generate and parse the result."""
        return _blocking_result(self._post_json("/api/generate", payload, "generate"))

    def _build_chat_payload(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int | None,
        temperature: float | None,
        top_p: float | None,
        top_k: int | None,
        repetition_penalty: float,
        stop_sequences: list[str] | None,
        tools: list[dict[str, Any]] | None,
        tool_choice: str | dict[str, Any] | None,
        stream: bool,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build payload for /api/chat endpoint."""
        # Convert OpenAI-format messages to Ollama format (tool_call_id -> tool_name)
        ollama_messages = _convert_messages_to_ollama_format(messages)

        payload: dict[str, Any] = {
            "model": self._config.model,
            "messages": ollama_messages,
            "stream": stream,
            "options": self._build_options(
                max_tokens, temperature, top_p, top_k, repetition_penalty
            ),
        }
        if stop_sequences:
            payload["options"]["stop"] = stop_sequences
        if self._config.keep_alive:
            payload["keep_alive"] = self._config.keep_alive
        if tools:
            payload["tools"] = tools
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        if fmt := self._extract_ollama_format(response_format):
            payload["format"] = fmt
        return payload

    def _generate_chat(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int | None,
        temperature: float | None,
        top_p: float | None,
        top_k: int | None,
        repetition_penalty: float,
        stop_sequences: list[str] | None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
        extra_body: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Generate using chat API; the result is as for generate()."""
        payload = self._build_chat_payload(
            messages,
            max_tokens,
            temperature,
            top_p,
            top_k,
            repetition_penalty,
            stop_sequences,
            tools,
            tool_choice,
            stream=False,
            response_format=response_format,
        )
        _add_ollama_extra_body(payload, extra_body)
        return _blocking_result(self._post_json("/api/chat", payload, "chat"))

    def _build_generate_payload(
        self,
        prompt: str,
        max_tokens: int | None,
        temperature: float | None,
        top_p: float | None,
        top_k: int | None,
        repetition_penalty: float,
        stop_sequences: list[str] | None,
        stream: bool,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build payload for /api/generate endpoint."""
        payload: dict[str, Any] = {
            "model": self._config.model,
            "prompt": prompt,
            "stream": stream,
            "options": self._build_options(
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                repetition_penalty=repetition_penalty,
            ),
        }

        if stop_sequences:
            payload["options"]["stop"] = stop_sequences

        if self._config.keep_alive:
            payload["keep_alive"] = self._config.keep_alive

        if fmt := self._extract_ollama_format(response_format):
            payload["format"] = fmt

        return payload

    def _build_options(
        self,
        max_tokens: int | None,
        temperature: float | None,
        top_p: float | None,
        top_k: int | None,
        repetition_penalty: float,
    ) -> dict[str, Any]:
        """Build Ollama options dict."""
        # Sampling fields left None are omitted: the model's own defaults apply
        sampling = {"temperature": temperature, "top_p": top_p, "top_k": top_k}
        options: dict[str, Any] = {k: v for k, v in sampling.items() if v is not None}
        options["repeat_penalty"] = repetition_penalty
        # Omitted num_predict: Ollama's default (-1), as its own OpenAI endpoint does
        if max_tokens is not None:
            options["num_predict"] = max_tokens

        # Apply config-level options
        if self._config.num_ctx:
            options["num_ctx"] = self._config.num_ctx
        if self._config.num_gpu is not None:
            options["num_gpu"] = self._config.num_gpu

        return options

    def _extract_ollama_format(
        self, response_format: dict[str, Any] | None
    ) -> str | dict[str, Any] | None:
        """Convert response_format to Ollama's format parameter.

        Ollama supports:
        - "json" for basic JSON output
        - JSON Schema dict for schema-based output
        """
        if response_format is None:
            return None
        fmt_type = response_format.get("type")
        if fmt_type == "json_object":
            return "json"
        if fmt_type == "json_schema":
            raw_schema = response_format.get("json_schema", {}).get("schema", {})
            if isinstance(raw_schema, Mapping) and raw_schema:
                # Workaround for Ollama structured output issues:
                # JSON Schema allows extra properties by default, so models may output
                # fields not in the schema. Setting additionalProperties=false enforces
                # strict compliance. See: https://github.com/ollama/ollama/issues/10001
                # and https://github.com/ollama/ollama/issues/7978
                schema: dict[str, Any] = dict(raw_schema)  # Don't mutate original
                if (
                    schema.get("type") == "object"
                    and "additionalProperties" not in schema
                ):
                    schema["additionalProperties"] = False
                return schema
            return "json"
        return None

    def _build_chat_stream_payload(
        self,
        messages: list[dict[str, Any]],
        max_tokens: int | None,
        temperature: float | None,
        top_p: float | None,
        top_k: int | None,
        repetition_penalty: float,
        stop_sequences: list[str] | None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Build payload for streaming chat endpoint."""
        return self._build_chat_payload(
            messages,
            max_tokens,
            temperature,
            top_p,
            top_k,
            repetition_penalty,
            stop_sequences,
            tools,
            tool_choice,
            stream=True,
            response_format=response_format,
        )

    def generate_stream_sync(
        self,
        prompt: str,
        max_tokens: int | None = 100,
        temperature: float | None = None,
        top_p: float | None = None,
        top_k: int | None = None,
        repetition_penalty: float = 1.0,
        use_chat_template: bool | None = None,
        stop_sequences: list[str] | None = None,
        context: RequestContext | None = None,
        messages: list[dict[str, Any]] | None = None,
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        response_format: dict[str, Any] | None = None,
        extra_body: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> OllamaStreamingIterator:
        """Generate text with streaming."""
        if messages:
            payload = self._build_chat_stream_payload(
                messages,
                max_tokens,
                temperature,
                top_p,
                top_k,
                repetition_penalty,
                stop_sequences,
                tools,
                tool_choice,
                response_format,
            )
            _add_ollama_extra_body(payload, extra_body)
            return OllamaStreamingIterator(self._lg, self._client, "/api/chat", payload)

        payload = self._build_generate_payload(
            prompt,
            max_tokens,
            temperature,
            top_p,
            top_k,
            repetition_penalty,
            stop_sequences,
            stream=True,
            response_format=response_format,
        )
        _add_ollama_extra_body(payload, extra_body)
        return OllamaStreamingIterator(self._lg, self._client, "/api/generate", payload)

    # -------------------------------------------------------------------------
    # Embedding methods
    # -------------------------------------------------------------------------

    def supports_embeddings(self) -> bool:
        """Check if engine supports embeddings."""
        return self._config.task == "embed"

    def embed(
        self,
        inputs: list[str],
        dimensions: int | None = None,
    ) -> tuple[list[list[float]], int]:
        """Generate embeddings for input texts.

        Args:
            inputs: List of texts to embed.
            dimensions: Optional output dimensions (truncation for Matryoshka).

        Returns:
            Tuple of (embeddings list, total tokens).
        """
        embeddings: list[list[float]] = []
        total_tokens = 0

        for text in inputs:
            payload = {"model": self._config.model, "prompt": text}
            data = self._post_json("/api/embeddings", payload, "embedding")
            embeddings.append(truncate_embedding(data.get("embedding", []), dimensions))
            # Estimate tokens (Ollama doesn't return token count for embeddings)
            total_tokens += len(text) // 4

        return embeddings, total_tokens

    # -------------------------------------------------------------------------
    # InferenceEngineProtocol: Utility methods (the batched processing
    # methods are RemoteEngine's no-ops)
    # -------------------------------------------------------------------------

    def memory_stats(self) -> dict[str, int | float]:
        """Return memory statistics from Ollama."""
        stats = super().memory_stats()
        try:
            response = self._client.get("/api/ps")
            response.raise_for_status()
            for model in response.json().get("models", []):
                if model.get("name") == self._config.model:
                    stats["model_memory"] = model.get("size", 0)
                    stats["allocated"] = model.get("size", 0)
                    if vram := model.get("size_vram", 0):
                        stats["device_used"] = vram
        except httpx.HTTPError as e:
            self._lg.warning("failed to fetch memory stats", extra={"exception": e})
        return stats

    def shutdown(self) -> None:
        """Shutdown the engine and stop the Ollama server if we started it."""
        self._client.close()

        if self._owns_process:
            self._stop_server()

        self._lg.info("ollama engine shutdown complete")
