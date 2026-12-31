"""LLM adapter: NVIDIA NIM's OpenAI-compatible chat endpoint over plain HTTP.

The rest of the code depends only on the :class:`LLM` protocol. Calling the REST API
directly gives explicit timeouts, retries based on status codes, and no SDK to pin.
"""

from __future__ import annotations

import json
import logging
import time
from typing import Any, Iterator, Protocol

import requests

from .config import Settings
from .errors import LLMError

logger = logging.getLogger(__name__)

Messages = list[tuple[str, str]]
_sleep = time.sleep  # patched in tests
_TRANSIENT = {429, 500, 502, 503, 504}


class LLM(Protocol):
    def stream(self, messages: Messages) -> Iterator[str]: ...

    def complete(self, messages: Messages) -> str: ...


def status_error(status: int) -> LLMError:
    if status in (401, 403):
        return LLMError("The NVIDIA API key was rejected, or it has no access to this model.")
    if status in (404, 410):
        return LLMError("The configured model is not available on NVIDIA NIM (it may be retired). "
                        "Set RAGCHAT_LLM_MODEL to a current model.")
    if status == 429:
        return LLMError("The model is rate-limited right now. Please wait a moment and try again.")
    if status >= 500:
        return LLMError("The language model service is unavailable. Please try again.")
    return LLMError(f"The language model rejected the request (HTTP {status}).")


class NvidiaLLM:
    def __init__(self, model: str, api_key: str, temperature: float = 0.1, max_tokens: int = 1024,
                 retries: int = 2, base_url: str = "https://integrate.api.nvidia.com/v1",
                 timeout: int = 60, session: Any | None = None):
        self.model = model
        self._api_key = api_key
        self._temperature = temperature
        self._max_tokens = max_tokens
        self._retries = retries
        self._url = base_url.rstrip("/") + "/chat/completions"
        self._timeout = timeout
        self._http = session or requests.Session()

    def _post(self, messages: Messages, stream: bool) -> Any:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [{"role": r, "content": c} for r, c in messages],
            "temperature": self._temperature,
            "max_tokens": self._max_tokens,
            "stream": stream,
        }
        # these models reason by default, which can use up max_tokens before any answer text
        if self.model.startswith(("google/gemma-4", "nvidia/nemotron-3")):
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        response = self._http.post(
            self._url, json=payload, headers={"Authorization": f"Bearer {self._api_key}"},
            timeout=(10, self._timeout), stream=stream, allow_redirects=False,
        )
        if response.status_code != 200:
            response.close()
            raise _HTTPStatus(response.status_code)
        return response

    def _attempts(self, messages: Messages, stream: bool) -> Iterator[str]:
        attempt = 0
        while True:
            yielded = False
            try:
                response = self._post(messages, stream)
                for text in (_read_stream(response) if stream else [_read_full(response)]):
                    if text:
                        yielded = True
                        yield text
                return
            except _HTTPStatus as exc:
                retryable, error = exc.status in _TRANSIENT, status_error(exc.status)
            except requests.Timeout:
                retryable, error = True, LLMError("The language model took too long to respond.")
            except requests.RequestException:
                retryable, error = True, LLMError("Could not reach the language model service.")
            except (ValueError, KeyError, IndexError, TypeError):
                retryable, error = False, LLMError("The language model returned an unreadable or cut-off response.")
            # retry only if nothing reached the user yet (avoids duplicated output)
            if retryable and not yielded and attempt < self._retries:
                attempt += 1
                logger.warning("LLM call failed; retry %d", attempt)
                _sleep(0.5 * 3**attempt)
                continue
            logger.error("LLM call failed: %s", error.user_message)
            raise error

    def stream(self, messages: Messages) -> Iterator[str]:
        yield from self._attempts(messages, True)

    def complete(self, messages: Messages) -> str:
        return "".join(self._attempts(messages, False))


class _HTTPStatus(Exception):
    def __init__(self, status: int):
        super().__init__(status)
        self.status = status


def _read_full(response: Any) -> str:
    return response.json()["choices"][0]["message"].get("content") or ""


def _read_stream(response: Any) -> Iterator[str]:
    """Parse server-sent events. ``reasoning`` fields are deliberately ignored."""
    finished = False
    with response:
        for raw in response.iter_lines():
            line = raw.decode("utf-8") if isinstance(raw, bytes) else raw
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                return
            choices = json.loads(data).get("choices") or []
            if choices:
                finished = finished or bool(choices[0].get("finish_reason"))
                yield (choices[0].get("delta") or {}).get("content") or ""
    if not finished:
        raise ValueError("stream ended early")


def build_llm(settings: Settings, api_key: str | None) -> LLM | None:
    """Return an LLM for ``api_key`` (or the server default), or None -> retrieval-only mode."""
    key = (api_key or settings.nvidia_api_key or "").strip()
    if not key:
        return None
    return NvidiaLLM(settings.llm_model, key, settings.temperature, settings.max_tokens,
                     base_url=settings.llm_base_url, timeout=settings.llm_timeout)
