"""Minimal stdlib-only Ollama loopback client."""

from __future__ import annotations

import json
import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_CLIENT_ERRORS = (HTTPError, URLError, TimeoutError, OSError, json.JSONDecodeError, ValueError)


@dataclass
class OllamaResult:
    """Result returned by OllamaClient.chat() and OllamaClient.chat_stream()."""

    ok: bool
    content: str = ""
    error: str | None = None
    model: str = ""
    tool_calls: list[dict[str, Any]] = field(default_factory=list)


def _normalize_tool_calls(raw_calls: Any) -> list[dict[str, Any]]:
    """Normalize Ollama message.tool_calls entries (dict or JSON-string arguments)."""
    if not isinstance(raw_calls, list):
        return []
    out: list[dict[str, Any]] = []
    for item in raw_calls:
        if not isinstance(item, dict):
            continue
        fn = item.get("function")
        if not isinstance(fn, dict):
            continue
        name = str(fn.get("name") or "").strip()
        if not name:
            continue
        raw_args = fn.get("arguments")
        if isinstance(raw_args, dict):
            args: dict[str, Any] = dict(raw_args)
        elif isinstance(raw_args, str):
            try:
                parsed = json.loads(raw_args) if raw_args.strip() else {}
                args = parsed if isinstance(parsed, dict) else {}
            except ValueError:
                args = {}
        else:
            args = {}
        entry: dict[str, Any] = {"name": name, "arguments": args}
        if item.get("id"):
            entry["id"] = str(item["id"])
        out.append(entry)
    return out


def _extract_tool_calls(data: Any) -> list[dict[str, Any]]:
    if not isinstance(data, dict):
        return []
    message = data.get("message")
    if not isinstance(message, dict):
        return []
    return _normalize_tool_calls(message.get("tool_calls"))


def _extract_content(data: Any) -> str:
    if not isinstance(data, dict):
        raise ValueError("Invalid Ollama response payload: expected object.")
    message = data.get("message", {})
    if not isinstance(message, dict):
        raise ValueError("Invalid Ollama response payload: bad message field.")
    content = message.get("content", "")
    if not isinstance(content, str):
        raise ValueError("Invalid Ollama response payload: bad content field.")
    return content


class OllamaClient:
    """Local-only client targeting a loopback Ollama HTTP endpoint."""

    def __init__(
        self,
        endpoint: str = "http://127.0.0.1:11434",
        model: str = "qwen3.5:4b",
        num_ctx: int = 4096,
        num_predict: int = 512,
        timeout_s: int = 120,
        temperature: float | None = None,
        keep_alive: str | int = "5m",
    ) -> None:
        self.endpoint = endpoint.rstrip("/")
        self.model = model
        self.num_ctx = num_ctx
        self.num_predict = num_predict
        self.timeout_s = timeout_s
        self.temperature = temperature
        self.keep_alive: str | int = keep_alive

    def _is_loopback(self) -> bool:
        parsed = urlparse(self.endpoint)
        host = (parsed.hostname or "").lower()
        return parsed.scheme in {"http", "https"} and host in _LOOPBACK_HOSTS

    def _endpoint_hostport(self) -> str:
        parsed = urlparse(self.endpoint)
        return parsed.netloc or parsed.hostname or self.endpoint

    def _format_error(self, exc: Exception) -> str:
        reason = getattr(exc, "reason", None)
        low = f"{exc} {reason or ''}".lower()
        if isinstance(exc, ConnectionRefusedError) or isinstance(reason, ConnectionRefusedError) or "connection refused" in low or "errno 111" in low:
            return f"Ollama is offline on {self._endpoint_hostport()} (connection refused) — start it with 'ollama serve' and retry."
        return f"Ollama error ({type(exc).__name__}): {exc}"

    def _build_payload(
        self,
        messages: list[dict[str, Any]],
        model: str,
        *,
        stream: bool,
        think: bool,
        response_format: dict[str, Any] | str | None = None,
        temperature: float | None = None,
        num_predict: int | None = None,
        repeat_penalty: float | None = None,
        images: list[str] | None = None,
        keep_alive: str | int | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> dict[str, Any]:
        clean_images = [img for img in (images or []) if isinstance(img, str) and img]
        out_messages = messages
        if clean_images:
            out_messages = [dict(m) for m in messages]
            for idx in range(len(out_messages) - 1, -1, -1):
                if out_messages[idx].get("role") == "user":
                    existing_imgs = out_messages[idx].get("images")
                    merged = list(existing_imgs) if isinstance(existing_imgs, list) else []
                    merged.extend(clean_images)
                    out_messages[idx]["images"] = merged
                    break
        has_images = bool(clean_images) or any(
            isinstance(m, dict) and bool(m.get("images")) for m in out_messages
        )
        effective_think = False if has_images else bool(think)
        max_toks = int(num_predict) if num_predict is not None else (1024 if effective_think else min(self.num_predict, 512))
        if temperature is not None:
            temp = float(temperature)
        else:
            temp = 0.6 if effective_think else (0.35 if self.temperature is None else self.temperature)
        opts: dict[str, Any] = {"num_ctx": self.num_ctx, "num_predict": max_toks, "temperature": temp}
        rp = (
            1.14
            if (repeat_penalty is None and not effective_think and response_format is None and temp > 0)
            else repeat_penalty
        )
        if rp is not None and float(rp) > 0:
            opts["repeat_penalty"] = float(rp)
        payload: dict[str, Any] = {
            "model": model,
            "messages": out_messages,
            "stream": stream,
            "think": effective_think,
            "keep_alive": self.keep_alive if keep_alive is None else keep_alive,
            "options": opts,
        }
        if response_format is not None:
            payload["format"] = response_format
        if tools:
            payload["tools"] = list(tools)
        return payload

    def _build_request(self, payload: dict[str, Any]) -> Request:
        body = json.dumps(payload).encode("utf-8")
        return Request(
            f"{self.endpoint}/api/chat",
            data=body,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

    def _should_retry_think(self, exc: HTTPError, payload: dict[str, Any]) -> bool:
        if exc.code != 400 or "think" not in payload:
            return False
        err_body = ""
        try:
            err_body = exc.read().decode("utf-8", errors="replace")
        except OSError:
            pass
        return "think" in err_body.lower()

    def _post_chat(self, payload: dict[str, Any], timeout_s: float | None = None) -> tuple[str, list[dict[str, Any]]]:
        t = self.timeout_s if timeout_s is None else float(timeout_s)
        with urlopen(self._build_request(payload), timeout=t) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return _extract_content(data), _extract_tool_calls(data)

    def _stream_chat(
        self,
        payload: dict[str, Any],
        on_token: Callable[[str], None] | None,
        on_thinking: Callable[[], None] | None = None,
    ) -> tuple[str, list[dict[str, Any]]]:
        chunks: list[str] = []
        tool_calls: list[dict[str, Any]] = []
        notified_think = False
        with urlopen(self._build_request(payload), timeout=self.timeout_s) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8").strip()
                if not line:
                    continue
                chunk = json.loads(line)
                msg = chunk.get("message") if isinstance(chunk, dict) else None
                if (
                    on_thinking is not None
                    and not notified_think
                    and not chunks
                    and isinstance(msg, dict)
                    and msg.get("thinking")
                ):
                    notified_think = True
                    on_thinking()
                chunk_calls = _extract_tool_calls(chunk)
                if chunk_calls:
                    tool_calls.extend(chunk_calls)
                token = _extract_content(chunk)
                if token:
                    chunks.append(token)
                    if on_token is not None:
                        on_token(token)
                if chunk.get("done"):
                    break
        return "".join(chunks), tool_calls

    def _execute(
        self, payload: dict[str, Any], model: str, call: Callable[[dict[str, Any]], Any]
    ) -> OllamaResult:
        if not self._is_loopback():
            return OllamaResult(
                ok=False, error="Only loopback Ollama endpoints are allowed.", model=model
            )
        try:
            try:
                raw_res = call(payload)
            except HTTPError as exc:
                if not self._should_retry_think(exc, payload):
                    raise
                retry = {k: v for k, v in payload.items() if k != "think"}
                raw_res = call(retry)
            if isinstance(raw_res, tuple) and len(raw_res) == 2:
                content, tool_calls = raw_res
            else:
                content, tool_calls = str(raw_res), []
            return OllamaResult(ok=True, content=content, model=model, tool_calls=list(tool_calls))
        except _CLIENT_ERRORS as exc:
            return OllamaResult(ok=False, error=self._format_error(exc), model=model)

    def chat(
        self,
        messages: list[dict[str, Any]],
        model: str | None = None,
        think: bool = False,
        format: dict[str, Any] | str | None = None,
        response_format: dict[str, Any] | str | None = None,
        temperature: float | None = None,
        num_predict: int | None = None,
        timeout_s: float | None = None,
        images: list[str] | None = None,
        keep_alive: str | int | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> OllamaResult:
        """Send a non-streaming chat request to the local Ollama endpoint."""
        m = model or self.model
        fmt = format if format is not None else response_format
        payload = self._build_payload(
            messages, m, stream=False, think=think,
            response_format=fmt, temperature=temperature, num_predict=num_predict,
            images=images, keep_alive=keep_alive, tools=tools,
        )
        return self._execute(payload, m, lambda p: self._post_chat(p, timeout_s=timeout_s))

    def ps(self, timeout_s: float = 1.5) -> dict[str, Any]:
        """Query loopback GET /api/ps for currently loaded Ollama models."""
        if not self._is_loopback():
            return {"ok": False, "online": False, "loaded": False, "models": [], "error": "Only loopback Ollama endpoints are allowed."}
        req = Request(f"{self.endpoint}/api/ps", method="GET")
        try:
            with urlopen(req, timeout=float(timeout_s)) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            raw_models = data.get("models", []) if isinstance(data, dict) else []
            models = [
                {
                    "name": str(m.get("name") or m.get("model") or ""),
                    "size_bytes": int(m["size"]) if isinstance(m.get("size"), int) else None,
                    "size_vram_bytes": int(m["size_vram"]) if isinstance(m.get("size_vram"), int) else None,
                    "expires_at": str(m.get("expires_at") or "") or None,
                }
                for m in raw_models
                if isinstance(m, dict)
            ]
            return {"ok": True, "online": True, "loaded": bool(models), "models": models, "error": None}
        except _CLIENT_ERRORS as exc:
            return {"ok": False, "online": False, "loaded": False, "models": [], "error": self._format_error(exc)}

    def unload(self, model: str | None = None, timeout_s: float = 10.0) -> OllamaResult:
        """Send keep_alive=0 to /api/generate to unload a model from VRAM cleanly."""
        m = model or self.model
        if not self._is_loopback():
            return OllamaResult(ok=False, error="Only loopback Ollama endpoints are allowed.", model=m)
        body = json.dumps({"model": m, "prompt": "", "keep_alive": 0, "stream": False}).encode("utf-8")
        req = Request(f"{self.endpoint}/api/generate", data=body, headers={"Content-Type": "application/json"}, method="POST")
        try:
            with urlopen(req, timeout=float(timeout_s)):
                pass
            return OllamaResult(ok=True, content="", model=m)
        except _CLIENT_ERRORS as exc:
            return OllamaResult(ok=False, error=self._format_error(exc), model=m)

    def warmup_async(self, keep_alive: str | int | None = None) -> bool:
        """Send a tiny loopback /api/generate keep_alive ping in a daemon thread to avoid cold-load Turn 1."""
        if not self._is_loopback():
            return False
        ka = self.keep_alive if keep_alive is None else keep_alive

        def _ping() -> None:
            body = json.dumps({"model": self.model, "prompt": "", "keep_alive": ka, "stream": False}).encode("utf-8")
            req = Request(f"{self.endpoint}/api/generate", data=body, headers={"Content-Type": "application/json"}, method="POST")
            try:
                with urlopen(req, timeout=20.0):
                    pass
                print(f"[LLM] ollama pre-warmed ({self.model})", flush=True)
            except _CLIENT_ERRORS as exc:
                print(f"[LLM] ollama pre-warm skipped ({type(exc).__name__})", flush=True)

        threading.Thread(target=_ping, name="ollama-prewarm", daemon=True).start()
        return True

    def chat_stream(
        self,
        messages: list[dict[str, str]],
        model: str | None = None,
        think: bool = False,
        on_token: Callable[[str], None] | None = None,
        on_thinking: Callable[[], None] | None = None,
        format: dict[str, Any] | str | None = None,
        response_format: dict[str, Any] | str | None = None,
        repeat_penalty: float | None = None,
        num_predict: int | None = None,
        temperature: float | None = None,
        keep_alive: str | int | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> OllamaResult:
        """Stream NDJSON chat tokens from the local Ollama endpoint."""
        m = model or self.model
        fmt = format if format is not None else response_format
        payload = self._build_payload(
            messages, m, stream=True, think=think, response_format=fmt,
            temperature=temperature, repeat_penalty=repeat_penalty, num_predict=num_predict,
            keep_alive=keep_alive, tools=tools,
        )
        return self._execute(
            payload, m, lambda p: self._stream_chat(p, on_token, on_thinking)
        )
