"""Async chat client for any OpenAI-compatible server (vLLM, SGLang, llama.cpp).

Reasoning models return their chain of thought in a separate field. vLLM and
llama.cpp call it ``reasoning_content``, newer vLLM releases call it
``reasoning``, and a server started without a reasoning parser leaves the
``<think>`` block inside ``content``. ``split_reasoning`` normalises all three,
so benchmark code only ever sees the final answer.
"""

from __future__ import annotations

import asyncio
import os
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

import yaml

# Parameters the OpenAI API defines. Anything else (top_k, min_p,
# repetition_penalty, chat_template_kwargs, ...) goes through extra_body.
OPENAI_SAMPLING_KEYS = {"temperature", "top_p", "presence_penalty", "frequency_penalty"}


def split_reasoning(content: str | None, reasoning: str | None) -> tuple[str, str]:
    """Return ``(answer, reasoning)`` with any inline think block moved out of the answer."""
    content = content or ""
    reasoning = reasoning or ""
    if "</think>" in content:
        head, _, tail = content.rpartition("</think>")
        head = head.replace("<think>", "")
        reasoning = f"{reasoning}\n{head}".strip()
        content = tail
    elif content.lstrip().startswith("<think>"):
        # The model never closed its thinking, so there is no final answer.
        reasoning = f"{reasoning}\n{content.lstrip()[len('<think>'):]}".strip()
        content = ""
    return content.strip(), reasoning


@dataclass
class Completion:
    content: str
    reasoning: str = ""
    finish_reason: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    latency_s: float = 0.0
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ChatModel(Protocol):
    """What benchmarks need from a model. Tests substitute scripted fakes."""

    name: str

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        seed: int | None = None,
        max_tokens: int | None = None,
    ) -> Completion: ...


@dataclass
class ModelConfig:
    name: str
    base_url: str
    model: str
    api_key_env: str | None = None
    sampling: dict[str, Any] = field(default_factory=dict)
    extra_body: dict[str, Any] = field(default_factory=dict)
    max_tokens: int = 32768
    concurrency: int = 64
    request_timeout_s: float = 3600.0
    max_retries: int = 6
    serve: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ModelConfig":
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(raw) - known
        if unknown:
            raise ValueError(f"{path}: unknown model config keys {sorted(unknown)}")
        return cls(**raw)

    def api_key(self) -> str:
        if self.api_key_env:
            return os.environ[self.api_key_env]
        return "EMPTY"


class OpenAIChatModel:
    """Concurrency-limited client with retries. Never raises on request errors:
    a request that keeps failing comes back as a Completion with ``error`` set,
    and the runner regenerates those items on the next invocation."""

    def __init__(self, cfg: ModelConfig):
        from openai import AsyncOpenAI

        self.cfg = cfg
        self.name = cfg.name
        self._client = AsyncOpenAI(
            base_url=cfg.base_url,
            api_key=cfg.api_key(),
            timeout=cfg.request_timeout_s,
            max_retries=0,
        )
        self._sem = asyncio.Semaphore(cfg.concurrency)

    def _request_kwargs(self, seed: int | None, max_tokens: int | None) -> dict[str, Any]:
        top_level = {k: v for k, v in self.cfg.sampling.items() if k in OPENAI_SAMPLING_KEYS}
        extra = {k: v for k, v in self.cfg.sampling.items() if k not in OPENAI_SAMPLING_KEYS}
        extra.update(self.cfg.extra_body)
        kwargs: dict[str, Any] = {
            "model": self.cfg.model,
            "max_tokens": max_tokens or self.cfg.max_tokens,
            **top_level,
        }
        if seed is not None:
            kwargs["seed"] = seed
        if extra:
            kwargs["extra_body"] = extra
        return kwargs

    async def chat(
        self,
        messages: list[dict[str, str]],
        *,
        seed: int | None = None,
        max_tokens: int | None = None,
    ) -> Completion:
        from openai import (
            APIConnectionError,
            APIStatusError,
            APITimeoutError,
            RateLimitError,
        )

        kwargs = self._request_kwargs(seed, max_tokens)
        last_error = "unknown"
        for attempt in range(self.cfg.max_retries + 1):
            async with self._sem:
                start = time.perf_counter()
                try:
                    resp = await self._client.chat.completions.create(messages=messages, **kwargs)
                    return _parse_response(resp, time.perf_counter() - start)
                except (APIConnectionError, APITimeoutError, RateLimitError) as e:
                    last_error = f"{type(e).__name__}: {e}"
                except APIStatusError as e:
                    last_error = f"HTTP {e.status_code}: {e.message}"
                    if e.status_code < 500:
                        # Bad request (e.g. prompt longer than the context window):
                        # retrying cannot help.
                        break
            if attempt < self.cfg.max_retries:
                await asyncio.sleep(min(60.0, 2.0**attempt) * (0.5 + random.random()))
        return Completion(content="", error=last_error)

    async def server_info(self) -> dict[str, Any]:
        """Best-effort description of what is being served, for run metadata."""
        import httpx

        info: dict[str, Any] = {}
        root = self.cfg.base_url.rstrip("/").removesuffix("/v1")
        async with httpx.AsyncClient(timeout=10) as http:
            for key, url in (
                ("models", f"{self.cfg.base_url.rstrip('/')}/models"),
                ("version", f"{root}/version"),  # vLLM
                ("props", f"{root}/props"),  # llama.cpp
            ):
                try:
                    r = await http.get(url)
                    if r.status_code == 200:
                        info[key] = r.json()
                except Exception:  # noqa: BLE001 - metadata only
                    pass
        return info


def _parse_response(resp: Any, latency_s: float) -> Completion:
    choice = resp.choices[0]
    msg = choice.message
    extra = getattr(msg, "model_extra", None) or {}
    raw_reasoning = extra.get("reasoning_content") or extra.get("reasoning") or ""
    content, reasoning = split_reasoning(msg.content, raw_reasoning)
    usage = getattr(resp, "usage", None)
    return Completion(
        content=content,
        reasoning=reasoning,
        finish_reason=choice.finish_reason,
        prompt_tokens=getattr(usage, "prompt_tokens", None),
        completion_tokens=getattr(usage, "completion_tokens", None),
        latency_s=round(latency_s, 3),
    )
