"""Gemini client with a persistent response cache, rate limiting and retries.

* Deterministic decoding (temperature 0). The original repo accepted a
  ``temperature`` argument but never passed it to Gemini; this fixes that.
* Every response is cached in SQLite keyed on (model, system prompt, prompt,
  temperature), so interrupted runs resume for free and results are
  re-computable offline.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from pathlib import Path
from typing import Protocol

import httpx
from tenacity import retry, retry_if_exception, stop_after_attempt, wait_random_exponential

from . import config as cfg


class LLM(Protocol):
    model: str

    def generate(self, prompt: str, system_prompt: str) -> str: ...


class ResponseCache:
    def __init__(self, db_path: Path):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        self._conn.execute("CREATE TABLE IF NOT EXISTS responses (key TEXT PRIMARY KEY, response TEXT)")
        self._lock = threading.Lock()

    @staticmethod
    def key(*parts) -> str:
        return hashlib.sha256(json.dumps(parts, ensure_ascii=False).encode()).hexdigest()

    def get(self, key: str) -> str | None:
        with self._lock:
            row = self._conn.execute("SELECT response FROM responses WHERE key=?", (key,)).fetchone()
        return row[0] if row else None

    def put(self, key: str, response: str) -> None:
        with self._lock:
            self._conn.execute("INSERT OR REPLACE INTO responses VALUES (?, ?)", (key, response))
            self._conn.commit()


class RateLimiter:
    """Simple thread-safe limiter: at most ``rpm`` calls per minute."""

    def __init__(self, rpm: float):
        self.interval = 60.0 / rpm if rpm else 0.0
        self._next = 0.0
        self._lock = threading.Lock()

    def wait(self) -> None:
        with self._lock:
            now = time.monotonic()
            sleep_for = self._next - now
            self._next = max(now, self._next) + self.interval
        if sleep_for > 0:
            time.sleep(sleep_for)


class QuotaExhausted(RuntimeError):
    """The API key's *daily* request quota is used up; rerun later to resume from the cache."""


class FatalAPIError(RuntimeError):
    """Bad key / unknown model / malformed request: retrying or continuing is pointless."""


def _is_daily_quota(exc: BaseException) -> bool:
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    text = str(exc).lower()
    return code == 429 and ("perday" in text or "per day" in text or "requests_per_day" in text)


def _is_retryable(exc: BaseException) -> bool:
    if isinstance(exc, (QuotaExhausted, FatalAPIError)):
        return False
    code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
    # the SDK raises httpx errors, which do not inherit from the built-in ConnectionError/TimeoutError
    return code in (429, 500, 502, 503, 504) or isinstance(
        exc, (TimeoutError, ConnectionError, httpx.TransportError))


class GeminiLLM:
    def __init__(self, model: str | None = None, temperature: float = 0.0, rpm: float | None = None,
                 cache_path: Path | None = None):
        from google import genai

        api_key = cfg.google_api_key()
        if not api_key:
            raise RuntimeError(
                "No Gemini API key found. Copy .env.example to .env and set GOOGLE_API_KEY "
                "(get one at https://aistudio.google.com/app/apikey)."
            )
        self.client = genai.Client(api_key=api_key)
        self.model = model or cfg.config()["GEMINI_MODEL"]
        self.temperature = temperature
        self.limiter = RateLimiter(rpm if rpm is not None else cfg.config().get("GEMINI_RPM", 60))
        self.cache = ResponseCache(cache_path or cfg.path("LLM_CACHE_PATH"))
        self.calls = 0  # number of real (uncached) API calls
        self.exhausted = False

    def _config(self, system_prompt: str):
        from google.genai import types

        kwargs = dict(system_instruction=system_prompt, temperature=self.temperature)
        # Gemini >= 2.5 models "think" by default; turn it down to the minimum so
        # the setting stays close to the non-reasoning gemini-1.5-flash of the
        # assignment (and every token goes to the answer, not hidden reasoning).
        if self.model.startswith("gemini-2.5-flash"):
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_budget=0)
        elif self.model.startswith("gemini-3") and "flash" in self.model:
            kwargs["thinking_config"] = types.ThinkingConfig(thinking_level="minimal")
        return types.GenerateContentConfig(**kwargs)

    @retry(retry=retry_if_exception(_is_retryable), wait=wait_random_exponential(min=5, max=60),
           stop=stop_after_attempt(8), reraise=True)
    def _call(self, prompt: str, system_prompt: str) -> str:
        if self.exhausted:
            raise QuotaExhausted("API unusable for the rest of this run (quota or fatal error)")
        self.limiter.wait()
        try:
            response = self.client.models.generate_content(
                model=self.model, contents=prompt, config=self._config(system_prompt)
            )
        except Exception as exc:
            if _is_daily_quota(exc):
                self.exhausted = True
                raise QuotaExhausted(str(exc)[:300]) from exc
            if (getattr(exc, "code", None) or getattr(exc, "status_code", None)) in (400, 401, 403, 404):
                self.exhausted = True  # stop every worker thread too
                raise FatalAPIError(f"{self.model}: {str(exc)[:300]}") from exc
            raise
        self.calls += 1
        return response.text or ""

    def is_cached(self, prompt: str, system_prompt: str) -> bool:
        return self.cache.get(ResponseCache.key(self.model, system_prompt, prompt, self.temperature)) is not None

    def generate(self, prompt: str, system_prompt: str) -> str:
        key = ResponseCache.key(self.model, system_prompt, prompt, self.temperature)
        cached = self.cache.get(key)
        if cached is not None:
            return cached
        text = self._call(prompt, system_prompt)
        self.cache.put(key, text)
        return text
