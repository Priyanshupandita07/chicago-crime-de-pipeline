"""One small client for Gemini (default) or OpenAI, with throttling and retries.

Uses the current `google-genai` SDK (google.generativeai is deprecated).
If no API key is set, `available()` is False and callers use their rule-based fallbacks.
"""
from __future__ import annotations

import re
import time

import numpy as np

from . import config


class LLMError(RuntimeError):
    pass


class LLM:
    def __init__(self, provider: str | None = None):
        self.provider = (provider or config.LLM_PROVIDER).lower()
        self._client = None
        self._last_call = 0.0
        try:
            if self.provider == "gemini" and config.GEMINI_API_KEY:
                from google import genai

                self._client = genai.Client(api_key=config.GEMINI_API_KEY)
            elif self.provider == "openai" and config.OPENAI_API_KEY:
                from openai import OpenAI

                self._client = OpenAI(api_key=config.OPENAI_API_KEY)
        except ImportError:
            self._client = None

    # ---------------------------------------------------------------- helpers
    def available(self) -> bool:
        return self._client is not None

    @property
    def model_name(self) -> str:
        return config.GEMINI_MODEL if self.provider == "gemini" else config.OPENAI_MODEL

    def _throttle(self):
        wait = config.LLM_MIN_INTERVAL_S - (time.time() - self._last_call)
        if wait > 0:
            time.sleep(wait)
        self._last_call = time.time()

    def _retry(self, fn, attempts: int = 4):
        last = None
        for i in range(attempts):
            self._throttle()
            try:
                return fn()
            except Exception as e:  # rate limit / transient server error
                last = e
                msg = str(e).lower()
                if not any(k in msg for k in ["429", "rate", "quota", "exhausted", "500", "503", "unavailable",
                                              "timeout", "deadline"]):
                    break
                if "per day" in msg or "perday" in msg:
                    break               # daily quota: waiting a minute won't help
                # Gemini says how long to wait ("Please retry in 56.7s"); honour it
                m = re.search(r"retry in ([\d.]+)s", msg)
                wait = float(m.group(1)) + 2 if m else 2 ** i + 1
                print(f"  rate limit hit, waiting {wait:.0f}s ...")
                time.sleep(wait)
        raise LLMError(f"{self.provider} call failed: {last}")

    # ---------------------------------------------------------------- generation
    def generate(self, prompt: str, system: str = "", temperature: float = 0.2,
                 max_tokens: int = 600) -> str:
        if not self.available():
            raise LLMError("No LLM API key configured")
        if self.provider == "gemini":
            from google.genai import types

            cfg = types.GenerateContentConfig(system_instruction=system or None,
                                              temperature=temperature,
                                              max_output_tokens=max(max_tokens, 2048))  # room for "thinking"
            resp = self._retry(lambda: self._client.models.generate_content(
                model=config.GEMINI_MODEL, contents=prompt, config=cfg))
            text = resp.text
        else:
            msgs = ([{"role": "system", "content": system}] if system else []) + \
                   [{"role": "user", "content": prompt}]
            resp = self._retry(lambda: self._client.chat.completions.create(
                model=config.OPENAI_MODEL, messages=msgs, temperature=temperature, max_tokens=max_tokens))
            text = resp.choices[0].message.content
        if not text or not text.strip():
            raise LLMError("Empty response")
        return text.strip()

    # ---------------------------------------------------------------- embeddings
    def embed(self, texts: list[str], task: str = "RETRIEVAL_DOCUMENT", batch: int = 90,
              per_minute: int = config.EMBED_PER_MINUTE) -> np.ndarray:
        """Return L2-normalised vectors so cosine similarity is a plain dot product.

        The free tier counts every text as one request (100 per minute), so batches are paced
        to stay under `per_minute`.
        """
        if not self.available():
            raise LLMError("No LLM API key configured")
        out = []
        window_start, used = time.time(), 0
        for i in range(0, len(texts), batch):
            chunk = texts[i:i + batch]
            if used + len(chunk) > per_minute:
                wait = 61 - (time.time() - window_start)
                if wait > 0:
                    print(f"  embedded {i:,}/{len(texts):,}; pausing {wait:.0f}s for the per-minute limit ...")
                    time.sleep(wait)
                window_start, used = time.time(), 0
            used += len(chunk)
            if self.provider == "gemini":
                from google.genai import types

                r = self._retry(lambda: self._client.models.embed_content(
                    model=config.GEMINI_EMBED_MODEL, contents=chunk,
                    config=types.EmbedContentConfig(task_type=task)))
                out.extend(e.values for e in r.embeddings)
            else:
                r = self._retry(lambda: self._client.embeddings.create(
                    model=config.OPENAI_EMBED_MODEL, input=chunk))
                out.extend(d.embedding for d in r.data)
        v = np.asarray(out, dtype=np.float32)
        return v / np.linalg.norm(v, axis=1, keepdims=True).clip(min=1e-12)
