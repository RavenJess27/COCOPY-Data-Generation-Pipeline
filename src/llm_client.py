"""Provider-agnostic LLM client with deterministic on-disk caching.

Providers
---------
* ``gemini``  – Google Gemini via the ``google-genai`` SDK (Interactions API).
* ``openai``  – any OpenAI-compatible chat-completions endpoint.
* ``offline`` – raises :class:`LLMUnavailable`; stages degrade gracefully
  (seed-only variants, rule-based rot transforms).

Supports per-task model routing via ``llm.models_by_purpose`` in
``pipeline_config.yaml``. Each entry may be a model string (using
``llm.provider``) or ``{"provider": ..., "model": ...}``.

Every response is cached under ``<cache_dir>/llm/<hash>.json`` keyed by
(provider, model, system, prompt, temperature, sample_idx) so re-runs are
reproducible and resumable without re-billing.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from pathlib import Path

from common import Config, read_json, stable_hash, write_json

log = logging.getLogger(__name__)


class LLMUnavailable(RuntimeError):
    """Raised when no LLM backend is configured/available."""


class LLMClient:
    def __init__(self, cfg: Config):
        self.cfg = cfg
        lc = cfg["llm"]
        self.lc = lc
        self.provider = lc.get("provider", "offline")
        self.pcfg = lc.get(self.provider, {}) or {}
        self.model = self.pcfg.get("model", "none")
        self.models_by_purpose = lc.get("models_by_purpose", {}) or {}
        self.use_cache = bool(lc.get("cache", True))
        self.cache_dir = cfg.path("cache_dir") / "llm"
        self.max_retries = int(lc.get("max_retries", 3))
        self.backoff = float(lc.get("retry_backoff_s", 4))
        self.temps = lc.get("temperatures", {})
        self._clients: dict[str, object] = {}
        self._lock = threading.Lock()
        self.stats = {"calls": 0, "cache_hits": 0, "errors": 0, "by_model": {}}

    # ------------------------------------------------------------- public
    def resolve_target(self, purpose: str) -> tuple[str, str]:
        """Return ``(provider, model)`` for ``purpose``."""
        if self.provider == "offline":
            return "offline", "none"
        override = self.models_by_purpose.get(purpose)
        if isinstance(override, dict):
            prov = override.get("provider") or self.provider
            pcfg = self.lc.get(prov, {}) or {}
            model = override.get("model") or pcfg.get("model", "none")
            return prov, model
        if isinstance(override, str) and override.strip():
            return self.provider, override.strip()
        return self.provider, self.model

    def _provider_available(self, provider: str) -> bool:
        if provider == "offline":
            return False
        pcfg = self.lc.get(provider, {}) or {}
        key_env = pcfg.get("api_key_env")
        if key_env and not os.environ.get(key_env) and not (
            provider == "openai" and pcfg.get("base_url")
        ):
            return False
        return True

    @property
    def available(self) -> bool:
        return self._provider_available(self.provider)

    def temperature(self, purpose: str) -> float:
        return float(self.temps.get(purpose, 0.4))

    def complete(self, prompt: str, *, system: str = "", purpose: str = "default",
                 sample_idx: int = 0) -> str:
        provider, model = self.resolve_target(purpose)
        if not self._provider_available(provider):
            pcfg = self.lc.get(provider, {}) or {}
            raise LLMUnavailable(
                f"LLM provider '{provider}' unavailable "
                f"(set {pcfg.get('api_key_env', 'an API key')} or use provider=offline)")
        temp = self.temperature(purpose)
        key = stable_hash(provider, model, system, prompt, temp, sample_idx, n=32)
        cpath = self.cache_dir / f"{key}.json"
        if self.use_cache and cpath.exists():
            with self._lock:
                self.stats["cache_hits"] += 1
            return read_json(cpath)["text"]

        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                with self._lock:
                    self.stats["calls"] += 1
                    mk = f"{provider}:{model}"
                    self.stats["by_model"][mk] = self.stats["by_model"].get(mk, 0) + 1
                text = self._call(provider, model, prompt, system, temp, purpose)
                if not text or not text.strip():
                    raise RuntimeError("empty LLM response")
                if self.use_cache:
                    write_json(cpath, {"provider": provider, "model": model,
                                       "purpose": purpose, "temperature": temp,
                                       "sample_idx": sample_idx, "text": text})
                return text
            except LLMUnavailable:
                raise
            except Exception as e:  # noqa: BLE001 - provider SDKs raise many types
                msg = str(e)
                if any(t in msg for t in ("Insufficient Balance", "Error code: 402", "Error code: 401",
                                          "Authentication Fails", "API key not valid", "PERMISSION_DENIED",
                                          "requests per day", "PerDay", "per day")):
                    pcfg = self.lc.get(provider, {}) or {}
                    key = os.environ.get(pcfg.get("api_key_env", ""), "")
                    raise LLMUnavailable(
                        f"{provider}:{model} refused the key ending in ...{key[-4:] or '????'}: {msg[:160]}. "
                        "Retrying will not help: check that this key belongs to the account that has the "
                        "balance, or (daily limit) switch this step to another model in the config.") from None
                last_err = e
                with self._lock:
                    self.stats["errors"] += 1
                wait = self.backoff * (2 ** attempt)
                log.warning("LLM call failed (%s/%s, %s:%s): %s; retrying in %.0fs",
                            attempt + 1, self.max_retries, provider, model, e, wait)
                time.sleep(wait)
        raise RuntimeError(f"LLM call failed after {self.max_retries} attempts: {last_err}")

    # ---------------------------------------------------------- providers
    def _call(self, provider: str, model: str, prompt: str, system: str, temp: float,
              purpose: str = "default") -> str:
        if provider == "gemini":
            return self._call_gemini(model, prompt, system, temp)
        if provider == "openai":
            return self._call_openai(model, prompt, system, temp, purpose)
        raise LLMUnavailable(provider)

    def _call_gemini(self, model: str, prompt: str, system: str, temp: float) -> str:
        from google import genai

        pcfg = self.lc.get("gemini", {}) or {}
        with self._lock:
            client = self._clients.get("gemini")
            if client is None:
                client = genai.Client(api_key=os.environ.get(pcfg.get("api_key_env", "GEMINI_API_KEY")))
                self._clients["gemini"] = client
        gen_cfg = {"temperature": temp,
                   "max_output_tokens": int(pcfg.get("max_output_tokens", 32768))}
        if pcfg.get("thinking_level"):
            gen_cfg["thinking_level"] = pcfg["thinking_level"]
        kwargs = dict(model=model, input=prompt, generation_config=gen_cfg, store=False)
        if system:
            kwargs["system_instruction"] = system
        interaction = client.interactions.create(**kwargs)
        return interaction.output_text or ""

    def _thinking(self, purpose: str) -> dict:
        """DeepSeek thinking settings: llm.openai.thinking / reasoning_effort, overridable per purpose in
        models_by_purpose. Only sent when set (other OpenAI-style servers, e.g. vLLM, may reject them)."""
        pcfg = self.lc.get("openai", {}) or {}
        over = self.models_by_purpose.get(purpose)
        over = over if isinstance(over, dict) else {}
        thinking = over.get("thinking", pcfg.get("thinking"))
        effort = over.get("reasoning_effort", pcfg.get("reasoning_effort"))
        extra = {}
        if thinking:
            extra["thinking"] = {"type": str(thinking)}
        if effort and str(thinking) != "disabled":
            extra["reasoning_effort"] = str(effort)
        return extra

    def _call_openai(self, model: str, prompt: str, system: str, temp: float, purpose: str = "default") -> str:
        from openai import OpenAI

        pcfg = self.lc.get("openai", {}) or {}
        with self._lock:
            client = self._clients.get("openai")
            if client is None:
                client = OpenAI(
                    api_key=os.environ.get(pcfg.get("api_key_env", "OPENAI_API_KEY"), "EMPTY"),
                    base_url=pcfg.get("base_url") or None,
                    timeout=float(self.lc.get("request_timeout_s", 300)),
                )
                self._clients["openai"] = client
        msgs = ([{"role": "system", "content": system}] if system else []) + \
               [{"role": "user", "content": prompt}]
        resp = client.chat.completions.create(
            model=model, messages=msgs, temperature=temp,
            max_tokens=int(pcfg.get("max_output_tokens", 16384)),
            **({"extra_body": extra} if (extra := self._thinking(purpose)) else {}))
        choice = resp.choices[0]
        text = choice.message.content or ""
        if choice.finish_reason == "length":
            log.warning("%s: answer cut off at max_output_tokens (%d characters kept); raise "
                        "llm.openai.max_output_tokens if this happens often", model, len(text))
        elif not text.strip():
            log.warning("%s: empty answer (finish_reason=%s)", model, choice.finish_reason)
        return text


_SINGLETON: LLMClient | None = None


def get_client(cfg: Config) -> LLMClient:
    global _SINGLETON
    if _SINGLETON is None or _SINGLETON.cfg is not cfg:
        _SINGLETON = LLMClient(cfg)
    return _SINGLETON


def cache_path_ok(p: Path) -> bool:  # pragma: no cover - tiny helper for tests
    return p.exists() and p.suffix == ".json"
