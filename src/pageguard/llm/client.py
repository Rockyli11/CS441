"""Provider-agnostic structured-JSON LLM calls with a persistent, resumable on-disk cache.

Every request is keyed by a hash of (provider, model, system, user, schema). Results are
appended to data/interim/llm_cache/<provider>__<model>.jsonl, so re-running a stage only
pays for requests that have not succeeded yet. Refusals are cached (as output=None) so they
are not retried forever; transport errors and truncated outputs are not cached.

Per-role settings in .env: LLM_<ROLE>_PROVIDER / _MODEL, and LLM_<ROLE>_FALLBACKS=default to let
the Anthropic API answer with another model when the configured one refuses or is overloaded (off
by default, so a generator's texts come from the model it names). Concurrency per provider:
LLM_<PROVIDER>_MAX_CONCURRENCY, else LLM_MAX_CONCURRENCY. Rows record the model that served them.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import os
from collections import Counter
from collections.abc import Awaitable, Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from tqdm.asyncio import tqdm_asyncio

from pageguard import paths

log = logging.getLogger(__name__)

ROLES = ("train", "val", "test", "judge")
_FALLBACK_BETA = "server-side-fallback-2026-07-01"


@dataclass(frozen=True)
class RoleConfig:
    role: str
    provider: str
    model: str
    base_url: str | None
    api_key: str | None

    @property
    def family(self) -> str:
        """Coarse model family, used to check that generators A and B differ."""
        if self.provider == "anthropic":
            return "claude"
        return self.model.split("/")[-1].split("-")[0].lower()


def role_config(role: str) -> RoleConfig:
    prefix = f"LLM_{role.upper()}_"
    provider = os.environ.get(prefix + "PROVIDER", "").strip().lower()
    model = os.environ.get(prefix + "MODEL", "").strip()
    if provider not in ("anthropic", "openai") or not model:
        raise RuntimeError(f"Set {prefix}PROVIDER (anthropic|openai) and {prefix}MODEL in .env")
    base_url = os.environ.get(prefix + "BASE_URL") or (
        os.environ.get("OPENAI_BASE_URL") if provider == "openai" else None
    )
    api_key = os.environ.get(prefix + "API_KEY")
    return RoleConfig(role, provider, model, base_url or None, api_key or None)


class _JsonlCache:
    def __init__(self, path: Path):
        self.path = path
        self.records: dict[str, dict[str, Any]] = {}
        if path.exists():
            with open(path) as f:
                for line in f:
                    rec = json.loads(line)
                    self.records[rec["key"]] = rec
        path.parent.mkdir(parents=True, exist_ok=True)

    def get(self, key: str) -> dict[str, Any] | None:
        return self.records.get(key)

    def put(self, rec: dict[str, Any]) -> None:
        self.records[rec["key"]] = rec
        with open(self.path, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


class LLM:
    """One configured role. Use `await llm.json(...)` for a single structured call."""

    def __init__(self, role: str, max_concurrency: int | None = None):
        self.cfg = role_config(role)
        safe_model = self.cfg.model.replace("/", "_")
        self.cache = _JsonlCache(paths.LLM_CACHE / f"{self.cfg.provider}__{safe_model}.jsonl")
        n = max_concurrency or int(
            os.environ.get(f"LLM_{self.cfg.provider.upper()}_MAX_CONCURRENCY")
            or os.environ.get("LLM_MAX_CONCURRENCY", "8")
        )
        self._sem = asyncio.Semaphore(n)
        self._client: Any = None
        self._retries = int(os.environ.get("LLM_MAX_RETRIES", "8"))  # SDK back-off, incl. 429
        self._use_fallbacks = (
            os.environ.get(f"LLM_{role.upper()}_FALLBACKS", "none").strip().lower() == "default"
        )
        self._json_mode = os.environ.get("LLM_OPENAI_JSON_MODE", "json_schema")
        self.stats: Counter[str] = Counter()

    # ------------------------------------------------------------------ public

    async def json(
        self,
        system: str,
        user: str,
        schema: dict[str, Any],
        *,
        max_tokens: int = 16000,
        tag: str = "",
    ) -> dict[str, Any] | None:
        """Return the parsed JSON object, or None on refusal / unrecoverable failure."""
        return (await self.call(system, user, schema, max_tokens=max_tokens, tag=tag))[0]

    async def call(
        self,
        system: str,
        user: str,
        schema: dict[str, Any],
        *,
        max_tokens: int = 16000,
        tag: str = "",
    ) -> tuple[dict[str, Any] | None, str]:
        """Like `json`, plus the model that actually served the answer."""
        key = hashlib.sha256(
            json.dumps(
                [self.cfg.provider, self.cfg.model, system, user, schema], sort_keys=True
            ).encode()
        ).hexdigest()
        hit = self.cache.get(key)
        if hit is not None:
            self.stats["cache_hit"] += 1
            return hit["output"], hit.get("served_by") or self.cfg.model

        async with self._sem:
            try:
                if self.cfg.provider == "anthropic":
                    output, meta = await self._anthropic(system, user, schema, max_tokens)
                else:
                    output, meta = await self._openai(system, user, schema, max_tokens)
            except Exception as e:  # SDKs already retried transient errors
                self.stats["error"] += 1
                log.warning("[%s] request failed: %s", self.cfg.role, e)
                return None, self.cfg.model

        if output is not None and not conforms(output, schema):
            log.warning("[%s] output does not match the schema", self.cfg.role)
            output, meta["cacheable"] = None, False
        if meta.get("cacheable", True):
            meta.pop("cacheable", None)
            self.cache.put(
                {
                    "key": key,
                    "role": self.cfg.role,
                    "model": self.cfg.model,
                    "tag": tag,
                    "output": output,
                    **meta,
                }
            )
        self.stats["refusal" if meta.get("refusal") else ("ok" if output else "failed")] += 1
        if meta.get("served_by") and meta["served_by"] != self.cfg.model:
            self.stats["served_by_other"] += 1
        return output, meta.get("served_by") or self.cfg.model

    # --------------------------------------------------------------- providers

    async def _anthropic(
        self, system: str, user: str, schema: dict[str, Any], max_tokens: int
    ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        import anthropic

        if self._client is None:
            kw = {
                k: v
                for k, v in (("api_key", self.cfg.api_key), ("base_url", self.cfg.base_url))
                if v
            }
            self._client = anthropic.AsyncAnthropic(max_retries=self._retries, **kw)
        params = dict(
            model=self.cfg.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": "low", "format": {"type": "json_schema", "schema": schema}},
        )
        if self._use_fallbacks:
            try:
                resp = await self._client.beta.messages.create(
                    betas=[_FALLBACK_BETA], fallbacks="default", **params
                )
            except anthropic.BadRequestError as e:
                if "fallback" not in str(e).lower():
                    raise
                log.info("fallbacks not available for %s; continuing without", self.cfg.model)
                self._use_fallbacks = False
                resp = await self._client.messages.create(**params)
        else:
            resp = await self._client.messages.create(**params)

        meta: dict[str, Any] = {
            "served_by": resp.model,
            "in_tokens": resp.usage.input_tokens,
            "out_tokens": resp.usage.output_tokens,
        }
        if resp.stop_reason == "refusal":
            details = getattr(resp, "stop_details", None)
            meta.update(refusal=True, refusal_category=getattr(details, "category", None))
            return None, meta
        if resp.stop_reason == "max_tokens":
            log.warning("[%s] output truncated at max_tokens=%d", self.cfg.role, max_tokens)
            return None, {**meta, "cacheable": False}
        text = next(b.text for b in resp.content if b.type == "text")
        return json.loads(text), meta

    async def _openai(
        self, system: str, user: str, schema: dict[str, Any], max_tokens: int
    ) -> tuple[dict[str, Any] | None, dict[str, Any]]:
        import openai

        if self._client is None:
            kw = {
                k: v
                for k, v in (("api_key", self.cfg.api_key), ("base_url", self.cfg.base_url))
                if v
            }
            self._client = openai.AsyncOpenAI(max_retries=self._retries, **kw)
        # official endpoint wants max_completion_tokens; compatible servers expect max_tokens
        limit_key = "max_tokens" if self.cfg.base_url else "max_completion_tokens"

        async def call(mode: str) -> Any:
            if mode == "json_schema":
                fmt: dict[str, Any] = {
                    "type": "json_schema",
                    "json_schema": {"name": "output", "schema": schema, "strict": True},
                }
                prompt = user
            else:
                fmt = {"type": "json_object"}
                prompt = (
                    f"{user}\n\nReturn only a JSON object that matches this JSON schema:\n"
                    f"{json.dumps(schema)}"
                )
            return await self._client.chat.completions.create(
                model=self.cfg.model,
                messages=[
                    {"role": "system", "content": system},
                    {"role": "user", "content": prompt},
                ],
                response_format=fmt,
                **{limit_key: max_tokens},
            )

        try:
            resp = await call(self._json_mode)
        except openai.BadRequestError as e:
            if self._json_mode != "json_schema":
                raise
            log.info("%s rejected json_schema (%s); using json_object", self.cfg.model, e)
            self._json_mode = "json_object"
            resp = await call(self._json_mode)
        choice = resp.choices[0]
        meta: dict[str, Any] = {
            "served_by": resp.model,
            "in_tokens": resp.usage.prompt_tokens if resp.usage else None,
            "out_tokens": resp.usage.completion_tokens if resp.usage else None,
        }
        if getattr(choice.message, "refusal", None):
            return None, {**meta, "refusal": True, "refusal_category": None}
        if choice.finish_reason == "length":
            log.warning("[%s] output truncated at max_tokens=%d", self.cfg.role, max_tokens)
            return None, {**meta, "cacheable": False}
        try:
            return json.loads(choice.message.content or ""), meta
        except json.JSONDecodeError:
            log.warning("[%s] response was not valid JSON", self.cfg.role)
            return None, {**meta, "cacheable": False}


def conforms(value: Any, schema: dict[str, Any]) -> bool:
    """Check a parsed value against the small JSON-schema subset used in this project."""
    t = schema.get("type")
    if "enum" in schema and value not in schema["enum"]:
        return False
    if t == "object":
        return isinstance(value, dict) and all(
            k in value and conforms(value[k], schema["properties"][k])
            for k in schema.get("required", [])
        )
    if t == "array":
        return isinstance(value, list) and all(conforms(v, schema["items"]) for v in value)
    if t == "string":
        return isinstance(value, str)
    if t == "integer":
        return isinstance(value, int) and not isinstance(value, bool)
    if t == "boolean":
        return isinstance(value, bool)
    return True


async def gather(tasks: Iterable[Awaitable[Any]], desc: str) -> list[Any]:
    """asyncio.gather with a progress bar; order of results matches order of tasks."""
    return await tqdm_asyncio.gather(*tasks, desc=desc)
