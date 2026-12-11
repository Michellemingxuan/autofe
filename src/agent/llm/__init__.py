"""The model the agent runs on: openai directly, or safechain.

Both give the openai-agents SDK an ``AsyncOpenAI``-shaped client, so nothing
above this package knows which one it has. The safechain client
(:mod:`agent.llm.safechain`, with :mod:`agent.llm.firewall`) is copied from
AgenticSys_v2 and revised here - no checkout of it is needed.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from agents import ModelSettings, OpenAIChatCompletionsModel

from validation.config import LLMConfig

__all__ = ["build_model", "run_sync", "model_settings", "is_reasoning", "timeouts"]

# Reasoning models: gpt-5 and later, and the o-series - by name, or a safechain key
# that ends in one ("azure/gpt-5-mini").
_REASONING = re.compile(r"(^|[/:_])(gpt-?([5-9]|\d\d)|o\d)", re.I)


def is_reasoning(model: str | None) -> bool:
    return bool(model and _REASONING.search(model))


def model_settings(llm: LLMConfig, model: str | None = None, **extra: Any) -> ModelSettings:
    """The settings an agent's calls go with: for a reasoning model, its reasoning
    effort (low unless the config says) and verbosity; nothing of either for another
    model, which would reject them."""
    name = model or llm.model
    if not is_reasoning(name):
        return ModelSettings(**extra)
    from openai.types.shared import Reasoning

    gpt = re.search(r"gpt", name, re.I) is not None      # the o-series has no verbosity
    return ModelSettings(reasoning=Reasoning(effort=llm.reasoning_effort or "low"),
                         verbosity=(llm.verbosity if gpt else None), **extra)

# One safechain client per (model, log folder) for the process: its model is
# built once - a token acquisition - and reused by every agent and run after.
_SAFECHAIN: dict[tuple[str, str, float, float], object] = {}


# A reasoning model thinks before it answers: a call of a minute is normal, not a
# stall. The defaults (LLMConfig: 180s, a re-issue at 40s) would cut most of its
# calls short and send them again - for one, these; a value set in the config stays.
_DEFAULT_TIMEOUTS = (180.0, 40.0)
REASONING_TIMEOUTS = (360.0, 150.0)


def timeouts(llm: LLMConfig) -> tuple[float, float]:
    """A call's budget and when a call still running is re-issued, for this model."""
    set_ = (llm.timeout_s, llm.stall_retry_s)
    return REASONING_TIMEOUTS if is_reasoning(llm.model) and set_ == _DEFAULT_TIMEOUTS else set_


def build_model(llm: LLMConfig, log_dir: str | Path = "outputs/agent/llm_logs"
                ) -> OpenAIChatCompletionsModel:
    timeout_s, stall_s = timeouts(llm)
    if llm.backend == "openai":
        try:
            from dotenv import load_dotenv

            load_dotenv()
        except ImportError:  # pragma: no cover
            pass
        from openai import AsyncOpenAI

        client = AsyncOpenAI(max_retries=8, timeout=timeout_s)
        return OpenAIChatCompletionsModel(model=llm.model, openai_client=client)

    if llm.backend == "safechain":
        from agents import set_tracing_disabled

        from agent.llm.firewall import Firewall, LlmLog
        from agent.llm.safechain import SafeChainAsyncOpenAI

        set_tracing_disabled(True)           # no OpenAI key here: trace export only adds noise
        key = (llm.model, str(log_dir), timeout_s, stall_s)
        if key not in _SAFECHAIN:
            _SAFECHAIN[key] = SafeChainAsyncOpenAI(
                model_name=llm.model, firewall=Firewall(LlmLog(log_dir)),
                call_s=timeout_s, stall_s=stall_s)
        return OpenAIChatCompletionsModel(model=llm.model, openai_client=_SAFECHAIN[key])

    raise ValueError(f"unknown llm backend {llm.backend!r}; use openai or safechain")


def run_sync(agent, prompt, **kwargs):
    """``Runner.run`` in an event loop of its own - for a one-off call (the wiki keeper,
    a summary, a routing, the themes) - with the model's client closed inside that
    loop. Left open, the client is closed later, after its loop has gone: "Event
    loop is closed". The shared safechain client stays open."""
    import asyncio

    from agents import Runner

    async def run():
        try:
            return await Runner.run(agent, prompt, **kwargs)
        finally:
            client = getattr(agent.model, "_client", None)
            if client is not None and all(client is not c for c in _SAFECHAIN.values()):
                close = getattr(client, "close", None)
                if close is not None:
                    await close()

    return asyncio.run(run())
