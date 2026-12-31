#!/usr/bin/env python3
# Licensed under the PolyForm Noncommercial License 1.0.0.
# Copyright (c) 2026 Nicolas Pepin (npepin@umiquity.com).
# See LICENSE.md for full license text and terms.
"""What a model can read and write at once, asked from the server that runs it.

The answer decides whether a document is rewritten in one go. Only settings that
are left to `auto` use it; a number in the settings is the user's own limit.
`MCP-Rust/src/limits.rs` implements the same behaviour for the Rust server.
"""
from __future__ import annotations

import copy
from typing import Any, Dict, List, NamedTuple, Optional

import requests

import claude_code_llm

AUTO = "auto"


class Limits(NamedTuple):
    context: Optional[int] = None  # prompt and answer together, in tokens
    output: Optional[int] = None   # the answer alone, including any reasoning


# Every model that Claude Code offers has at least these limits. It reports the exact
# ones only with an answer.
CLAUDE_CODE_LEAST = Limits(200_000, 32_000)

_known: Dict[tuple, Limits] = {}


# Function: Read the two limits from LLM settings or from a roster entry.
def limit_settings(data: Dict[str, Any], base: Any = None) -> Dict[str, Any]:
    def read(key: str) -> tuple[Optional[int], bool]:
        value = data.get(key)
        if isinstance(value, str) and value.strip().lower() == AUTO:
            return None, True
        try:
            return (None if value is None else int(value)), False
        except (TypeError, ValueError):
            raise ValueError(f'{key} must be a number or "{AUTO}"') from None

    output, auto_output = read("max_tokens")
    prompt, auto_prompt = read("max_prompt_tokens")
    if output is None and not auto_output and base is not None:
        auto_output = base.auto_output
    max_tokens = output if output is not None else (base.max_tokens if base is not None else 6000)
    if prompt is None and not auto_prompt and base is not None and not base.auto_prompt:
        prompt = base.max_prompt_tokens
    return {
        "max_tokens": max_tokens,
        "auto_output": auto_output,
        # Without a number of its own, the prompt gets what the model can take.
        "max_prompt_tokens": prompt if prompt is not None else max_tokens,
        "auto_prompt": prompt is None,
    }


# Function: Replace "auto" settings by the model's own limits, for a text of text_tokens.
def resolve(cfg: Any, text_tokens: int) -> Any:
    if not (cfg.auto_output or cfg.auto_prompt):
        return cfg
    cfg = copy.copy(cfg)
    apply_limits(cfg, discover(cfg, text_tokens))
    return cfg


# Function: Set the two limits of a configuration from what is known about the model.
def apply_limits(cfg: Any, limits: Limits) -> None:
    cfg.context = limits.context
    if cfg.auto_output:
        cfg.max_tokens = limits.output or (limits.context or 0) // 2 or cfg.max_tokens
    elif limits.output:
        cfg.max_tokens = min(cfg.max_tokens, limits.output)
    if limits.context:
        # Prompt and answer share the context, so leave room for the answer.
        room = limits.context - min(cfg.max_tokens, limits.context // 2)
        cfg.max_prompt_tokens = room if cfg.auto_prompt else min(cfg.max_prompt_tokens, limits.context)
    elif cfg.auto_prompt:
        cfg.max_prompt_tokens = cfg.max_tokens


# Function: Limit the answer to what the prompt leaves of the context.
def answer_limit(cfg: Any, prompt_tokens: int) -> int:
    # Some servers refuse a request whose prompt and answer could exceed the context.
    if not cfg.context:
        return cfg.max_tokens
    return min(cfg.max_tokens, max(256, cfg.context - prompt_tokens * 11 // 10))


# Function: Find the largest piece of text that these models can rewrite in one go.
def source_budget(cfgs: List[Any], overhead: int, tokens_per_second: float) -> int:
    budgets = []
    for cfg in cfgs:
        budgets.append(cfg.max_prompt_tokens - overhead)
        # With its reasoning and the JSON around it, an answer took 1.6 times the
        # estimated tokens of its source; a longer piece would be cut off.
        budgets.append(cfg.max_tokens // 2)
        if cfg.context:
            budgets.append((cfg.context - overhead) // 3)
        # A model of this speed finishes the answer before the request times out.
        budgets.append(max(1000, int(cfg.timeout_seconds * tokens_per_second)))
    return min(budgets)


def _key(cfg: Any) -> tuple:
    return cfg.provider, cfg.base_url, cfg.model


# Function: Remember the limits that Claude Code reports with an answer.
def learn_from_claude_code(cfg: Any, answer: Any) -> None:
    models = answer.get("modelUsage") if isinstance(answer, dict) else None
    models = [entry for entry in models.values() if isinstance(entry, dict)] if isinstance(models, dict) else []
    if models:
        # Claude Code may use a small model on the side; the main one wrote the most.
        main = max(models, key=lambda entry: _positive(entry.get("outputTokens")) or 0)
        limits = Limits(_positive(main.get("contextWindow")), _positive(main.get("maxOutputTokens")))
        if any(limits):
            _known[_key(cfg)] = limits


# Function: Find the limits of a model, once per run.
def discover(cfg: Any, text_tokens: int) -> Limits:
    if _key(cfg) in _known:
        return _known[_key(cfg)]
    if cfg.provider == claude_code_llm.CLAUDE_CODE:
        # A short question reveals the limits. It is worth its tokens only for a text
        # that the least limits would split.
        if text_tokens > CLAUDE_CODE_LEAST.output // 2:
            try:
                claude_code_llm.request(cfg, [{"role": "user", "content": "Reply with OK."}])
            except RuntimeError:
                pass
        return _known.get(_key(cfg), CLAUDE_CODE_LEAST)
    limits = _from_model_list(_get_json(cfg, f"{cfg.base_url}/models"), cfg.model) or _from_local_server(cfg)
    # A local server may report its limits once it has loaded the model.
    if limits or not cfg.base_url.startswith("http://"):
        _known[_key(cfg)] = limits or Limits()
    return limits or Limits()


def _positive(value: Any) -> Optional[int]:
    return value if isinstance(value, int) and not isinstance(value, bool) and value > 0 else None


def _part(value: Any, *keys: str) -> Any:
    for key in keys:
        value = value.get(key) if isinstance(value, dict) else None
    return value


# Function: Ask the provider's server for a JSON document; any failure means that it has none.
def _get_json(cfg: Any, url: str) -> Any:
    try:
        headers = {"Authorization": f"Bearer {cfg.api_key}", **cfg.extra_headers}
        response = requests.get(url, headers=headers, timeout=10)
        return response.json() if response.status_code == 200 else None
    except (requests.exceptions.RequestException, ValueError):
        return None


# Function: Read the OpenAI-compatible model list, to which several servers add limits.
def _from_model_list(listing: Any, model: str) -> Optional[Limits]:
    entries = _part(listing, "data")
    if not isinstance(entries, list):
        return None
    entry = next((item for item in entries if _part(item, "id") == model), None)
    if entry is None and len(entries) == 1:
        entry = entries[0]  # a server with one model often accepts any name for it
    context = next(filter(None, (_positive(_part(entry, *keys)) for keys in (
        ("meta", "n_ctx"),                   # llama.cpp: the context it runs with
        ("max_model_len",),                  # vLLM
        ("top_provider", "context_length"),  # OpenRouter
        ("context_length",),
        ("max_input_tokens",),               # Anthropic
    ))), None)
    output = _positive(_part(entry, "top_provider", "max_completion_tokens"))
    if not output and _positive(_part(entry, "max_input_tokens")):
        output = _positive(_part(entry, "max_tokens"))
    return Limits(context, output) if context or output else None


# Function: Ask older llama.cpp servers and Ollama, which have addresses of their own for this.
def _from_local_server(cfg: Any) -> Optional[Limits]:
    if not cfg.base_url.startswith("http://"):
        return None
    root = cfg.base_url.removesuffix("/v1")
    context = _positive(_part(_get_json(cfg, f"{root}/props"), "default_generation_settings", "n_ctx"))
    if not context:
        # Only the running context counts: Ollama cuts longer prompts without a word.
        running = _part(_get_json(cfg, f"{root}/api/ps"), "models")
        for entry in running if isinstance(running, list) else []:
            if cfg.model in (str(_part(entry, key)).removesuffix(suffix) for key in ("name", "model") for suffix in ("", ":latest")):
                context = _positive(_part(entry, "context_length"))
                break
    return Limits(context) if context else None
