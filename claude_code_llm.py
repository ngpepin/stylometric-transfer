#!/usr/bin/env python3
# Licensed under the PolyForm Noncommercial License 1.0.0.
# Copyright (c) 2026 Nicolas Pepin (npepin@umiquity.com).
# See LICENSE.md for full license text and terms.
"""LLM requests through the user's own Claude Code sign-in (`claude -p`).

Selected with `"provider": "claude_code"` in `config.llm.json`. The `claude`
command does the signing in; this module never reads or stores a credential.
`MCP-Rust/src/claude_code.rs` implements the same behaviour for the Rust server.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Dict, List

import model_limits

OPENAI_COMPATIBLE = "openai_compatible"
CLAUDE_CODE = "claude_code"
EFFORT_LEVELS = ("low", "medium", "high", "xhigh", "max")

# Why a request failed. Only TEMPORARY failures are worth repeating unchanged.
TEMPORARY = "temporary"      # overload, rate limit, garbled output
TIMED_OUT = "timed_out"      # repeated once; after that a smaller piece is better
UNAVAILABLE = "unavailable"  # not installed, not signed in, usage limit, unknown model
TOO_LONG = "too_long"        # prompt or answer over its limit: use a smaller piece
REFUSED = "refused"

# These would send requests somewhere other than the signed-in plan, or override
# the configured effort. An API key in the environment is always preferred by
# `claude -p` and would be billed to an API account.
REMOVED_ENV = (
    "ANTHROPIC_API_KEY",
    "ANTHROPIC_AUTH_TOKEN",
    "ANTHROPIC_BASE_URL",
    "CLAUDE_CODE_SIMPLE",
    "CLAUDE_CODE_EFFORT_LEVEL",
    "CLAUDE_CODE_RETRY_WATCHDOG",
    "MAX_THINKING_TOKENS",
)
REMOVED_ENV_PREFIX = "CLAUDE_CODE_USE_"  # Bedrock, Vertex, Foundry, ...
PLAN_LIMIT_RE = re.compile(r"hit your .*\b(?:limit|budget)|spend limit|usage credits|credit balance", re.I)


class ClaudeCodeError(RuntimeError):
    def __init__(self, message: str, kind: str = TEMPORARY):
        super().__init__(message)
        self.kind = kind


# Function: Tell whether repeating the identical request could help.
def is_retryable(exc: BaseException) -> bool:
    return getattr(exc, "kind", TEMPORARY) in (TEMPORARY, TIMED_OUT)


# Function: Read the connection part of a config or roster entry.
def connection_settings(data: Dict[str, Any], base: Any = None) -> Dict[str, str]:
    provider = str(data.get("provider") or "").strip().lower()
    if not provider:
        # A roster entry that names its own endpoint is meant to be used over HTTP.
        inherit = base is not None and not data.get("base_url")
        provider = base.provider if inherit else OPENAI_COMPATIBLE
    if provider not in (OPENAI_COMPATIBLE, CLAUDE_CODE):
        raise ValueError(f"unknown provider {provider!r}: use {OPENAI_COMPATIBLE!r} or {CLAUDE_CODE!r}")
    settings = {"provider": provider}
    for key in ("api_key", "base_url", "claude_command"):
        settings[key] = str(data.get(key, getattr(base, key, "")) or "").strip()
    if provider == OPENAI_COMPATIBLE:
        if not settings["base_url"]:
            raise ValueError("base_url is required")
        if "api_key" not in data and base is None:
            raise ValueError("api_key is required (it may be blank)")
    else:
        # Leftovers from the settings template or from an earlier HTTP setup.
        settings["api_key"] = settings["base_url"] = ""
    return settings


# Function: Reject Claude Code settings that the command would silently ignore.
def validate_settings(cfg: Any) -> None:
    if cfg.provider != CLAUDE_CODE:
        return
    if cfg.think is not False and cfg.reasoning_effort and cfg.reasoning_effort not in EFFORT_LEVELS:
        raise ValueError(
            f"reasoning_effort {cfg.reasoning_effort!r} is not available with Claude Code: use one of {', '.join(EFFORT_LEVELS)}"
        )
    command = cfg.claude_command
    if command and command != os.path.basename(command) and not os.path.isabs(os.path.expanduser(command)):
        raise ValueError("claude_command must be a command name or an absolute path")


# Function: Describe where a config sends its requests.
def connection_label(cfg: Any) -> str:
    return "Claude Code login" if cfg.provider == CLAUDE_CODE else cfg.base_url


# Function: Locate the claude executable.
def find_command(command: str = "") -> str:
    found = shutil.which(os.path.expanduser(command or "claude"))
    if not found and not command:
        # Programs started from a desktop menu often lack ~/.local/bin on PATH.
        found = shutil.which(str(Path.home() / ".local" / "bin" / "claude"))
    if not found:
        raise ClaudeCodeError(
            f"Claude Code command not found: {command or 'claude'}. Install Claude Code or set claude_command to its full path",
            UNAVAILABLE,
        )
    return found


# Function: Build the environment for the claude process.
def child_environment(cfg: Any) -> Dict[str, str]:
    env = {
        key: value
        for key, value in os.environ.items()
        if key not in REMOVED_ENV and not key.startswith(REMOVED_ENV_PREFIX)
    }
    env.update({
        # `@path` in a document must stay text instead of pulling in a local file.
        "CLAUDE_CODE_DISABLE_ATTACHMENTS": "1",
        "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1",
        "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
        # Retries follow this tool's own max_retries and backoff settings.
        "CLAUDE_CODE_MAX_RETRIES": "0",
        "CLAUDE_CODE_MAX_OUTPUT_TOKENS": str(cfg.max_tokens),
    })
    if cfg.think is False:
        env["MAX_THINKING_TOKENS"] = "0"
    return env


# Function: Build the claude command line. The prompt itself goes to stdin.
def command_line(cfg: Any, system_file: str) -> List[str]:
    args = [
        find_command(cfg.claude_command), "-p",
        "--output-format", "json",
        "--model", cfg.model,
        "--tools", "",
        "--strict-mcp-config",
        "--setting-sources", "",
        "--disable-slash-commands",
        "--no-session-persistence",
        "--system-prompt-file", system_file,
    ]
    # Some models always think; the lowest effort is then the closest setting.
    effort = "low" if cfg.think is False else cfg.reasoning_effort
    if effort:
        args += ["--effort", effort]
    return args


# Function: Turn the command's JSON result into text and usage, or raise.
def parse_result(stdout: str, stderr: str, exit_code: int, max_tokens: int) -> tuple[str, Dict[str, Any]]:
    try:
        data = json.loads(stdout)
    except ValueError:
        data = None
    if not isinstance(data, dict):
        detail = (stderr.strip() or stdout.strip() or "no output")[:500]
        # Rejected options and similar start-up errors do not go away by themselves.
        raise ClaudeCodeError(f"Claude Code failed (exit {exit_code}): {detail}", UNAVAILABLE if exit_code else TEMPORARY)
    text = data.get("result") if isinstance(data.get("result"), str) else ""
    turns = data.get("num_turns")
    if data.get("is_error") or exit_code:
        status = data.get("api_error_status")
        message = f"Claude Code failed{f' ({status})' if status else ''}: {text.strip()[:500] or 'no details'}"
        if data.get("stop_reason") == "refusal":
            raise ClaudeCodeError(message, REFUSED)
        if data.get("terminal_reason") == "prompt_too_long" or "output token maximum" in text:
            raise ClaudeCodeError(message, TOO_LONG)
        if PLAN_LIMIT_RE.search(text) or "/login" in text:
            raise ClaudeCodeError(message, UNAVAILABLE)
        if isinstance(status, int) and 400 <= status < 500 and status not in (408, 429):
            raise ClaudeCodeError(message, UNAVAILABLE)
        raise ClaudeCodeError(message)
    if turns == 0:
        raise ClaudeCodeError("Claude Code treated the prompt as a command and did not ask the model", UNAVAILABLE)
    if isinstance(turns, int) and turns > 1:
        # After a cut-off answer the command asks for the rest and returns only the last part.
        raise ClaudeCodeError(f"Claude's answer was cut off at max_tokens={max_tokens}", TOO_LONG)
    if not text.strip():
        raise ClaudeCodeError("Claude Code returned an empty answer")
    raw_usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    prompt = sum(int(raw_usage.get(key) or 0) for key in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
    completion = int(raw_usage.get("output_tokens") or 0)
    return text, {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "prompt_tokens_details": {"cached_tokens": int(raw_usage.get("cache_read_input_tokens") or 0)},
    }


# Function: Send one request through the signed-in claude command.
def request(cfg: Any, messages: List[Dict[str, str]]) -> tuple[str, Dict[str, Any]]:
    system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
    prompt = "\n\n".join(m["content"] for m in messages if m["role"] != "system")
    system_file = ""
    try:
        # A fingerprint can exceed the length limit of one command argument, and
        # arguments are visible to other users of the machine.
        handle, system_file = tempfile.mkstemp(prefix="stylometric-", suffix=".txt")
        with os.fdopen(handle, "w", encoding="utf-8") as stream:
            stream.write(system)
        done = subprocess.run(
            command_line(cfg, system_file),
            input=prompt,
            capture_output=True,
            encoding="utf-8",
            errors="replace",
            timeout=cfg.timeout_seconds,
            env=child_environment(cfg),
            # Nothing in the user's folders is relevant to the request.
            cwd=os.path.abspath(os.sep),
        )
    except subprocess.TimeoutExpired:
        raise ClaudeCodeError(f"Claude Code gave no answer within timeout_seconds={cfg.timeout_seconds}", TIMED_OUT) from None
    except OSError as exc:
        raise ClaudeCodeError(f"Claude Code could not be started: {exc}", UNAVAILABLE) from None
    finally:
        if system_file:
            os.unlink(system_file)
    answer = parse_result(done.stdout, done.stderr, done.returncode, cfg.max_tokens)
    model_limits.learn_from_claude_code(cfg, json.loads(done.stdout))
    return answer
