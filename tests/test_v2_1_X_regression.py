import contextlib
import copy
import io
import json
import os
import re
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import fingerprint_mcp_client as mcp
import apply_fingerprint as af
import common
import claude_code_llm
import fingerprint_style as fs
import model_limits
import rewrite_checks as rc
import style_profile as sp


class TestV21XRegression(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        resources = self.root / "MCP-Rust/resources"
        resources.mkdir(parents=True)
        self.template = resources / "prompts.json"
        self.template.write_text("{}", encoding="utf-8")
        self.cache = self.root / "humanizer_rules.mcp.cache.json"
        self.config = {"base_url": "http://localhost:11434/v1", "model": "mock", "think": False}
        self.client = Mock()
        self.client.call.return_value = {"rules": [{"title": "Avoid repetition"}]}
        self.reference = Mock(wraps=af)
        self.reference.parse_humanizer_guidelines.return_value = [{"title": "Fallback rule"}]
        root_patch = patch.object(mcp, "ROOT", self.root)
        root_patch.start()
        self.addCleanup(root_patch.stop)
        status_patch = patch.object(mcp, "status")
        status_patch.start()
        self.addCleanup(status_patch.stop)

    def rules(self, raw="Example guidelines", config=None):
        return mcp.cached_guideline_rules(self.client, self.reference, raw, self.config if config is None else config, False)

    def test_successful_parse_is_cached_and_reused(self):
        first = self.rules()
        self.assertEqual(first[0]["source"], "llm")
        self.assertEqual(first, self.rules())
        self.client.call.assert_called_once()
        self.assertEqual(json.loads(self.cache.read_text())["source"], "llm")
        self.assertFalse(list(self.root.glob(".humanizer-mcp-*")))

    def test_cache_invalidated_by_guidelines(self):
        self.rules()
        self.rules("Changed guidelines")
        self.assertEqual(self.client.call.call_count, 2)

    def test_cache_invalidated_by_provider_settings(self):
        for key, value in [("model", "other"), ("base_url", "http://localhost:9999/v1"), ("think", True), ("max_tokens", 12000), ("max_prompt_tokens", 48000)]:
            with self.subTest(key=key):
                self.rules()
                before = self.client.call.call_count
                self.rules(config=dict(self.config, **{key: value}))
                self.assertEqual(self.client.call.call_count, before + 1)

    def test_cache_invalidated_by_prompt_template(self):
        self.rules()
        self.template.write_text("{\"changed\": true}", encoding="utf-8")
        self.rules()
        self.assertEqual(self.client.call.call_count, 2)

    def test_corrupt_cache_is_rebuilt(self):
        self.cache.write_text("invalid JSON", encoding="utf-8")
        self.assertEqual(self.rules()[0]["source"], "llm")
        self.assertEqual(json.loads(self.cache.read_text())["source"], "llm")

    def test_fallback_cache_expires_and_recovers(self):
        self.client.call.side_effect = RuntimeError("invalid guideline JSON")
        with patch.object(mcp.time, "time", return_value=1000):
            first = self.rules()
            self.assertEqual(first[0]["source"], "regex")
        with patch.object(mcp.time, "time", return_value=4599):
            self.assertEqual(first, self.rules())
            self.client.call.assert_called_once()
        self.client.call.side_effect = None
        with patch.object(mcp.time, "time", return_value=4600):
            self.assertEqual(self.rules()[0]["source"], "llm")
        self.assertEqual(self.client.call.call_count, 2)
        self.assertEqual(self.rules()[0]["source"], "llm")
        self.assertEqual(self.client.call.call_count, 2)

    def test_empty_llm_parse_uses_regex(self):
        self.client.call.return_value = {"rules": []}
        self.assertEqual(self.rules()[0]["source"], "regex")

    def test_key_order_restored_recursively(self):
        original = {"z": [{"b": 1, "a": 2}], "a": 3}
        result = mcp.restore_key_order({"a": 3, "z": [{"a": 2, "b": 1}], "extra": 4}, original)
        self.assertEqual(list(result), ["z", "a", "extra"])
        self.assertEqual(list(result["z"][0]), ["b", "a"])

    def test_cli_accepts_independent_spelling_and_prompt_budget(self):
        args = mcp.apply_parser().parse_args(["-f", "fingerprint.json", "-i", "input.md", "--local-spelling-llm", "canadian", "--local-spelling-rules", "british", "--max-prompt-tokens", "48000", "--no-style-retry", "--debug"])
        self.assertEqual(args.local_spelling_llm, "canadian")
        self.assertEqual(args.local_spelling_rules, "british")
        self.assertEqual(args.max_prompt_tokens, 48000)
        self.assertTrue(args.no_style_retry)
        self.assertTrue(args.debug)

    def test_rpc_rejects_wrong_response_id(self):
        client = mcp.MCPClient(None)
        client.send = Mock()
        client.responses.put({"id": 99, "result": {}})
        with self.assertRaisesRegex(RuntimeError, "response ID"):
            client.request("ping", {})

    def test_rpc_ignores_notifications(self):
        client = mcp.MCPClient(None)
        client.send = Mock()
        client.responses.put({"method": "notifications/progress", "params": {}})
        client.responses.put({"id": 1, "result": {"ok": True}})
        self.assertEqual(client.request("ping", {}), {"ok": True})

    def test_rpc_tool_error_is_reported(self):
        client = mcp.MCPClient(None)
        client.tools = {"apply": {}}
        client.request = Mock(return_value={"isError": True, "content": [{"text": "provider failure"}]})
        with self.assertRaisesRegex(RuntimeError, "provider failure"):
            client.call("apply", {})

    def test_cleanup_reaps_child_and_restores_signal_handlers(self):
        client = mcp.MCPClient(None)
        child = subprocess.Popen([sys.executable, "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, start_new_session=True)
        client.process = child
        self.addCleanup(lambda: child.kill() if child.poll() is None else None)
        handlers = {sig: signal.getsignal(sig) for sig in (signal.SIGINT, signal.SIGTERM)}
        client.close()
        self.assertIsNone(client.process)
        self.assertIsNotNone(child.poll())
        self.assertEqual(handlers, {sig: signal.getsignal(sig) for sig in handlers})
        client.close()


    def service(self, answer):
        """Start a stand-in for the installed service; `answer` writes the reply to a tool call."""
        seen = []

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                message = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                seen.append(message)
                results = {"initialize": {"serverInfo": {"name": "stylometric-mcp"}}, "tools/list": {"tools": [{"name": "apply"}]}}
                if message["method"] == "tools/call":
                    return answer(self, message)
                result = results.get(message["method"])
                body = b"" if result is None else json.dumps({"id": message["id"], "result": result}).encode()
                self.send_response(200 if body else 202)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_):
                pass

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return f"http://127.0.0.1:{server.server_port}/mcp", seen

    @staticmethod
    def stream(handler, *messages):
        handler.send_response(200)
        handler.send_header("Content-Type", "text/event-stream")
        handler.end_headers()
        for message in messages:
            data = message if isinstance(message, str) else "event: message\ndata: " + json.dumps(message)
            handler.wfile.write(data.encode() + b"\n\n")
            handler.wfile.flush()

    def test_running_service_is_used_and_reports_progress(self):
        def answer(handler, message):
            token = message["params"]["_meta"]["progressToken"]
            self.stream(
                handler, ": still working",
                {"method": "notifications/progress", "params": {"progressToken": token, "message": "Rewriting chunk 1 of 1"}},
                {"id": message["id"], "result": {"structuredContent": {"final_markdown": "Done — “fine”."}}},
            )

        url, seen = self.service(answer)
        with patch.object(mcp.subprocess, "Popen") as private, patch.object(mcp, "status") as status:
            with mcp.MCPClient(None, url=url) as client:
                for _ in range(2):  # Nothing of the first call is left over for the second.
                    self.assertEqual(client.call("apply", {"markdown": "é"}), {"final_markdown": "Done — “fine”."})
        private.assert_not_called()
        said = [call.args[0] for call in status.call_args_list]
        self.assertIn("Rewriting chunk 1 of 1...", said)
        self.assertFalse(any("Disconnected" in line for line in said), said)
        self.assertEqual([message["method"] for message in seen if "id" in message], ["initialize", "tools/list", "tools/call", "tools/call"])

    def test_private_server_replaces_a_service_that_cannot_be_used(self):
        silent = mcp.socket.create_server(("127.0.0.1", 0))  # Accepts connections, but never answers.
        self.addCleanup(silent.close)
        unused = mcp.socket.create_server(("127.0.0.1", 0))
        absent = unused.getsockname()[1]
        unused.close()

        class Other(BaseHTTPRequestHandler):
            def do_POST(self):
                self.rfile.read(int(self.headers["Content-Length"]))
                self.send_response(200)
                self.end_headers()
                self.wfile.write(b"<html>")

            def log_message(self, *_):
                pass

        other = ThreadingHTTPServer(("127.0.0.1", 0), Other)
        threading.Thread(target=other.serve_forever, daemon=True).start()
        self.addCleanup(other.server_close)
        self.addCleanup(other.shutdown)
        for url, reason in [
            (f"http://127.0.0.1:{absent}/mcp", "refused"),
            (f"http://127.0.0.1:{silent.getsockname()[1]}/mcp", "no answer within 0.5 seconds"),
            (f"http://127.0.0.1:{other.server_port}/mcp", "not an MCP server"),
            ("https://127.0.0.1/mcp", "must start with http://"),
        ]:
            with self.subTest(reason=reason), patch.object(mcp, "SERVICE_TIMEOUT", 0.5), patch.object(mcp, "status") as status:
                client = mcp.MCPClient(None, url=url)
                started = time.monotonic()
                self.assertFalse(client.join())
                self.assertLess(time.monotonic() - started, 3)
                self.assertIsNone(client.address)
                self.assertTrue(client.responses.empty())
                self.assertIn(reason, status.call_args.args[0])

    def test_failed_call_to_the_service_is_not_repeated(self):
        url, seen = self.service(lambda handler, message: self.stream(handler, ": still working"))
        with patch.object(mcp, "status"), patch.object(mcp.subprocess, "Popen") as private:
            with self.assertRaisesRegex(RuntimeError, "without an answer"), mcp.MCPClient(None, url=url) as client:
                client.call("apply", {})
        private.assert_not_called()
        self.assertEqual(sum(message["method"] == "tools/call" for message in seen), 1)

    def test_interrupt_ends_the_connection_to_the_service(self):
        gone = threading.Event()

        def answer(handler, message):
            self.stream(handler, ": still working")
            if handler.connection.recv(1) == b"":
                gone.set()

        url, _ = self.service(answer)
        with patch.object(mcp, "status") as status, self.assertRaises(TimeoutError):
            with mcp.MCPClient(None, url=url) as client:
                client.timeout = 0.5
                client.call("apply", {})
        self.assertTrue(gone.wait(5))
        self.assertIn("Disconnected", status.call_args.args[0])

    def test_only_runs_with_the_usual_settings_use_the_service(self):
        usual = mcp.ROOT / mcp.LLM_CONFIG_FILENAME
        with patch.object(mcp, "status"):
            with patch.dict(os.environ, {"STYLO_MCP_URL": "http://127.0.0.1:1/mcp"}):
                self.assertEqual(mcp.running_server(usual), "http://127.0.0.1:1/mcp")
                self.assertIsNone(mcp.running_server(usual, "--roster"))
                self.assertIsNone(mcp.running_server(Path("/elsewhere/config.llm.json")))
            for unset in ({"STYLO_MCP_URL": ""}, {}):
                with patch.dict(os.environ, unset):
                    if not unset:
                        os.environ.pop("STYLO_MCP_URL", None)
                    self.assertIsNone(mcp.running_server(usual))

    def test_provenance_excludes_connection_secrets(self):
        cfg = af.LLMConfig("secret-key", "private-endpoint", "roster-model", 12000, 0.4, 120, {"Authorization": "secret-header"}, 48000, 2, 1.0, 5.0)
        record = af.llm_provenance_parameters(cfg)
        self.assertEqual(record["model"], "roster-model")
        self.assertEqual(record["temperature"], 0.4)
        self.assertEqual(record["max_tokens"], 12000)
        self.assertEqual(record["max_prompt_tokens"], 48000)
        self.assertEqual(record["timeout_seconds"], 120)
        self.assertEqual(record["max_retries"], 2)
        self.assertIsNone(record["think"])
        self.assertNotIn("secret", json.dumps(record))
        self.assertNotIn("private-endpoint", json.dumps(record))

    def test_provenance_schema_matches_python_parameters(self):
        schema = json.loads((ROOT / "deviations.schema.json").read_text())
        call_schema = schema["$defs"]["LLMProvenance"]["properties"]["calls"]["items"]
        cfg = af.LLMConfig("secret", "endpoint", "mock", 500, 0.2, 30, {}, 6000, 0, 1.0, 5.0)
        record = af.llm_provenance_parameters(cfg)
        record.update(chunk_index=1, recovery_depth=0, purpose="rewrite", status="response_received")
        # "provider" is optional so that reports written before it existed stay valid.
        self.assertEqual(set(record), {*call_schema["required"], "provider"})
        self.assertIn(record["provider"], call_schema["properties"]["provider"]["enum"])
        self.assertFalse(call_schema["additionalProperties"])

FAKE_CLAUDE = """#!{python}
import json, os, sys, time
here = os.path.dirname(os.path.abspath(__file__))
plan = json.load(open(os.path.join(here, "plan.json")))
log = os.path.join(here, "calls.jsonl")
number = sum(1 for _ in open(log)) if os.path.exists(log) else 0
system = sys.argv[sys.argv.index("--system-prompt-file") + 1]
record = dict(args=sys.argv[1:], stdin=sys.stdin.read(), env=dict(os.environ), cwd=os.getcwd(), system=open(system).read(), mode=os.stat(system).st_mode & 0o777)
open(log, "a").write(json.dumps(record) + "\\n")
step = plan[min(number, len(plan) - 1)]
time.sleep(step.get("sleep", 0))
if "raw" in step:
    print(step["raw"])
else:
    print(json.dumps(dict(dict(is_error=False, num_turns=1, result="ok", usage={{}}), **step["result"])))
sys.stderr.write(step.get("stderr", ""))
sys.exit(step.get("exit", 0))
"""


@unittest.skipIf(os.name == "nt", "the stand-in command is a POSIX script")
class TestClaudeCodeProvider(unittest.TestCase):
    """The claude command as a model provider, with a stand-in for the command."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.command = self.root / "claude"
        self.command.write_text(FAKE_CLAUDE.format(python=sys.executable))
        self.command.chmod(0o755)

    def answer(self, *steps):
        (self.root / "plan.json").write_text(json.dumps(steps))
        (self.root / "calls.jsonl").unlink(missing_ok=True)

    def calls(self):
        log = self.root / "calls.jsonl"
        return [json.loads(line) for line in log.read_text().splitlines()] if log.exists() else []

    def config(self, module=af, **changes):
        data = {
            "provider": "claude_code", "claude_command": str(self.command), "model": "claude-test",
            "max_tokens": 700, "timeout_seconds": 20, "max_retries": 2,
            "backoff_base_seconds": 0, "backoff_max_seconds": 0, **changes,
        }
        path = self.root / "config.json"
        path.write_text(json.dumps(data))
        return module.load_config(path)

    MESSAGES = [{"role": "system", "content": "System text"}, {"role": "user", "content": "/tmp @notes.txt é"}]

    def test_request_uses_the_login_and_nothing_from_the_machine(self):
        self.answer({"result": {"result": "Réponse", "usage": {
            "input_tokens": 3, "cache_read_input_tokens": 4, "cache_creation_input_tokens": 5, "output_tokens": 6}}})
        outside = {
            "ANTHROPIC_API_KEY": "k", "ANTHROPIC_AUTH_TOKEN": "t", "ANTHROPIC_BASE_URL": "u",
            "CLAUDE_CODE_USE_BEDROCK": "1", "CLAUDE_CODE_EFFORT_LEVEL": "max",
        }
        for module in (af, fs):
            with self.subTest(module.__name__), patch.dict(os.environ, outside):
                self.answer(*json.loads((self.root / "plan.json").read_text()))
                text, usage = module.chat_completions(self.config(module, reasoning_effort="high"), self.MESSAGES)
                self.assertEqual(text, "Réponse")
                self.assertEqual(usage, {
                    "prompt_tokens": 12, "completion_tokens": 6, "total_tokens": 18,
                    "prompt_tokens_details": {"cached_tokens": 4},
                })
                (call,) = self.calls()
                self.assertEqual(call["stdin"], self.MESSAGES[1]["content"])
                options = dict(zip(call["args"], call["args"][1:]))
                self.assertEqual((call["system"], call["mode"]), ("System text", 0o600))
                self.assertFalse(os.path.exists(options["--system-prompt-file"]))
                self.assertEqual(options["--model"], "claude-test")
                self.assertEqual(options["--effort"], "high")
                self.assertEqual(options["--tools"], "")
                self.assertEqual(options["--setting-sources"], "")
                self.assertIn("--strict-mcp-config", call["args"])
                self.assertFalse(set(outside) & set(call["env"]))
                self.assertEqual(call["env"]["CLAUDE_CODE_DISABLE_ATTACHMENTS"], "1")
                self.assertEqual(call["env"]["CLAUDE_CODE_MAX_OUTPUT_TOKENS"], "700")
                self.assertEqual(call["env"]["CLAUDE_CODE_MAX_RETRIES"], "0")
                self.assertEqual(call["cwd"], os.path.abspath(os.sep))

    def test_thinking_switched_off_uses_the_lowest_effort(self):
        self.answer({"result": {}})
        af.chat_completions(self.config(think=False, reasoning_effort="xhigh"), self.MESSAGES)
        (call,) = self.calls()
        self.assertEqual(dict(zip(call["args"], call["args"][1:]))["--effort"], "low")
        self.assertEqual(call["env"]["MAX_THINKING_TOKENS"], "0")

    def test_only_temporary_failures_are_repeated(self):
        failed = lambda text, **more: {"exit": 1, "result": {"is_error": True, "result": text, **more}}
        cases = [
            (failed("API Error: 529 Overloaded", api_error_status=529), 3, claude_code_llm.TEMPORARY),
            (failed("API Error: Request rejected (429)", api_error_status=429), 3, claude_code_llm.TEMPORARY),
            ({"raw": ""}, 3, claude_code_llm.TEMPORARY),
            ({"result": {"result": " "}}, 3, claude_code_llm.TEMPORARY),
            (failed("You've hit your session limit · resets 3:45pm", api_error_status=429), 1, claude_code_llm.UNAVAILABLE),
            (failed("Not logged in · Please run /login"), 1, claude_code_llm.UNAVAILABLE),
            (failed("There's an issue with the selected model", api_error_status=404), 1, claude_code_llm.UNAVAILABLE),
            ({"raw": "", "stderr": "error: unknown option", "exit": 1}, 1, claude_code_llm.UNAVAILABLE),
            ({"result": {"num_turns": 0, "result": "/x isn't available"}}, 1, claude_code_llm.UNAVAILABLE),
            # Exit code 0, but only the last part of an answer that was cut off.
            ({"result": {"num_turns": 2, "result": "second half"}}, 1, claude_code_llm.TOO_LONG),
            (failed("Claude's response exceeded the 700 output token maximum."), 1, claude_code_llm.TOO_LONG),
            (failed("Prompt is too long", api_error_status=400, terminal_reason="prompt_too_long"), 1, claude_code_llm.TOO_LONG),
            (failed("can't help with this", stop_reason="refusal"), 1, claude_code_llm.REFUSED),
        ]
        for step, attempts, kind in cases:
            for module in (af, fs):
                with self.subTest(step=step, module=module.__name__):
                    self.answer(step)
                    with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                        with self.assertRaises(RuntimeError) as caught:
                            module.chat_completions(self.config(module), self.MESSAGES)
                    self.assertEqual(len(self.calls()), attempts)
                    self.assertEqual(getattr(caught.exception, "kind", claude_code_llm.TEMPORARY), kind)

    def test_recovers_after_a_temporary_failure(self):
        self.answer({"exit": 1, "result": {"is_error": True, "result": "x", "api_error_status": 500}}, {"result": {"result": "fine"}})
        with contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(af.chat_completions(self.config(), self.MESSAGES)[0], "fine")

    def test_slow_command_is_stopped(self):
        self.answer({"sleep": 30, "result": {}})
        started = time.monotonic()
        with self.assertRaisesRegex(RuntimeError, "timeout_seconds=1"):
            af.chat_completions(self.config(timeout_seconds=1, max_retries=0), self.MESSAGES)
        self.assertLess(time.monotonic() - started, 10)

    def test_missing_command_is_explained(self):
        with self.assertRaisesRegex(RuntimeError, "Install Claude Code or set claude_command") as caught:
            af.chat_completions(self.config(claude_command="/nowhere/claude"), self.MESSAGES)
        self.assertEqual(caught.exception.kind, claude_code_llm.UNAVAILABLE)

    def test_settings_that_would_be_ignored_are_rejected(self):
        for changes, message in (
            ({"provider": "claude"}, "unknown provider"),
            ({"reasoning_effort": "none"}, "reasoning_effort"),
            ({"claude_command": "bin/claude"}, "claude_command"),
            ({"provider": "openai_compatible"}, "base_url is missing"),
        ):
            for module in (af, fs):
                with self.subTest(changes=changes, module=module.__name__), self.assertRaisesRegex(ValueError, message):
                    self.config(module, **changes)

    def test_roster_entries_choose_their_own_provider(self):
        roster = self.root / "roster.json"
        roster.write_text(json.dumps([
            "claude-other",
            {"model": "local", "base_url": "http://localhost:1/v1", "api_key": "x"},
        ]))
        plan, http = af.load_llm_roster(roster, self.config())
        self.assertEqual((plan.provider, plan.claude_command), ("claude_code", str(self.command)))
        self.assertEqual((http.provider, http.base_url), ("openai_compatible", "http://localhost:1/v1"))
        self.assertEqual(claude_code_llm.connection_label(plan), "Claude Code login")
        roster.write_text(json.dumps([{"provider": "claude_code", "model": "claude-other"}]))
        base = af.LLMConfig("key", "http://localhost:1/v1", "m", 1, 0.2, 1, {}, 1, 0, 0.0, 0.0)
        self.assertEqual(af.load_llm_roster(roster, base)[0].provider, "claude_code")

    def test_provenance_records_the_provider_and_no_temperature(self):
        record = af.llm_provenance_parameters(self.config())
        self.assertEqual((record["provider"], record["temperature"]), ("claude_code", None))
        self.assertNotIn(str(self.root), json.dumps(record))

    def test_system_prompt_is_the_same_for_every_chunk(self):
        prompts = json.loads((ROOT / "prompts.json").read_text())
        rules = [{"title": "Avoid filler"}]
        def build(text, target, cfg):
            fingerprint = {"lexicon": {"avoid_words": ["utilise"]}, "targets": {"length": target}}
            return [m["content"] for m in af.build_apply_prompt(fingerprint, text, {}, cfg, prompts, None, rules)]
        (first, one), (second, two) = build("One.", 11, self.config()), build("Two.", 22, self.config())
        self.assertEqual(first, second)
        self.assertTrue("utilise" in first and "Avoid filler" in first)
        self.assertEqual(json.loads(one)["style_fingerprint_json"], {"targets": {"length": 11}})
        self.assertEqual(json.loads(two)["style_fingerprint_json"], {"targets": {"length": 22}})
        # Other providers still get everything in one message.
        http = af.LLMConfig("", "http://localhost:1/v1", "m", 1, 0.2, 1, {}, 1, 0, 0.0, 0.0)
        system, user = build("One.", 11, http)
        self.assertNotIn("utilise", system)
        self.assertTrue("utilise" in user and "Avoid filler" in user)

    def rewrite(self, *steps):
        """Run the whole tool on a document of two chunks."""
        self.answer(*steps)
        self.config(max_retries=1)
        (self.root / "fp.json").write_text("{}")
        (self.root / "in.md").write_text("First paragraph here.\n\nSecond paragraph here.\n")
        tunables = json.loads((ROOT / "config.tunables.json").read_text())
        tunables["chunking"].update(recovery_split_min_chars=10000)
        tunables["perplexity_profiles"]["default"]["chunking"]["min_chunks_when_perturbing"] = 2
        (self.root / "tunables.json").write_text(json.dumps(tunables))
        return subprocess.run(
            [sys.executable, str(ROOT / "apply_fingerprint.py"), "-c", "config.json", "-f", "fp.json", "-i", "in.md",
             "-o", "out.md", "--tunables", "tunables.json", "--no-humanizer-guidelines", "--no-style-retry", "--non-fiction"],
            cwd=self.root, capture_output=True, text=True, timeout=60,
        )

    LIMIT = {"exit": 1, "result": {"is_error": True, "result": "You've hit your session limit · resets 3pm", "api_error_status": 429}}

    def test_usage_limit_before_the_first_rewrite_stops_the_run(self):
        done = self.rewrite(self.LIMIT)
        self.assertEqual(done.returncode, 3, done.stdout + done.stderr)
        self.assertIn("hit your session limit", done.stdout + done.stderr)
        self.assertFalse((self.root / "out.md").exists())
        self.assertEqual(len(self.calls()), 1)

    def test_usage_limit_later_keeps_what_is_already_rewritten(self):
        good = {"result": {"result": json.dumps({"final_markdown": "First passage here.", "deviations": []})}}
        done = self.rewrite(good, self.LIMIT)
        self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
        self.assertEqual((self.root / "out.md").read_text().strip(), "First passage here.\n\nSecond paragraph here.")
        report = (self.root / "out.md.deviations.json").read_text()
        self.assertIn("chunk_rewrite_failed_preserved", report)
        self.assertIn("hit your session limit", report)


    def test_a_timeout_is_repeated_only_once(self):
        self.answer({"sleep": 30, "result": {}})
        for module in (af, fs):
            (self.root / "calls.jsonl").unlink(missing_ok=True)
            with self.subTest(module.__name__), contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaisesRegex(RuntimeError, "after 2 attempts"):
                    module.chat_completions(self.config(module, timeout_seconds=1, max_retries=5), self.MESSAGES)
                self.assertEqual(len(self.calls()), 2)

    def test_limits_come_with_an_answer(self):
        self.answer({"result": {"modelUsage": {
            "claude-small": {"outputTokens": 5, "contextWindow": 200000, "maxOutputTokens": 8000},
            "claude-test": {"outputTokens": 90, "contextWindow": 1000000, "maxOutputTokens": 128000}}}})
        cfg = self.config(max_tokens="auto")
        with patch.dict(model_limits._known, clear=True):
            # A text that fits the least limits is not worth a question.
            least = model_limits.resolve(cfg, 5000)
            self.assertEqual((least.max_prompt_tokens, least.max_tokens, len(self.calls())), (168000, 32000, 0))
            for _ in range(2):
                exact = model_limits.resolve(cfg, 50000)
                self.assertEqual((exact.max_prompt_tokens, exact.max_tokens, len(self.calls())), (872000, 128000, 1))


class TestModelLimits(unittest.TestCase):
    """How much is rewritten in one go; MCP-Rust/src/limits.rs has the same cases."""

    def setUp(self):
        known = patch.dict(model_limits._known, clear=True)
        known.start()
        self.addCleanup(known.stop)

    @staticmethod
    def config(**changes):
        settings = {"max_tokens": 9000, "max_prompt_tokens": 9000, "auto_prompt": True, "base_url": "http://localhost/v1", **changes}
        return af.LLMConfig(api_key="test-key", model="m", temperature=0.2, timeout_seconds=600, extra_headers={},
                            max_retries=0, backoff_base_seconds=0, backoff_max_seconds=0, **settings)

    def test_reads_the_limits_that_servers_add_to_the_model_list(self):
        for entry, expected in [
            ({"meta": {"n_ctx": 32768, "n_ctx_train": 262144}}, (32768, None)),
            ({"max_model_len": 40960}, (40960, None)),
            ({"context_length": 200000, "top_provider": {"context_length": 131072, "max_completion_tokens": 8192}}, (131072, 8192)),
            ({"context_length": 65536, "top_provider": {"context_length": None, "max_completion_tokens": None}}, (65536, None)),
            ({"max_input_tokens": 1000000, "max_tokens": 128000}, (1000000, 128000)),
            ({"meta": {"n_ctx_train": 262144}}, None),  # not the running context
            ({"meta": None}, None),
        ]:
            with self.subTest(entry=entry):
                listing = {"data": [{"id": "m", **entry}, {"id": "other", "max_model_len": 1}]}
                self.assertEqual(model_limits._from_model_list(listing, "m"), expected)
        self.assertEqual(model_limits._from_model_list({"data": [{"id": "file.gguf", "max_model_len": 9}]}, "any"), (9, None))
        for unusable in ({"data": [{"id": "a"}, {"id": "b"}]}, {"error": "no"}, [], None):
            self.assertIsNone(model_limits._from_model_list(unusable, "any"))

    def test_only_automatic_settings_grow(self):
        for auto_prompt, auto_output, limits, expected in [
            (True, True, (1_000_000, 128_000), (872_000, 128_000)),
            (True, False, (1_000_000, 128_000), (980_000, 20_000)),
            (False, True, (1_000_000, 128_000), (80_000, 128_000)),
            (False, True, (32_768, None), (32_768, 16_384)),
            (True, False, (32_768, None), (16_384, 20_000)),
            (True, True, (None, None), (20_000, 20_000)),
        ]:
            with self.subTest(auto_prompt=auto_prompt, auto_output=auto_output, limits=limits):
                cfg = self.config(max_prompt_tokens=80_000, max_tokens=20_000, auto_prompt=auto_prompt, auto_output=auto_output)
                model_limits.apply_limits(cfg, model_limits.Limits(*limits))
                self.assertEqual((cfg.max_prompt_tokens, cfg.max_tokens), expected)

    def test_asks_a_server_once_for_the_limits_of_its_model(self):
        plain = {"data": [{"id": "m"}]}
        for pages, context, asked in [
            ({"/v1/models": {"data": [{"id": "m", "max_model_len": 40000}]}}, 40000, 1),
            ({"/v1/models": plain, "/props": {"default_generation_settings": {"n_ctx": 50000}}}, 50000, 2),
            ({"/v1/models": plain, "/api/ps": {"models": [{"name": "other", "context_length": 1}, {"name": "m:latest", "context_length": 60000}]}}, 60000, 3),
            # Such a server is asked again next time, because it may still load the model.
            ({"/v1/models": plain}, None, 6),
        ]:
            log = []

            class Handler(BaseHTTPRequestHandler):
                def do_GET(self):
                    log.append((self.path, self.headers["Authorization"]))
                    body = json.dumps(pages.get(self.path)).encode()
                    self.send_response(200 if self.path in pages else 404)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

                def log_message(self, *_args):
                    pass

            server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
            threading.Thread(target=server.serve_forever, daemon=True).start()
            try:
                cfg = self.config(base_url=f"http://127.0.0.1:{server.server_port}/v1")
                for _ in range(2):
                    resolved = model_limits.resolve(cfg, 100)
                    self.assertEqual((resolved.context, resolved.max_tokens), (context, 9000))
                    self.assertEqual(resolved.max_prompt_tokens, context - 9000 if context else 9000)
                self.assertEqual(len(log), asked, log)
                self.assertEqual({key for _, key in log}, {"Bearer test-key"})
                self.assertIsNone(cfg.context)
                # Numbers in the settings need no question.
                numbers = self.config(auto_prompt=False)
                self.assertIs(model_limits.resolve(numbers, 100), numbers)
            finally:
                server.shutdown()
                server.server_close()

    def test_settings_accept_a_number_or_auto(self):
        def read(data, base=None):
            found = model_limits.limit_settings(data, base)
            return found["max_prompt_tokens"], found["auto_prompt"], found["max_tokens"], found["auto_output"]

        self.assertEqual(read({"max_tokens": 700}), (700, True, 700, False))
        self.assertEqual(read({"max_tokens": 700, "max_prompt_tokens": 900}), (900, False, 700, False))
        self.assertEqual(read({"max_tokens": " Auto ", "max_prompt_tokens": "auto"}), (6000, True, 6000, True))
        base = self.config(max_tokens=500, max_prompt_tokens=800, auto_prompt=False, auto_output=False)
        self.assertEqual(read({}, base), (800, False, 500, False))
        self.assertEqual(read({"max_tokens": "auto"}, base), (800, False, 500, True))
        self.assertEqual(read({"max_prompt_tokens": "auto"}, base), (500, True, 500, False))
        with self.assertRaisesRegex(ValueError, 'max_tokens must be a number or "auto"'):
            read({"max_tokens": "large"})

    def test_the_tightest_limit_decides_how_much_is_rewritten_in_one_go(self):
        cfg = self.config(max_prompt_tokens=200_000, max_tokens=128_000)
        budget = lambda speed=1000, **changes: model_limits.source_budget([self.with_values(cfg, **changes)], 10_000, speed)
        self.assertEqual(budget(), 64_000)
        self.assertEqual(budget(max_tokens=6000), 3000)
        self.assertEqual(budget(max_prompt_tokens=40_000), 30_000)
        self.assertEqual(budget(context=40_000), 10_000)
        self.assertEqual(budget(speed=25), 15_000)
        self.assertEqual(budget(speed=25, timeout_seconds=1), 1000)
        self.assertEqual(model_limits.source_budget([cfg, self.with_values(cfg, max_tokens=6000)], 10_000, 1000), 3000)
        self.assertEqual(model_limits.answer_limit(self.with_values(cfg, context=150_000), 100_000), 40_000)

    @staticmethod
    def with_values(cfg, **changes):
        cfg = copy.copy(cfg)
        for name, value in changes.items():
            setattr(cfg, name, value)
        return cfg


class TestProtectedRegions(unittest.TestCase):
    """Regions the model must not edit are hidden from it and restored exactly."""

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    @staticmethod
    def mask(text):
        return af.mask_markup_regions(text)

    def assert_round_trip(self, text):
        masked, maps = self.mask(text)
        self.assertEqual(af.restore_masked_regions(masked, maps), text)
        return masked

    def test_verbatim_html_elements_are_masked_whole(self):
        for source in (
            "<table>\n<tr><td>cell text</td></tr>\n\n</table>",
            "<pre class='x'>cell text</pre>",
            "<blockquote>cell text</blockquote>",
            "<TABLE><td>cell text</td></table >",
        ):
            with self.subTest(source=source):
                masked = self.assert_round_trip(f"Before.\n\n{source}\n\nAfter.")
                self.assertEqual(masked, "Before.\n\n[[HTML_BLOCK_0]]\n\nAfter.")

    def test_prose_inside_layout_elements_stays_rewritable(self):
        masked = self.assert_round_trip("<div align='center'>\n\nSome prose.\n\n</div>")
        self.assertIn("Some prose.", masked)
        self.assertNotIn("<div", masked)

    def test_dollar_and_environment_math_is_masked(self):
        masked = self.assert_round_trip(
            "Let $a_1$ and $$x^2$$.\n\n\\begin{align}\\begin{split}q\\end{split}\n\nr\\end{align}\n\nDone \\(y\\)."
        )
        for fragment in ("a_1", "x^2", "begin", "split", "r\\end", "y"):
            self.assertNotIn(fragment, masked)
        self.assertIn("Done", masked)

    def test_formulas_between_single_dollar_lines_are_masked(self):
        # The lone "=" would otherwise make the line above it a heading.
        formula = "$\nN_{\\rm useful}\n=\nN_{\\rm stable}.\n$"
        masked = self.assert_round_trip(f"Define\n\n{formula}\n\nwhere all is known.\n\n- Item\n\n  $\n  x\n  $")
        self.assertEqual(masked, "Define\n\n[[DISPLAY_MATH_0]]\n\nwhere all is known.\n\n- Item\n\n  [[DISPLAY_MATH_1]]")
        self.assertIn("sign.\n\nAnother", self.assert_round_trip("Lone\n$\nsign.\n\nAnother\n$\nsign."))

    def test_unfavorable_follows_the_locale(self):
        rules = af.load_local_spelling_rules()
        self.assertEqual(af.enforce_local_spelling("unfavorable odds", "british", rules)[0], "unfavourable odds")
        self.assertEqual(af.enforce_local_spelling("unfavourably", "us", rules)[0], "unfavorably")

    def test_retry_feedback_leaves_the_narrator_and_dialogue_alone(self):
        author = "The committee considered the proposal at length. They accepted it, and he left the room with them."
        story = '"I saw you," I said to my friend. "You saw me?" I nodded, and I told you so.'
        fingerprint = {"measurements": af.compute_measurements(author)}
        compliance = {
            "score": 0.3,
            "deltas": [
                {"metric": "stance.first_person_rate", "diff": 9.0},
                {"metric": "punctuation.quotes_double", "diff": 8.0},
                {"metric": "punctuation.commas", "diff": 1.0},
            ],
            "output_measurements": af.compute_measurements(story),
        }
        first, quotes, commas = "stance.first_person_rate", "punctuation.quotes_double", "punctuation.commas"
        for mode, person, expected in (
            ("fiction", None, [commas]),
            ("fiction", "third", [first, commas]),
            ("non-fiction", None, [first, quotes, commas]),
        ):
            with self.subTest(mode=mode, person=person), patch.object(af, "QUOTE_MODE", mode):
                feedback = af.build_style_retry_feedback(
                    fingerprint, story, compliance, 0.75, overruled=af.content_bound_metrics(person)
                )
                self.assertEqual([c["metric"] for c in feedback["top_failed_constraints"]], expected)
                self.assertEqual([d["metric"] for d in feedback["deltas"]], expected)

    def test_front_matter_is_kept_apart(self):
        body = "# Title\n\nText.\n"
        for head in ("---\ntitle: a report\nversion: 3.2\n---\n\n", "+++\ntitle = 'x'\n+++\n", "---\na: 1\n...\n"):
            with self.subTest(head=head):
                self.assertEqual(af.split_front_matter(head + body), (head, body))
        for source in ("---\n\nProse: after a break.\n\n---\n", "---\nProse only\n---\n", "---\nopen: 1\n", "Text\n---\n", ""):
            with self.subTest(source=source):
                self.assertEqual(af.split_front_matter(source), ("", source))

    def test_currency_and_shell_code_are_not_math(self):
        for source in (
            "It costs $5 today and $10 tomorrow, or $20-$30 later.",
            "He paid $5.\n\nShe paid with a 20$ note.",
            "An escaped \\$x\\$ is text.",
            "```bash\necho \"$A/$B\"\n```\n",
        ):
            with self.subTest(source=source):
                masked, mapping = af.mask_math_notation(source)
                self.assertEqual((masked, mapping), (source, {}))

    def test_masks_do_not_pair_across_code_fences(self):
        source = "```html\n<table>\nif a <b\n```\n\nRewrite me.\n\n<table><td>x</td></table>\n\n> 1"
        self.assertIn("Rewrite me.", self.assert_round_trip(source))

    def test_nested_regions_leave_no_placeholders_behind(self):
        for source in (
            "Use `<b>`, `&nbsp;`, `\\(x\\)` and `$HOME/$USER` here.",
            "<!-- <table><td>a</td></table> -->",
            "Math $a <b> c &lt; d$ here.",
            "<table><td>`x` $y$ &amp;</td></table>",
        ):
            with self.subTest(source=source):
                self.assertNotIn("<", self.assert_round_trip(source).replace("[[", ""))

    def test_reference_section_restores_nested_quotation(self):
        source = "Text.\n\n## References\n\n<blockquote>Quoted</blockquote>\n"
        masked, mapping = af.mask_non_voice_blocks(source)
        self.assertEqual(af.restore_placeholders(masked, mapping), source.rstrip("\n"))

    def test_local_spelling_leaves_code_blocks_alone(self):
        rules = json.loads((ROOT / "config.local_spelling_rules.json").read_text(encoding="utf-8"))
        code = "```css\ncolor: red;\n```"
        for source in (f"The color.\n\n{code}\n\nMore color.", f"The color.\n\n- {code}\n\nMore color."):
            with self.subTest(source=source):
                result, count = af.enforce_local_spelling_guarded(source, "canadian", rules)
                self.assertEqual(result, source.replace("The color", "The colour").replace("More color", "More colour"))
                self.assertEqual(count, 2)

    def test_apply_returns_protected_regions_unchanged(self):
        bodies = {
            "ordinary": (
                "# River Walk\n\nUse `<b>`, `&nbsp;` or `$HOME/$USER` for $5 and $10.\n\n"
                "<table>\n<tr><td>gray color</td></tr>\n</table>\n\nThe value $a_1$ is small.\n\n"
                "\\begin{align}\ncolor = 1\n\\end{align}\n\n"
                "```css\ncolor: red; /* “a” — b */\n```\n\nNobody spoke about the river.\n"
            ),
            "fully protected": "# Notes\n\nEverything here counts as notes.\n",
        }

        def echo(_cfg, messages):
            text = json.loads(messages[-1]["content"])["input_markdown"]
            return json.dumps({"final_markdown": text, "deviations": [], "self_check": {"notes": []}}), {}

        for name, body in bodies.items():
            with self.subTest(document=name):
                source, output = self.root / "in.md", self.root / "out.md"
                source.write_text(body, encoding="utf-8")
                config, fingerprint = self.root / "config.json", self.root / "fp.json"
                config.write_text(json.dumps({"base_url": "http://localhost/v1", "model": "mock", "api_key": "test"}))
                fingerprint.write_text(json.dumps({"schema_version": "1.0", "profile_id": "p"}))
                argv = ["apply_fingerprint.py", "-c", str(config), "-f", str(fingerprint), "-i", str(source),
                        "-o", str(output), "--non-fiction", "--no-humanizer-guidelines", "--no-style-retry"]
                with patch.object(sys, "argv", argv), patch.object(af, "chat_completions", echo), \
                        contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    self.assertEqual(af.main(), 0)
                self.assertEqual(output.read_text(encoding="utf-8").rstrip("\n"), body.rstrip("\n"))


class TestChunkLayout(unittest.TestCase):
    """Cutting a document into chunks and rejoining them must not change its layout."""

    LONG = "This sentence is rather ordinary and says very little. " * 60

    @staticmethod
    def chunk(source, budget=200, split_on="sentence"):
        return af.chunk_markdown(source, lambda md, *_: [], 100000, max_input_tokens_override=budget, split_on=split_on)

    def test_chunks_rejoin_to_the_same_document(self):
        long = self.LONG.strip()
        items = "\n".join(f"- Outer item {i}\n    - Inner item {i}\n        1. Deep item {i}" for i in range(60))
        sources = {
            "short nested list": "- Outer item\n    - Inner item\n- Last item",
            "long nested list": f"Intro.\n\n{items}\n\nLast words.",
            "tab indentation": "\n".join(f"- Outer {i}\n\t- Inner {i}" for i in range(80)),
            "paragraph in an item": f"- Item one\n\n    More about it.\n\n    {long}\n\n- Item two",
            "long item": f"- top\n  - {long}\n    continued\n  - {long}",
            "long paragraph": f"{long}\n\n{long}",
            "wrapped lines": "The river was wide\nand nobody spoke.\n" * 80 + "End.",
            "table": "| a | b |\n|---|---|\n" + "\n".join(f"| Row {i}. Next | {i} |" for i in range(200)),
            "code in an item": "- Run this:\n\n    ```py\n    a = 1\n\n    b = 2\n    ```\n\n- Then stop." + f"\n\n{long}",
            "code after text": f"{long}\n```\nx\n```\n{long}",
            "extra blank lines": f"One.\n\n\n\n{long}\n \nTwo.",
            "one long sentence": "word " * 900 + "end",
        }
        for name, source in sources.items():
            for split_on in ("paragraph", "sentence", "word"):
                with self.subTest(document=name, split_on=split_on):
                    chunks = self.chunk(source, split_on=split_on)
                    self.assertEqual("".join(chunks), source)
                    self.assertTrue(all(chunk.strip() for chunk in chunks))
                    self.assertTrue(all(len(chunk) <= 800 for chunk in chunks))

    def test_list_number_stays_with_its_item(self):
        chunks = self.chunk("\n".join(f"{i}. {self.LONG.strip()}" for i in range(1, 4)))
        self.assertFalse([chunk for chunk in chunks if re.search(r"(?m)^\s*\d+\.$", chunk)])

    def test_oversized_code_is_cut_into_complete_blocks(self):
        code = "\n".join(f"    line {i}" for i in range(200))
        for opener, closer in (("    ```py", "    ```"), ("  - ````md", "    ````"), ("~~~", "~~~")):
            with self.subTest(opener=opener):
                chunks = self.chunk(f"Intro.\n\n{opener}\n{code}\n{closer}\n\nOutro.")
                blocks = [block for chunk in chunks for block in re.split(r"\n\n+", chunk) if "line" in block]
                self.assertGreater(len(blocks), 1)
                fence = closer.strip()
                for index, block in enumerate(blocks):
                    lines = block.strip("\n").splitlines()
                    self.assertTrue(lines[0].lstrip(" -").startswith(fence), lines[0])
                    self.assertEqual(lines[-1], closer)
                    if index:
                        self.assertEqual(len(lines[0]) - len(lines[0].lstrip()), len(closer) - len(fence))
                self.assertEqual([l for b in blocks for l in b.splitlines() if "line" in l], code.splitlines())

    def test_indentation_survives_a_model_that_trims_its_answer(self):
        for chunk, sent in (
            ("\n    - Inner one\n    - Inner two", "- Inner one\n- Inner two"),
            ("\n    - Inner one\n- Outer two", "    - Inner one\n- Outer two"),
            ("\n\n    More text.\n  \n    Even more.", "More text.\n  \nEven more."),
            (" Next sentence here.", "Next sentence here."),
            ("Plain text.", "Plain text."),
        ):
            with self.subTest(chunk=chunk):
                gap, indent, text = af.unwrap_chunk(chunk)
                self.assertEqual(text, sent)
                self.assertEqual(af.rewrap_chunk(gap, indent, text, text), chunk)
                self.assertEqual(af.rewrap_chunk(gap, indent, text, f"\n{text.strip()}\n"), chunk)

    def test_redundancy_clean_up_keeps_indentation(self):
        prose = "The old mill by the river had been closed for many years before anyone thought of opening it again. "
        nested = "- Item one\n\n    More about item one.\n\n\n- Item two\n    - Inner item"
        self.assertEqual(af.dedupe_redundant_prose_blocks(nested, min_words=5), (nested, 0))
        self.assertEqual(af.throttle_unordered_list_density(nested), (nested, 0, 0))
        repeated = f"{nested}\n\n{prose.strip()}\n\n{prose.strip()}\n\n    Last line."
        merged, dropped = af.dedupe_redundant_prose_blocks(repeated, min_words=5)
        self.assertEqual((merged, dropped), (f"{nested}\n\n{prose.strip()}\n\n    Last line.", 1))
        inner = "\n".join(f"    - Inner {i}" for i in range(10))
        merged, runs, _ = af.throttle_unordered_list_density(f"- Outer\n{inner}\n\n    More text.")
        self.assertEqual(runs, 1)
        self.assertTrue(merged.startswith("- Outer\n    - Inner 0; Inner 1\n"))
        self.assertTrue(merged.endswith("\n\n    More text."))


class TestShortDocumentSplitting(unittest.TestCase):
    """Extra chunks are only cut between paragraphs, and rejoining gives the same text."""

    def test_minimum_chunks_never_change_the_document(self):
        sources = {
            "one sentence": "The river was wide and nobody on the bank spoke about it.",
            "one paragraph": "The river was wide. Nobody spoke. We walked on for an hour. Then it rained.",
            "wrapped paragraph": "The river was wide\nand nobody on the bank\nspoke about it at all.",
            "tight list": "- First item here\n- Second item here\n- Third item here",
            "nested paragraph": "- Item one is here\n\n    More about item one goes in here.",
            "code block": "```py\na = 1\n\nb = 2\nc = 3\n```",
            "text and code": "Intro text.\n\n```py\na = 1\n\nb = 2\n\nc = 3\n```\n\nLast words.",
            "placeholder": "[[FROZEN_BLOCK_0]]",
            "placeholders": "Go [[FROZEN_BLOCK_0]] on.\n\n[[QUOTE_12]]",
            "paragraphs": "One here.\n\nTwo here.\n\nThree here.",
            "trailing spaces": "One here.  \n\nTwo here. \t\n\nThree here.",
        }
        for name, source in sources.items():
            for minimum in (2, 3, 5):
                with self.subTest(document=name, minimum=minimum):
                    chunks = af.enforce_min_chunks(source, [source], minimum)
                    self.assertEqual("".join(chunks), source)
                    self.assertTrue(all(chunk == chunk.rstrip() for chunk in chunks))
                    self.assertTrue(all(chunk.count("```") % 2 == 0 for chunk in chunks))

    def test_minimum_chunks_are_reached_when_paragraphs_allow(self):
        source = "\n\n".join(f"Paragraph {i} is here." for i in range(6))
        for minimum in (2, 3, 5, 6):
            self.assertEqual(len(af.enforce_min_chunks(source, [source], minimum)), minimum)
        # A long paragraph that cannot be cut must not stop the shorter chunks from being split.
        long_one = "This single paragraph is much longer than the others put together. " * 5
        chunks = af.enforce_min_chunks("", [long_one, "One.\n\nTwo."], 3)
        self.assertEqual(chunks, [long_one, "One.", "\n\nTwo."])

    def test_heading_stays_with_its_paragraph(self):
        source = "# Title\n\nOnly paragraph.\n\n## Next\n\nLast paragraph."
        self.assertEqual(
            af.enforce_min_chunks(source, [source], 4),
            ["# Title\n\nOnly paragraph.", "\n\n## Next\n\nLast paragraph."],
        )

    def test_recovery_split_rejoins_to_the_same_text(self):
        for name, source in {
            "paragraphs": "One here.\n\nTwo here.\n\nThree here.",
            "sentences": "The river was wide. Nobody spoke. We walked on for an hour. Then it rained.",
            "wrapped sentences": "The river was\nwide. Nobody spoke\nabout it.",
            "tight list": "1. First item here\n2. Second item here\n    - Nested item here",
        }.items():
            with self.subTest(document=name):
                left, separator, right = af.split_for_recovery(source)
                self.assertTrue(left.strip() and right.strip())
                self.assertEqual(left + separator + right, source)
                self.assertTrue(separator.isspace())
        self.assertEqual(af.split_for_recovery("One. Two three four five.")[0], "One.")
        for source in (
            "[[FROZEN_BLOCK_0]]",
            "```py\na = 1.\nB = 2\n```",
            "The river was wide, e.g. at the bend,\nand nobody on the bank spoke about it",
            "1. A single item",
        ):
            self.assertIsNone(af.split_for_recovery(source))


class TestRepairedPatterns(unittest.TestCase):
    """Patterns that were over-escaped and therefore never matched."""

    def test_list_lines_are_recognised(self):
        for line in ("- item", "* item", "  1. item", "2) item", "# Title", "> quote"):
            self.assertTrue(af.is_heading_or_list_line(line), line)
        for line in ("text", "-5 degrees", "1.5 metres", ""):
            self.assertFalse(af.is_heading_or_list_line(line), line)

    def test_markdown_style_counts_lists_and_bold(self):
        plain = af.analyze_markdown_style("One plain line.\nAnother plain line.")
        self.assertEqual(plain["boldface_per_1000w"], 0.0)
        style = af.analyze_markdown_style("- **Speed:** fast\n- plain item\n1. **Cost:** low\n2. other")
        self.assertEqual(style["inline_header_list_rate"], 0.5)
        self.assertGreater(style["boldface_per_1000w"], 0.0)

    def test_pronoun_check_respects_sentence_boundaries(self):
        result = af.evaluate_pronoun_override("The rain fell. I never went out.", "third")
        self.assertEqual(result["violations"], {"first_person": 1})

    def test_guideline_titles_drop_their_number(self):
        match = af.SECTION_HEADING_RE.match("### 12. Rule of Three")
        self.assertEqual(match.groups(), ("12.", "Rule of Three"))

    def test_words_to_watch_split_on_or(self):
        rule = {"title": "Filler", "words_to_watch": ["vibrant or profound"]}
        kept, dropped = af.filter_humanizer_rules([rule], {"lexicon": {}}, avoid_list=["profound"])
        self.assertEqual((len(kept), len(dropped)), (0, 1))


class TestPrivateSettings(unittest.TestCase):
    FILLED = {"api_key": "", "base_url": "http://localhost:9/v1", "model": "m"}

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def write(self, name, data):
        path = self.root / name
        path.write_text(json.dumps(data), encoding="utf-8")
        return path

    def test_private_file_overrides_the_template_key_by_key(self):
        path = self.write("config.llm.json", json.loads((ROOT / "config.llm.json").read_text()))
        self.write("config.llm.private.json", {"api_key": "k", "model": "mine"})
        for module in (af, fs):
            cfg = module.load_config(path)
            self.assertEqual((cfg.api_key, cfg.model, cfg.max_tokens), ("k", "mine", 20000))

    def test_private_file_works_alone_and_when_named_directly(self):
        self.write("config.llm.private.json", self.FILLED)
        for name in ("config.llm.json", "config.llm.private.json"):
            self.assertEqual(af.load_config(self.root / name).model, "m")

    def test_working_folder_with_only_a_private_file_is_used(self):
        self.write("config.llm.private.json", self.FILLED)
        before = os.getcwd()
        os.chdir(self.root)
        self.addCleanup(os.chdir, before)
        found = common.resolve_llm_config_path(None, "config.llm.json", af.__file__)
        self.assertEqual(found.resolve().parent, self.root.resolve())

    def test_claude_plan_ignores_template_leftovers(self):
        path = self.write("config.llm.json", json.loads((ROOT / "config.llm.json").read_text()))
        self.write("config.llm.private.json", {"provider": "claude_code", "model": "claude-opus-5-6"})
        cfg = af.load_config(path)
        self.assertEqual((cfg.provider, cfg.api_key, cfg.base_url), ("claude_code", "", ""))

    def test_unfilled_settings_are_named_without_showing_values(self):
        template = json.loads((ROOT / "config.llm.json").read_text())
        path = self.write("config.llm.json", template)
        for module in (af, fs):
            with self.assertRaises(common.SettingsError) as caught:
                module.load_config(path)
            text = str(caught.exception)
            for part in ("api_key still holds", "model still holds", "config.llm.private.json", "claude_code"):
                self.assertIn(part, text)
            self.assertNotIn(template["api_key"], text)
        self.write("config.llm.private.json", {"api_key": "sk-secret", "model": "YOUR_MODEL_HERE"})
        with self.assertRaises(common.SettingsError) as caught:
            af.load_config(path)
        self.assertNotIn("sk-secret", str(caught.exception))
        self.assertNotIn("api_key still", str(caught.exception))

    def test_placeholder_rule(self):
        template_text = (
            "YOUR_KEY_HERE", "your-api-key", "<key>", "REPLACE_ME", "change-me", "sk-xxxx", "sk-...", "$OPENAI_API_KEY",
            "${KEY}", "TODO", "https://YOUR_HOST/v1", "https://your-resource.openai.azure.com/v1", "Insert key here",
        )
        real_text = (
            "", "ollama", "sk-proj-Ab12", "gpt-4o-mini", "claude-opus-5-6", "http://localhost:11434/v1",
            "aisingapore/Gemma-SEA-LION-v4-27B-IT", "atmosphere", "https://api.yourcompany.com/v1", "none",
        )
        for value in template_text:
            self.assertTrue(common.is_placeholder(value), value)
        for value in real_text:
            self.assertFalse(common.is_placeholder(value), value)

    def test_wrong_types_and_missing_values_are_reported(self):
        cases = (
            ({"base_url": "http://x/v1", "model": "m"}, "api_key is missing"),
            ({**self.FILLED, "api_key": 5}, "api_key must be text"),
            ({**self.FILLED, "base_url": "localhost:9"}, "base_url must start with"),
            ({**self.FILLED, "model": ""}, "model is missing"),
            ({"provider": "claude_code"}, "model is missing"),
        )
        for data, expected in cases:
            with self.subTest(expected), self.assertRaisesRegex(common.SettingsError, expected):
                af.load_config(self.write("config.json", data))

    def test_private_roster_replaces_the_template_roster(self):
        base = af.load_config(self.write("base.json", self.FILLED))
        path = self.write("config.llm.roster.json", json.loads((ROOT / "config.llm.roster.json").read_text()))
        with self.assertRaisesRegex(common.SettingsError, r"entry 1: api_key still.*config\.llm\.roster\.private\.json"):
            af.load_llm_roster(path, base)
        self.write("config.llm.roster.private.json", {"roster": [{"model": "one"}]})
        self.assertEqual([entry.model for entry in af.load_llm_roster(path, base)], ["one"])

    def test_invalid_json_message_does_not_quote_the_file(self):
        path = self.root / "config.llm.private.json"
        path.write_text('{"api_key": "sk-secret" "model": 1}')
        with self.assertRaises(ValueError) as caught:
            af.load_config(path)
        self.assertIn("not valid JSON", str(caught.exception))
        self.assertNotIn("sk-secret", str(caught.exception))

    def test_command_line_tools_stop_with_instructions(self):
        path = self.write("config.llm.json", json.loads((ROOT / "config.llm.json").read_text()))
        text = self.write("in.md", "x")
        commands = (
            ["apply_fingerprint.py", "-c", path, "-f", path, "-i", text],
            ["fingerprint_style.py", "-c", path, "-a", text, "-o", self.root / "o.json"],
        )
        for command in commands:
            result = subprocess.run(
                [sys.executable, str(ROOT / command[0]), *map(str, command[1:])],
                capture_output=True, text=True, timeout=60,
            )
            self.assertEqual(result.returncode, 2, command[0])
            shown = result.stdout + result.stderr
            self.assertIn("not set up yet", shown)
            self.assertNotIn("Traceback", shown)

    def test_http_api_tells_the_client(self):
        import fingerprint_api as api
        import urllib.error
        import urllib.request
        path = self.write("config.llm.json", json.loads((ROOT / "config.llm.json").read_text()))
        state = api.APIState(repo_root=ROOT, config_path=path, tunables_path=None, store_dir=self.root)
        server = api.FingerprintAPIServer("127.0.0.1", 0, state)
        self.addCleanup(server.server_close)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_address[1]}"
        health = json.loads(urllib.request.urlopen(f"{url}/health", timeout=10).read())
        self.assertIs(health["llm_configured"], False)
        request = urllib.request.Request(f"{url}/make", data=b'{"text": "Some words."}', method="POST")
        with self.assertRaises(urllib.error.HTTPError) as caught:
            urllib.request.urlopen(request, timeout=10)
        self.assertEqual(caught.exception.code, 503)
        body = json.loads(caught.exception.read())
        self.assertEqual(body["error"], "llm_not_configured")
        self.assertIn("config.llm.private.json", body["detail"])

    def test_requested_author_name_is_recorded(self):
        for metadata, given, expected in (
            ({}, None, "file"), ({"author": {"name": None}}, "Me", "Me"),
            ({"author": {"name": "Model's guess"}}, "Me", "Me"), ({"author": {"name": "Kept"}}, None, "Kept"),
        ):
            fs.ensure_author(metadata, given, "file")
            self.assertEqual(metadata["author"]["name"], expected)

    def test_starter_example_opens_and_creates_its_output_folder(self):
        example = ROOT / "examples" / "quickstart"
        target = self.root / "new" / "dashboard.html"
        result = subprocess.run(
            [sys.executable, str(ROOT / "show_fingerprint.py"), str(example / "poe-style.fingerprint.json"), "-o", str(target)],
            capture_output=True, text=True, timeout=60,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(target.is_file())

    def test_naming_the_private_file_keeps_the_template(self):
        with tempfile.TemporaryDirectory() as folder:
            shared, private = Path(folder) / "c.json", Path(folder) / "c.private.json"
            private.write_text('{"model": "mine"}', encoding="utf-8")
            self.assertEqual(common.read_config_json(private), {"model": "mine"})
            shared.write_text('{"model": "YOUR_MODEL_HERE", "max_prompt_tokens": 9}', encoding="utf-8")
            self.assertEqual(common.read_config_json(private), {"model": "mine", "max_prompt_tokens": 9})
            self.assertEqual(common.read_config_json(private), common.read_config_json(shared))


class TestTrackedSettingsHoldNoKeys(unittest.TestCase):
    def test_only_placeholders_are_tracked(self):
        listed = subprocess.run(
            ["git", "ls-files", "-co", "--exclude-standard", "--", "*.json"],
            cwd=ROOT, capture_output=True, text=True,
        )
        if listed.returncode:
            self.skipTest("not a git checkout")
        names = [name for name in listed.stdout.splitlines() if (ROOT / name).is_file()]
        self.assertIn("config.llm.json", names)
        self.assertFalse([name for name in names if name.endswith(".private.json")])

        def walk(value):
            if isinstance(value, dict):
                for key, item in value.items():
                    if key in ("api_key", "extra_headers"):
                        yield item
                    else:
                        yield from walk(item)
            elif isinstance(value, list):
                for item in value:
                    yield from walk(item)

        for name in names:
            if "config" not in Path(name).name:
                continue
            for held in walk(json.loads((ROOT / name).read_text(encoding="utf-8"))):
                # Never show the value: a failure here may involve a real key.
                self.assertTrue(held == {} or common.is_placeholder(held), f"{name} holds a key or header")



class TestStarterFingerprintMatchesSchema(unittest.TestCase):
    TYPES = {"object": dict, "array": list, "string": str, "boolean": bool, "null": type(None)}

    def matches(self, value, kind):
        if kind in ("number", "integer"):
            return isinstance(value, (int, float)) and not isinstance(value, bool) and (kind == "number" or float(value).is_integer())
        return isinstance(value, self.TYPES[kind])

    def problems(self, value, schema, root, path="$"):
        while "$ref" in schema:
            schema = root["definitions"][schema["$ref"].rsplit("/", 1)[1]]
        kinds = schema.get("type")
        kinds = [kinds] if isinstance(kinds, str) else kinds
        if kinds and not any(self.matches(value, kind) for kind in kinds):
            return [f"{path}: expected {kinds}"]
        found = [f"{path}: not an allowed value"] if "enum" in schema and value not in schema["enum"] else []
        if isinstance(value, dict):
            found += [f"{path}.{key}: missing" for key in schema.get("required", []) if key not in value]
            other = schema.get("additionalProperties")
            for key, item in value.items():
                rule = schema.get("properties", {}).get(key, other if isinstance(other, dict) else {})
                found += self.problems(item, rule, root, f"{path}.{key}")
        elif isinstance(value, list) and isinstance(schema.get("items"), dict):
            for index, item in enumerate(value):
                found += self.problems(item, schema["items"], root, f"{path}[{index}]")
        return found

    def test_starter_fingerprint(self):
        text = (ROOT / "style_fingerprint_schema.json").read_text(encoding="utf-8")
        self.assertEqual(text, (ROOT / "MCP-Rust/resources/style_fingerprint_schema.json").read_text(encoding="utf-8"))
        schema = json.loads(text)
        starter = json.loads((ROOT / "examples/quickstart/poe-style.fingerprint.json").read_text(encoding="utf-8"))
        self.assertEqual(self.problems(starter, schema, schema), [])
        starter["templates"]["syntactic_patterns"] = [7]
        self.assertEqual(len(self.problems(starter, schema, schema)), 1)

    def test_templates_always_become_lists(self):
        for written, expected in [
            ({"concession": "often", "evidence": "rarely"}, ["concession: often", "evidence: rarely"]),
            ({"concession": {"frequency": "often"}}, [{"name": "concession", "frequency": "often"}]),
            ({"concession": ["often", 2]}, [{"name": "concession", "description": ["often", 2]}]),
            ({"name": "concession", "frequency": "often"}, [{"name": "concession", "frequency": "often"}]),
            ("concession", ["concession"]),
            (None, []),
            (["concession", {"move": "evidence"}], ["concession", {"move": "evidence"}]),
        ]:
            with self.subTest(written=written):
                fingerprint = {"templates": {"rhetorical_moves": written, "other": {"kept": 1}}}
                fs.normalize_templates(fingerprint)
                self.assertEqual(fingerprint, {"templates": {"rhetorical_moves": expected, "other": {"kept": 1}}})
        for unusable in ({}, {"templates": None}, {"templates": []}):
            before = copy.deepcopy(unusable)
            fs.normalize_templates(unusable)
            self.assertEqual(unusable, before)

    def test_the_model_is_told_the_form_of_every_template_field(self):
        text = (ROOT / "prompts.json").read_text(encoding="utf-8")
        self.assertEqual(text, (ROOT / "MCP-Rust/resources/prompts.json").read_text(encoding="utf-8"))
        hint = json.loads(text)["fingerprint"]["schema_hint"]["templates"]
        self.assertLessEqual(set(hint), set(fs.TEMPLATE_LISTS))
        self.assertTrue(all(isinstance(form, list) for form in hint.values()), hint)


class TestRewriteChecks(unittest.TestCase):
    """Checks of a rewrite against its source that need no language model."""

    FIXTURE = ROOT / "MCP-Rust/testdata/rewrite_checks.json"
    SOURCE = (
        "# The Archive\n\nThe archive in Lisbon holds 1,240 letters, and most of them may be genuine. Maria Costa read every page. "
        "She did not find the 1998 ledger. It is possible that some letters were copied by hand.\n\n"
        "- The first box has three folders.\n- The second box is empty.\n\n"
        "The roof was repaired in May 2019 by a small team of local builders. Visitors often ask to see the vault."
    )

    def kinds(self, source, rewrite):
        return [change["kind"] for change in rc.meaning_changes(source, rewrite)]

    def test_each_kind_of_change_is_found(self):
        changed = {
            "number": ("1,240 letters", "1,420 letters"),
            "name": ("Maria Costa read", "Joana Costa read"),
            "negation": ("She did not find", "She did find"),
            "certainty": ("may be genuine", "are genuine"),
            "scope": ("Visitors often ask", "Visitors always ask"),
            "dropped": (" by a small team of local builders. Visitors often ask to see the vault.", " by a small team of local builders."),
        }
        for kind, (old, new) in changed.items():
            with self.subTest(kind=kind):
                self.assertIn(old, self.SOURCE)
                self.assertIn(kind, self.kinds(self.SOURCE, self.SOURCE.replace(old, new)))
        added = self.SOURCE + " The vault was built by Roman engineers."
        self.assertIn("added", self.kinds(self.SOURCE, added))

    def test_harmless_rewording_is_not_reported(self):
        pairs = (
            ("The plan was not possible in the end, said the clerk.", "The plan was impossible in the end, said the clerk."),
            ("It holds 1240 letters in three boxes of the store.", "The store holds 1,240 letters in 3 boxes."),
            ("The roof was repaired in May 2019 by the builders.", "In May 2019 the builders repaired the roof."),
            ("Maria read the page, and she closed the old book.", "Maria read the page. Maria closed the old book."),
            ("She could see the river and the old bridge from here.", "From here she saw the river and the old bridge."),
            ("I had seen the river, and I have crossed the bridge.", "I had seen the river, and I've crossed the bridge."),
            ("He did not see the river.\\\nShe had gone to the old bridge.\\", "He did not see the river. She had gone to the old bridge."),
            ("The two halves of the old bridge lean on each other.", "The halves of the old bridge lean against one another."),
        )
        for source, rewrite in pairs:
            with self.subTest(rewrite=rewrite):
                self.assertEqual(rc.meaning_changes(source, rewrite), [])
        self.assertEqual(rc.meaning_changes(self.SOURCE, self.SOURCE), [])
        # A superscript is a digit to Python, but not a number to compare.
        self.assertEqual(rc.meaning_changes("The river was very wide here. \u00b9 See the old note.", "The river was very wide here. \u00b2 See the old note."), [])

    def test_other_languages_get_only_language_free_checks(self):
        source = "Das Archiv in Lissabon bewahrt 1240 Briefe auf. Maria hat jede Seite nicht gelesen."
        self.assertEqual(self.kinds(source, source.replace("1240", "1420").replace(" nicht", "")), ["number"])

    def test_banned_words_are_found_as_whole_words(self):
        terms = rc.banned_terms({"lexicon": {"avoid_words": ["Delve", "\u2014", "isn\u2019t"], "avoid_phrases": ["rich tapestry"]}})
        self.assertEqual(terms, ["delve", "isn't", "rich tapestry"])
        text = "# Delve\nWe delve in. Delved is another word.\n\n- A Rich Tapestry of [[QUOTE_1]].\n- It isn't so."
        uses = rc.banned_uses(text, terms)
        self.assertEqual([use["sentence"] for use in uses], ["# Delve", "We delve in.", "- A Rich Tapestry of [[QUOTE_1]].", "- It isn't so."])
        for use in uses:
            self.assertEqual(text[use["start"]:use["end"]], use["sentence"])
        corrected = {2: "We dig in.", 3: "- A mixture of things.", 4: "- It is so."}
        # The third loses its placeholder and the fourth its negation, so both stay as they were.
        self.assertEqual(rc.replace_banned(text, uses, corrected, terms), (text.replace("We delve in.", "We dig in."), [2]))

    def test_removed_habits(self):
        draft = "I don't know why we stopped. Was it the rain? We can't say, and I won't guess. " * 20
        flat = "The reason for the stop is unknown. The rain is a possible cause. No guess is made here at all. " * 20
        rows = {row["habit"]: row["change"] for row in rc.removed_habits(draft, flat, {"questions": 0.0}, ("first_person",))}
        self.assertEqual(rows["contractions"], "removed")
        self.assertEqual(rows["first_person"], "removed_as_asked")
        self.assertEqual(rows["questions"], "removed_as_author_writes")
        self.assertTrue(all(row["change"] == "kept" for row in rc.removed_habits(draft, draft, {})))
        self.assertEqual(rc.removed_habits("I don't know.", "Unknown.", {}), [])

    def test_both_versions_reproduce_the_fixture(self):
        # The Rust test suite checks the same file; write it again with UPDATE_STYLE_FIXTURE=1.
        starter = ROOT / "examples/quickstart"
        draft, sample = ((starter / name).read_text(encoding="utf-8") for name in ("draft.md", "sample-output.md"))
        story = (starter / "corpus/the-clock-at-marrow-house.md").read_text(encoding="utf-8")
        changed = (
            self.SOURCE.replace("1,240", "1,420").replace("She did not find", "She found").replace("may be", "are")
            .replace("Maria Costa", "Joana Costa").replace("often", "always").replace("three folders", "four folders") + " The vault was built by Roman engineers."
        )
        pairs = [[self.SOURCE, changed], [draft, sample], [story, draft], ["Le chat a vu 12 rats.", "Le chat a vu 13 rats."],
                 ["The river was wide and I had seen it.\\\nNobody spoke of the bridge.", "The river was wide and I'd seen it. Anna spoke of the bridge."], ["", "New text about the river."]]
        terms = ["archive", "of the", "team", "ink"]
        uses = rc.banned_uses(story, terms)
        corrected = {number: use["sentence"].replace("ink", "dye").replace("of the", "in the") for number, use in enumerate(uses, start=1)}
        found = {
            "pairs": [{"source": a, "rewrite": b, "changes": rc.meaning_changes(a, b)} for a, b in pairs],
            "text": story, "terms": terms, "uses": uses, "corrected": {str(key): value for key, value in corrected.items()},
            "replaced": list(rc.replace_banned(story, uses, corrected, terms)),
            "habits": rc.removed_habits(story, draft, {"first_person": 10.0}, ("questions",)),
            "passages": [list(span) for span in rc.prose_passages(story, 120)],
        }
        if os.environ.get("UPDATE_STYLE_FIXTURE"):
            self.FIXTURE.write_text(json.dumps(found, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        self.assertEqual(json.loads(json.dumps(found)), json.loads(self.FIXTURE.read_text(encoding="utf-8")))
        self.assertGreater(len(uses), 2)
        self.assertGreater(len(found["passages"]), 1)

    def test_word_lists_are_shared(self):
        name = "config.rewrite_checks.json"
        self.assertEqual((ROOT / name).read_bytes(), (ROOT / "MCP-Rust/resources" / name).read_bytes())
        self.assertEqual((ROOT / "prompts.json").read_bytes(), (ROOT / "MCP-Rust/resources/prompts.json").read_bytes())


class TestChecksInARun(unittest.TestCase):
    """The checks inside a complete run, with a stand-in for the model."""

    STARTER = ROOT / "examples/quickstart"

    def run_apply(self, source, answers, fingerprint=None, options=(), tunables=None):
        requests = []

        def model(_cfg, messages):
            request = json.loads(messages[-1]["content"])
            requests.append(request)
            answer = answers(request) if callable(answers) else answers[min(len(requests), len(answers)) - 1]
            if isinstance(answer, str):
                claimed = [{"rule_or_field": "meaning_check", "reason": "claimed by the model"}]
                answer = {"final_markdown": answer, "deviations": claimed, "self_check": {"notes": []}}
            return json.dumps(answer), {}

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            conf = json.loads((ROOT / "config.tunables.json").read_text(encoding="utf-8"))
            for section, values in (tunables or {}).items():
                conf[section].update(values)
            files = {"config.json": {"base_url": "http://localhost/v1", "model": "mock", "api_key": "test"}, "fp.json": fingerprint or {"profile_id": "p"}, "tunables.json": conf}
            for name, content in files.items():
                (root / name).write_text(json.dumps(content), encoding="utf-8")
            (root / "in.md").write_text(source, encoding="utf-8")
            argv = ["apply_fingerprint.py", "-c", str(root / "config.json"), "-f", str(root / "fp.json"), "-i", str(root / "in.md"),
                    "-o", str(root / "out.md"), "--non-fiction", "--no-humanizer-guidelines", *options]
            shown = io.StringIO()
            with patch.object(sys, "argv", argv), patch.object(af, "chat_completions", model), \
                    patch.object(af, "load_tunables", lambda *_a, **_k: copy.deepcopy(conf)), \
                    contextlib.redirect_stdout(shown), contextlib.redirect_stderr(shown):
                self.assertEqual(af.main(), 0, shown.getvalue()[-2000:])
            report = json.loads((root / "out.md.deviations.json").read_text(encoding="utf-8"))
            return (root / "out.md").read_text(encoding="utf-8"), report, requests, shown.getvalue()

    @staticmethod
    def notes(report, rule):
        return [entry for entry in report if entry.get("rule_or_field") == rule]

    def test_the_attempt_that_keeps_the_meaning_wins(self):
        source = "The archive holds 40 letters, and some of them may be genuine. Nobody has read the last page yet."
        wrong = source.replace("40", "400").replace("may be", "are")
        measured = {"profile_id": "p", "measurements": af.compute_measurements("A short one; then, at last, a longer sentence came! " * 9)}
        out, report, requests, shown = self.run_apply(
            source, [source.replace("The archive holds", "In the archive are"), wrong], measured, options=("--style-retry-threshold", "1.0", "--max-style-retries", "1")
        )
        self.assertEqual(len(requests), 2)
        self.assertIn("40 letters", out)
        self.assertEqual(self.notes(report, "meaning_check"), [])
        out, report, requests, shown = self.run_apply(source, [wrong, wrong], measured, options=("--style-retry-threshold", "1.0", "--max-style-retries", "1"))
        self.assertEqual([entry["kind"] for entry in requests[1]["style_feedback"]["meaning_check"]], ["number", "certainty"])
        self.assertEqual([entry["kind"] for entry in self.notes(report, "meaning_check")[0]["changes"]], ["number", "certainty"])
        self.assertIn("Sentences to compare", shown)
        _, report, _, shown = self.run_apply(source, [wrong], options=("--no-style-retry",), tunables={"rewrite_checks": {"meaning": False}})
        self.assertEqual(self.notes(report, "meaning_check"), [])
        self.assertNotIn("Sentences to compare", shown)

    def test_banned_words_are_corrected_once_and_reported(self):
        source = "The archive holds 40 letters. The clerk looks at each page with care."
        fingerprint = {"profile_id": "p", "lexicon": {"avoid_words": ["delves", "trove"]}}
        rewrite = "The archive holds a trove of 40 letters. The clerk delves into each page with care."

        def answers(request):
            if "sentences" not in request:
                return rewrite
            self.assertEqual([item["banned_terms"] for item in request["sentences"]], [["trove"], ["delves"]])
            return {"sentences": [{"id": 1, "sentence": "The archive holds 41 letters."}, {"id": 2, "sentence": "The clerk looks into each page with care."}]}

        out, report, requests, shown = self.run_apply(source, answers, fingerprint, ("--no-style-retry",))
        # The first correction changes a number, so it is not used.
        self.assertEqual(out.strip(), rewrite.replace("delves", "looks"))
        note = self.notes(report, "lexicon.avoid_words")[0]
        self.assertEqual((note["found"], note["sentences_corrected"], [use["terms"] for use in note["remaining"]]), (["delves", "trove"], 1, [["trove"]]))
        self.assertEqual([call["purpose"] for call in self.notes(report, "llm_provenance")[0]["calls"]], ["rewrite", "banned_word_repair"])
        self.assertIn("Banned words", shown)
        out, report, requests, _ = self.run_apply(source, answers, fingerprint, ("--no-style-retry",), {"rewrite_checks": {"repair_banned_words": False}})
        self.assertEqual((out.strip(), len(requests)), (rewrite, 1))

    def test_whole_number_goals_are_sent_and_leave_out_banned_dashes(self):
        fingerprint = json.loads((self.STARTER / "poe-style.fingerprint.json").read_text(encoding="utf-8"))
        draft = (self.STARTER / "draft.md").read_text(encoding="utf-8")
        _, _, requests, _ = self.run_apply(draft, [draft], fingerprint, ("--no-style-retry",))
        goals = {goal["count"]: goal for goal in requests[0]["count_goals"]}
        self.assertIn("semicolons", goals)
        self.assertTrue(all(isinstance(goal[key], int) for goal in goals.values() for key in ("now", "min", "max")))
        self.assertTrue(all(not goal["min"] <= goal["now"] <= goal["max"] for goal in goals.values()))
        _, _, requests, _ = self.run_apply(draft, [draft], fingerprint, ("--no-style-retry",), {"count_goals": {"enabled": False}})
        self.assertNotIn("count_goals", requests[0])

    def test_a_document_that_fits_is_rewritten_in_one_go(self):
        source = "\n\n".join(f"Sentence number {i} describes one more observation." for i in range(150))
        answers = lambda request: {"final_markdown": request["input_markdown"], "deviations": []}
        limits = model_limits.Limits(200_000, 64_000)
        for tunables, options, expected in [
            ({}, (), 1),
            ({"chunking": {"max_input_tokens": 600}}, (), 2),
            ({}, ("--perplexity", "medium"), 4),
        ]:
            with self.subTest(tunables=tunables, options=options), patch.object(model_limits, "discover", lambda *_: limits):
                rewritten, _, requests, _ = self.run_apply(source, answers, options=("--no-style-retry", *options), tunables=tunables)
                self.assertEqual(rewritten.strip(), source)
                (self.assertEqual if expected != 2 else self.assertGreaterEqual)(len(requests), expected)

    def test_passages_that_clearly_fit_are_left_alone(self):
        corpus = [path.read_text(encoding="utf-8") for path in sorted((self.STARTER / "corpus").glob("*.md"))]
        text = "\n\n".join(corpus)
        measured = {**af.compute_measurements(text), "style_profile": sp.build_profile(text, af.compute_measurements)}
        fingerprint = {"profile_id": "p", "measurements": measured}
        story = corpus[0]
        plain = "The council met on Tuesday. It voted on the roof. The vote passed. " * 12
        document = f"{story.strip()}\n\n## Minutes\n\n{plain.strip()}\n"
        never = {"keep_fitting": {"min_corpus_segments": 10}}
        _, report, requests, _ = self.run_apply(document, lambda request: request["input_markdown"], fingerprint, ("--no-style-retry",), never)
        self.assertEqual(self.notes(report, "kept_passages"), [])
        easier = {"keep_fitting": {"min_corpus_segments": 2, "min_words": 200, "min_probability": 0.5, "max_spreads_away": 9}}
        out, report, requests, shown = self.run_apply(
            document, lambda request: request["input_markdown"].replace("council", "board"), fingerprint,
            ("--no-style-retry", "--local-spelling", "none"), easier
        )
        kept = self.notes(report, "kept_passages")[0]["passages"]
        self.assertGreater(len(kept), 0)
        self.assertEqual(out, document.replace("council", "board"))
        sent = "".join(request["input_markdown"] for request in requests)
        self.assertNotIn(story.split("\n\n")[1][:200], sent)
        self.assertTrue(any("kept_passages" in request for request in requests))
        self.assertIn("Passages kept as they were", shown)
        _, report, _, _ = self.run_apply(document, lambda request: request["input_markdown"], fingerprint, ("--no-style-retry", "--3rd-person"), easier)
        self.assertEqual(self.notes(report, "kept_passages"), [])


class TestPackagedPrograms(unittest.TestCase):
    def test_settings_go_beside_the_user_not_into_the_unpacked_program(self):
        with patch.object(sys, "_MEIPASS", "/unpacked", create=True):
            message = common.settings_message(["model is missing"], Path("/unpacked/config.llm.json"))
            other = common.settings_message(["model is missing"], Path("/own/config.llm.json"))
        self.assertIn(str(Path.cwd() / "config.llm.private.json"), message)
        self.assertNotIn("/unpacked", message)
        self.assertIn("/own/config.llm.private.json", other)

    def test_packages_hold_every_data_file_but_no_private_one(self):
        for name in ("apply_fingerprint.spec", "fingerprint_style.spec"):
            text = (ROOT / name).read_text(encoding="utf-8")
            listed = re.findall(r'^        "([^"]+)",$', text, flags=re.MULTILINE)
            self.assertIn("prompts.json", listed)
            self.assertIn("config.style_reference.json", listed)
            self.assertFalse([item for item in listed if ".private." in item or not (ROOT / item).is_file()], name)


class TestAuthorProfile(unittest.TestCase):
    """How an author's text varies, how other writers score, and what follows from both."""

    FIXTURE = ROOT / "MCP-Rust/testdata/style_profile.json"
    STARTER = ROOT / "examples/quickstart"

    @classmethod
    def setUpClass(cls):
        cls.corpus = "\n\n".join(
            path.read_text(encoding="utf-8").strip() for path in sorted((cls.STARTER / "corpus").glob("*.md"))
        )
        cls.draft = (cls.STARTER / "draft.md").read_text(encoding="utf-8")
        cls.profile = sp.build_profile(cls.corpus, af.compute_measurements)
        cls.fingerprint = {"measurements": {"style_profile": cls.profile}}

    def assertClose(self, actual, expected, path=""):
        if isinstance(expected, dict):
            self.assertEqual(sorted(actual), sorted(expected), path)
            for key, value in expected.items():
                self.assertClose(actual[key], value, f"{path}/{key}")
        elif isinstance(expected, list):
            self.assertEqual(len(actual), len(expected), path)
            for index, value in enumerate(expected):
                self.assertClose(actual[index], value, f"{path}/{index}")
        elif isinstance(expected, float):
            self.assertAlmostEqual(actual, expected, delta=2e-5, msg=path)
        else:
            self.assertEqual(actual, expected, path)

    def test_what_carries_meaning_is_never_scored(self):
        certain = self.draft
        hedged = re.sub(r"(?<=[a-z]) (is|are|was|were) ", r" may perhaps not always be ", certain)
        self.assertGreater(len(hedged.split()), len(certain.split()) + 20)
        unscored = {metric["name"] for metric in sp.METRICS if metric.get("scored") is False}
        self.assertEqual(len(unscored), 6)
        self.assertTrue({"not", "may", "all", "often"} <= sp.MEANING_WORDS)
        self.assertFalse(sp.MEANING_WORDS & set(sp.DEFINITIONS["free_words"]))
        values = sp.text_values(hedged, af.compute_measurements)
        result = sp.compare(self.fingerprint, self.profile, values)
        self.assertFalse(unscored & {delta["metric"] for delta in result["deltas"]})
        # However often a text says "may" or "not", the scored sections stay the same.
        changed = copy.deepcopy(values)
        for name in unscored:
            changed["metrics"][name] += 50.0
        for word in sp.MEANING_WORDS:
            changed["words"][word] = changed["words"].get(word, 0.0) + 50.0
        self.assertEqual(sp.compare(self.fingerprint, self.profile, changed)["score"], result["score"])

    def test_both_versions_reproduce_the_fixture(self):
        # The Rust test suite checks the same file. After an intended change to the
        # measurements, the reference or the scoring, write it again with:
        # UPDATE_STYLE_FIXTURE=1 python3 tests/test_v2_1_X_regression.py TestAuthorProfile
        fingerprint = {
            "measurements": {"style_profile": self.profile},
            "targets": {"punctuation": {"commas_per_1000w": {"min": 10, "max": 20}}, "syntax_texture": {"appositive_rate": {"min": 0, "max": 90}}},
            "validators": {"scoring_weights": {"sentence_distribution": 0.4, "persona_stance": 0.2, "repetition": 5}},
        }
        comparison = af.compute_style_compliance(fingerprint, self.draft)
        measured, values = sp.measured_values(self.draft, af.compute_measurements)
        lenient = {"min_words": 100, "min_corpus_segments": 2, "min_probability": 0.0, "max_spreads_away": 1000}
        corpus_values = sp.text_values(self.corpus, af.compute_measurements)
        comparison.pop("output_measurements")
        found = {
            "corpus": self.corpus, "text": self.draft, "fingerprint": fingerprint, "comparison": comparison,
            "count_goals": sp.count_goals(
                fingerprint, self.profile, measured, values, ("punctuation.em_dashes",), {"punctuation.colons": [30.0, 40.0]}
            ),
            "bar": lenient, "corpus_fits": sp.already_fits(fingerprint, self.profile, corpus_values, lenient),
            "text_fits": sp.already_fits(fingerprint, self.profile, values, lenient),
        }
        if os.environ.get("UPDATE_STYLE_FIXTURE"):
            self.FIXTURE.write_text(json.dumps(found, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        self.assertClose(found, json.loads(self.FIXTURE.read_text(encoding="utf-8")))

    def test_data_files_belong_together_and_hold_no_text(self):
        for name in ("config.style_metrics.json", "config.style_reference.json"):
            self.assertEqual((ROOT / name).read_bytes(), (ROOT / "MCP-Rust/resources" / name).read_bytes(), name)
        reference = json.loads((ROOT / "config.style_reference.json").read_text(encoding="utf-8"))
        self.assertEqual(reference["word_order"], sp.STYLE_WORDS)
        self.assertEqual(reference["metric_order"], [metric["name"] for metric in sp.METRICS])
        for rows in reference["passages"].values():
            for row in rows:
                self.assertEqual(sorted(row), ["metrics", "words", "words_total"])
                self.assertTrue(all(isinstance(value, (int, float)) for value in row["metrics"] + row["words"]))

    def test_fingerprint_without_a_profile_scores_as_before(self):
        measured = {"measurements": af.compute_measurements(self.corpus)}
        result = af.compute_style_compliance(measured, self.draft)
        self.assertEqual(sorted(result), ["deltas", "output_measurements", "score"])
        self.assertEqual(af.retry_threshold(result, 0.5, {}, False), 0.5)
        self.assertTrue(af.has_correctable_deltas(result, [delta["metric"] for delta in result["deltas"]]))
        # A damaged or unknown profile falls back to the same scoring.
        for change in ({"version": 99}, {"metrics": {}}, {"calibration": {"500": {}}}):
            measured["measurements"]["style_profile"] = {**self.profile, **change}
            self.assertEqual(af.compute_style_compliance(measured, self.draft)["score"], result["score"], change)

    def test_author_scores_above_plain_draft(self):
        limits = sp.separation(self.profile, 500, sp.section_weights(None))
        self.assertGreater(limits["author"], limits["threshold"])
        self.assertGreater(limits["threshold"], limits["others"])
        own = af.compute_style_compliance(self.fingerprint, self.corpus)
        draft = af.compute_style_compliance(self.fingerprint, self.draft)
        self.assertGreater(own["score"], draft["score"])
        self.assertGreater(own["style_match_probability"]["probability"], draft["style_match_probability"]["probability"])
        low, high = draft["style_match_probability"]["confidence_interval_90"]
        self.assertTrue(0 <= low <= draft["style_match_probability"]["probability"] <= high <= 1)

    def test_curly_apostrophes_do_not_change_the_result(self):
        text = "I can't say. It isn't so, and we won't ask. " * 20
        plain = sp.text_values(text, af.compute_measurements)
        self.assertEqual(plain, sp.text_values(text.replace("'", "\u2019"), af.compute_measurements))
        self.assertGreater(plain["metrics"]["orthography.contractions_rate"], 0)

    def test_edited_target_moves_the_goal_but_not_the_probability(self):
        edited = json.loads(json.dumps(self.fingerprint))
        edited["targets"] = {"punctuation": {"semicolons_per_1000w": {"min": 0, "max": 1}}}
        self.assertEqual(sp.edited_targets(edited, self.profile), ["punctuation.semicolons_per_1000w"])
        text = self.draft.replace(".", ";", 6)
        before, after = (af.compute_style_compliance(fp, text) for fp in (self.fingerprint, edited))
        self.assertLess(after["score"], before["score"])
        self.assertEqual(after["style_match_probability"], before["style_match_probability"])
        asked = next(delta for delta in after["deltas"] if delta["metric"] == "punctuation.semicolons")
        self.assertEqual(asked["target"], {"min": 0.0, "max": 1.0})
        # A range that a model wrote is widened when the fingerprint is made.
        self.assertEqual(sp.reconcile_targets(edited, self.profile), ["punctuation.semicolons_per_1000w"])
        self.assertEqual(sp.edited_targets(edited, self.profile), [])

    def test_weights_are_read_under_both_names(self):
        for key in ("weights", "scoring_weights"):
            weights = sp.section_weights({key: {"punctuation": 3, "sentence_distribution": 1, "unknown": 9}})
            self.assertAlmostEqual(weights["punctuation"], 1.5)
            self.assertAlmostEqual(weights["sentence"], 0.5)
            self.assertEqual(weights["stance"], 1)

    def test_retry_threshold_order(self):
        scored = {"score": 0.6, "threshold": 0.7, "deltas": []}
        self.assertEqual(af.retry_threshold(scored, 0.5, {}, False), 0.7)
        self.assertEqual(af.retry_threshold(scored, 0.9, {}, True), 0.9)
        self.assertEqual(af.retry_threshold(scored, 0.5, {"style_retry": {"use_calibrated_threshold": False}}, False), 0.5)
        self.assertFalse(af.has_correctable_deltas(scored, ()))

    def test_author_who_uses_dashes_keeps_them(self):
        tunables = json.loads((ROOT / "config.tunables.json").read_text(encoding="utf-8"))
        author = {"measurements": {"punctuation": {"rates_per_1000w": {"em_dashes": 6.0}}}}
        plain = {"measurements": {"punctuation": {"rates_per_1000w": {"em_dashes": 0.0}}}}
        self.assertFalse(af.should_forbid_em_dashes(tunables, author))
        self.assertTrue(af.should_forbid_em_dashes(tunables, plain))
        self.assertTrue(af.should_forbid_em_dashes(tunables, {}))
        tunables["humanizer_mandatory"]["respect_author_habits"] = False
        self.assertTrue(af.should_forbid_em_dashes(tunables, author))

    def test_forced_person_is_not_marked_down(self):
        third = "He walked to his door and he said that they would follow him. " * 15
        first = "I walked to my door and I said that you would follow me. " * 15
        neutral = {"measurements": {"style_profile": sp.without_person(self.profile)}}
        gaps = [abs(af.compute_style_compliance(fp, third)["score"] - af.compute_style_compliance(fp, first)["score"])
                for fp in (self.fingerprint, neutral)]
        self.assertGreater(gaps[0], 0.01)
        self.assertLess(gaps[1], gaps[0] / 2)

    def test_model_sees_short_word_lists_only(self):
        prompts = af.load_prompts()
        cfg = Mock(provider="openai_compatible")
        messages = af.build_apply_prompt(self.fingerprint, "Text.", {}, cfg, prompts)
        sent = json.loads(messages[1]["content"])["style_fingerprint_json"]["measurements"]
        self.assertEqual(sorted(sent), ["word_habits"])
        listed = [word for words in sent["word_habits"].values() for word in words]
        self.assertTrue(listed)
        # Words with a meaning of their own, such as "not" or "behind", are never suggested.
        self.assertLessEqual(set(listed), sp.FREE_WORDS)
        result = af.compute_style_compliance(self.fingerprint, "The key was not behind the clock. " * 40)
        asked = [entry["word"] for delta in result["deltas"] if delta["metric"] == "frequent_words"
                 for entry in delta["use_more"] + delta["use_less"]]
        self.assertTrue(asked)
        self.assertLessEqual(set(asked), sp.FREE_WORDS)

    def test_refresh_needs_no_model_and_keeps_the_rest(self):
        with tempfile.TemporaryDirectory() as folder:
            archive, path = Path(folder) / "corpus.zip", Path(folder) / "style.json"
            with zipfile.ZipFile(archive, "w") as bundle:
                bundle.writestr("tale.md", self.corpus)
            original = json.loads((self.STARTER / "poe-style.fingerprint.json").read_text(encoding="utf-8"))
            original["measurements"].pop("style_profile", None)
            path.write_text(json.dumps(original), encoding="utf-8")
            argv = ["fingerprint_style.py", "-a", str(archive), "-o", str(path), "--refresh-profile", "--fiction",
                    "-c", str(Path(folder) / "missing.json")]
            quiet = contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO())
            with patch.object(sys, "argv", argv), patch.object(fs, "chat_completions", side_effect=AssertionError), quiet[0], quiet[1]:
                self.assertEqual(fs.main(), 0)
            updated = json.loads(path.read_text(encoding="utf-8"))
            self.assertEqual(updated["measurements"].pop("style_profile"), self.profile)
            self.assertEqual(updated, original)

    def test_small_corpus_has_no_profile(self):
        self.assertIsNone(sp.build_profile("A short text. " * 40, af.compute_measurements))


class TestPaper(unittest.TestCase):
    def test_schema_appendices_match_the_files(self):
        paper = (ROOT / "Research-Paper.md").read_text(encoding="utf-8")
        for heading, name in (
            ("## Appendix G. JSON Schema", "style_fingerprint_schema.json"),
            ("## Appendix H. Tunables Schema", "config.tunables.schema.json"),
        ):
            with self.subTest(name):
                listing = paper.split(heading, 1)[1].split("```json\n", 1)[1].split("\n```", 1)[0]
                self.assertEqual(listing, (ROOT / name).read_text(encoding="utf-8").strip())


if __name__ == "__main__":
    unittest.main()
