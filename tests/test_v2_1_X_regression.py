import contextlib
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts import fingerprint_mcp_client as mcp
import apply_fingerprint as af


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
        client.responses.put({"method": "notifications/progress"})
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
        self.assertEqual(set(record), set(call_schema["required"]))
        self.assertFalse(call_schema["additionalProperties"])

if __name__ == "__main__":
    unittest.main()
