#!/usr/bin/env python3
# Licensed under the PolyForm Noncommercial License 1.0.0.
# Copyright (c) 2026 Nicolas Pepin (npepin@umiquity.com).
# See LICENSE.md for full license text and terms.
"""Local CLI adapter for the Rust MCP server.

Starts a private server over stdio, or uses the running one that STYLO_MCP_URL names.
"""

import argparse
import hashlib
import http.client
import json
import os
from pathlib import Path
import queue
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from urllib.parse import urlsplit
import webbrowser

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common import (  # noqa: E402
    LLM_CONFIG_FILENAME,
    LLM_ROSTER_FILENAME,
    config_available,
    private_config_path,
    read_config_json,
)

LEVELS = ('default', 'low', 'medium', 'high', 'extreme')
LOCALES = ('none', 'canadian', 'australian', 'british', 'us')
SERVICE_TIMEOUT = 5  # Seconds a running server has to answer before a private one is started.


def status(message):
    print(f'[MCP] {message}', file=sys.stderr, flush=True)


def resolve_config(name):
    local = Path.cwd() / name
    return local if config_available(local) else ROOT / name


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def restore_key_order(value, original):
    """Preserve presentation order lost during Rust JSON object serialization."""
    if isinstance(value, dict) and isinstance(original, dict):
        keys = [key for key in original if key in value]
        keys.extend(key for key in value if key not in original)
        return {key: restore_key_order(value[key], original.get(key)) for key in keys}
    if isinstance(value, list) and isinstance(original, list):
        return [restore_key_order(item, original[index] if index < len(original) else None) for index, item in enumerate(value)]
    return value


def server_binary():
    override = os.environ.get('STYLO_MCP_BIN')
    binary = Path(override).expanduser().resolve() if override else ROOT / 'MCP-Rust/target/release/stylometric-mcp'
    if not binary.is_file() and not override:
        status('Building Rust MCP server (first run)...')
        subprocess.run(['cargo', 'build', '--release', '--locked', '--offline', '--manifest-path', str(ROOT / 'MCP-Rust/Cargo.toml')], check=True)
    if not binary.is_file() or not os.access(binary, os.X_OK):
        raise RuntimeError(f'MCP executable not found or not executable: {binary}')
    return binary


def running_server(config, special=None):
    """Address of the running server to try first, or None if this run needs a private one.

    A running server has settings of its own, so it only serves runs with the usual ones.
    """
    url = os.environ.get('STYLO_MCP_URL', '').strip()
    if not url:
        return None
    if special is None and Path(config).resolve() != (ROOT / LLM_CONFIG_FILENAME).resolve():
        special = 'another settings file'
    if special is not None:
        status(f'This run needs a private MCP server, because of {special}.')
        return None
    return url


class MCPClient:
    """Use the running server at `url` if it answers, else own exactly one private process.

    Every exit path closes the private process, or the connection to the running server.
    """

    def __init__(self, config, store=None, url=None):
        self.config = config
        self.store = store
        self.url = url
        self.address = None  # Set while a running server is used.
        self.socket = None  # Connection of the request in progress there.
        self.process = None
        self.responses = queue.Queue()
        self.request_id = 0
        self.timeout = float(os.environ.get('STYLO_MCP_TIMEOUT', '3600'))
        if not 0 < self.timeout < float('inf'):
            raise ValueError('STYLO_MCP_TIMEOUT must be a positive number of seconds')

    def __enter__(self):
        if self.url and self.join():
            return self
        binary = server_binary()
        env = os.environ.copy()
        if self.store is not None:
            env['STYLOMETRIC_MCP_STORE_DIR'] = str(self.store)
        status('Starting private MCP server over stdio...')
        self.process = subprocess.Popen([str(binary), 'serve', '--config', str(self.config)], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, encoding='utf-8', bufsize=1, env=env, start_new_session=True)
        try:
            threading.Thread(target=self.read_responses, daemon=True).start()
            self.greet(30)
            status('MCP server ready; tools discovered.')
            return self
        except BaseException:
            self.close()
            raise

    def greet(self, timeout):
        """Check that this is the right server and list its tools, within `timeout` seconds."""
        deadline = time.monotonic() + timeout
        info = self.request('initialize', {'protocolVersion': '2024-11-05', 'capabilities': {}, 'clientInfo': {'name': 'stylometric-cli', 'version': '1'}}, timeout=timeout)
        if info.get('serverInfo', {}).get('name') != 'stylometric-mcp':
            raise RuntimeError('Unexpected MCP server identity')
        self.send({'jsonrpc': '2.0', 'method': 'notifications/initialized'})
        catalogue = self.request('tools/list', {}, timeout=deadline - time.monotonic())
        self.tools = {tool['name']: tool for tool in catalogue['tools']}

    def join(self):
        """Use the running server if it answers in time; otherwise say why not."""
        try:
            address = urlsplit(self.url)
            if address.scheme != 'http' or not address.hostname:
                raise ValueError('its address must start with http://')
            self.address = (address.hostname, address.port or 80, address.path or '/')
            self.greet(SERVICE_TIMEOUT)
        except (OSError, RuntimeError, ValueError, KeyError, TypeError, AttributeError) as exc:
            self.disconnect()
            self.address = None
            self.responses = queue.Queue()  # A late answer goes to the old one.
            reason = f'no answer within {SERVICE_TIMEOUT} seconds' if isinstance(exc, TimeoutError) else exc
            status(f'Cannot use the MCP service at {self.url}: {reason}')
            return False
        except BaseException:
            self.disconnect()
            raise
        status(f'Using the MCP service at {self.url}')
        return True

    def exchange(self, message, responses):
        """Post one message to the running server and queue what it answers."""
        host, port, path = self.address
        connection = http.client.HTTPConnection(host, port, timeout=self.timeout)
        waiting = 'id' in message
        try:
            connection.connect()
            if waiting:
                self.socket = connection.sock
            body = json.dumps(message, ensure_ascii=False).encode('utf-8')
            connection.request('POST', path, body, {'Content-Type': 'application/json', 'Accept': 'application/json, text/event-stream'})
            answer = connection.getresponse()
            if answer.headers.get_content_type() == 'text/event-stream':
                parts = (line[6:] for line in answer if line.startswith(b'data: '))
            else:
                parts = filter(None, [answer.read()])
            for part in parts:
                reply = json.loads(part)
                if answer.status >= 400:
                    raise RuntimeError(reply['error']['message'])
                waiting = waiting and reply.get('id') != message['id']
                responses.put(reply)
            if waiting:
                raise EOFError(f'the MCP service ended the connection without an answer (HTTP {answer.status})')
        except Exception as exc:
            if waiting:
                responses.put(ValueError('the program at this address is not an MCP server') if isinstance(exc, json.JSONDecodeError) else exc)
        finally:
            connection.close()

    def disconnect(self):
        """End the request in progress, which makes the running server stop working on it."""
        connection, self.socket = self.socket, None
        if connection is not None:
            try:
                connection.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass  # Closed already.
        return connection is not None

    def read_responses(self):
        try:
            for line in self.process.stdout:
                self.responses.put(json.loads(line))
        except Exception as exc:
            self.responses.put(exc)
        finally:
            self.responses.put(EOFError('MCP server closed its output'))

    def send(self, message):
        if self.address is not None:
            threading.Thread(target=self.exchange, args=(message, self.responses), daemon=True).start()
            return
        self.process.stdin.write(json.dumps(message, ensure_ascii=False) + '\n')
        self.process.stdin.flush()

    def request(self, method, params, timeout=None):
        self.request_id += 1
        request_id = self.request_id
        self.send({'jsonrpc': '2.0', 'id': request_id, 'method': method, 'params': params})
        start = time.monotonic()
        deadline = start + (self.timeout if timeout is None else timeout)
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f'MCP request timed out: {method}')
            try:
                response = self.responses.get(timeout=min(10, remaining))
            except queue.Empty:
                status(f'{method} still running ({int(time.monotonic() - start)}s elapsed)...')
                continue
            if isinstance(response, Exception):
                raise RuntimeError(str(response))
            if response.get('id') != request_id:
                if 'id' not in response and 'method' in response:
                    if response['method'] == 'notifications/progress':
                        status(f"{response['params'].get('message', 'Working')}...")
                    continue
                raise RuntimeError('Unexpected MCP response ID')
            self.socket = None
            if 'error' in response:
                raise RuntimeError(response['error'].get('message', 'JSON-RPC error'))
            return response['result']

    def call(self, name, arguments):
        if name not in self.tools:
            raise RuntimeError(f'MCP tool unavailable: {name}')
        status(f'Calling {name}...')
        started = time.monotonic()
        params = {'name': name, 'arguments': arguments}
        if self.address is not None:
            # A private server reports to this terminal by itself.
            params['_meta'] = {'progressToken': name}
        result = self.request('tools/call', params)
        if result.get('isError'):
            raise RuntimeError(result.get('content', [{}])[0].get('text', 'MCP tool failed'))
        status(f'{name} completed in {time.monotonic() - started:.2f}s')
        if 'structuredContent' in result:
            return result['structuredContent']
        return json.loads(result['content'][0]['text'])

    def close(self):
        if self.disconnect():
            status('Disconnected; the MCP service stops this run within a minute.')
        if self.process is None:
            return
        # Repeated interrupts must not prevent reaping the private child.
        handlers = {sig: signal.signal(sig, signal.SIG_IGN) for sig in (signal.SIGINT, signal.SIGTERM)}
        try:
            status('Stopping MCP server...')
            try:
                self.process.stdin.close()
            except OSError:
                pass
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.terminate()
                try:
                    self.process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait()
            self.process.stdout.close()
            self.process = None
            status('MCP server stopped.')
        finally:
            for sig, handler in handlers.items():
                signal.signal(sig, handler)

    def __exit__(self, *exc):
        self.close()


def cached_guideline_rules(client, reference, raw, config, debug):
    # Cache successful parses and time-limited regex fallbacks separately by source.
    # Include the parser template and provider identity in the cache key.
    template = (ROOT / 'MCP-Rust/resources/prompts.json').read_bytes()
    connection = 'claude_code' if config.get('provider') == 'claude_code' else config.get('base_url')
    identity = json.dumps([connection, config.get('model'), config.get('think'), config.get('max_tokens'), config.get('max_prompt_tokens')]).encode()
    key = hashlib.sha256(b'mcp-guidelines-v2\0' + raw.encode() + template + identity).hexdigest()
    cache = ROOT / 'humanizer_rules.mcp.cache.json'
    try:
        saved = read_json(cache)
        if saved.get('key') == key:
            source = saved.get('source', 'llm')
            if source == 'regex' and time.time() >= saved.get('retry_after', 0):
                raise ValueError('Fallback cache expired')
            if source not in ('llm', 'regex'):
                raise ValueError('Unknown guideline cache source')
            rules = reference.normalize_humanizer_rules(saved.get('rules', []), source)
            if rules:
                status(f'Loaded cached MCP humanizer guidelines ({source}).')
                return rules
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    status('Parsing humanizer guidelines via configured LLM...')
    source = 'llm'
    try:
        rules = reference.normalize_humanizer_rules(client.call('parse_humanizer_guidelines', {'raw_guidelines': raw, 'debug': debug})['rules'], source)
        if not rules:
            raise ValueError('No usable guideline rules returned')
    except Exception as exc:
        status(f'Guideline parsing failed; using regex parser: {exc}')
        source = 'regex'
        rules = reference.normalize_humanizer_rules(reference.parse_humanizer_guidelines(raw), source)
    if rules:
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=cache.parent, prefix='.humanizer-mcp-', delete=False) as stream:
                temporary = Path(stream.name)
                json.dump({'key': key, 'rules': rules, 'source': source, 'retry_after': time.time() + 3600 if source == 'regex' else None}, stream, ensure_ascii=False)
            os.replace(temporary, cache)
            status('Cached parsed MCP humanizer guidelines.')
        except OSError as exc:
            status(f'Could not cache guidelines: {exc}')
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
    return rules


def apply_parser():
    parser = argparse.ArgumentParser(prog='apply_fingerprint_MCP.sh', description='Rewrite Markdown using the Rust MCP server.')
    parser.add_argument('--query')
    parser.add_argument('-c', '--config', type=Path)
    parser.add_argument('-f', '--fingerprint', type=Path, required=True)
    parser.add_argument('-i', '--in', dest='inp', type=Path, required=True)
    parser.add_argument('-o', '--out', type=Path)
    parser.add_argument('-v', '--verbose', action='store_true')
    parser.add_argument('--debug', action='store_true')
    parser.add_argument('--max-prompt-tokens', type=int)
    parser.add_argument('--no-humanizer-guidelines', action='store_true')
    parser.add_argument('--no-humanizer-llm-parse', action='store_true')
    parser.add_argument('--tunables', type=Path)
    for flag in ('local-spelling', 'local-spelling-llm', 'local-spelling-rules'):
        parser.add_argument('--' + flag, choices=LOCALES)
    parser.add_argument('--perplexity', choices=LEVELS)
    parser.add_argument('--seed', nargs='?', const=0, type=int)
    parser.add_argument('--roster', nargs='?', const='', default=None)
    parser.add_argument('--no-style-retry', action='store_true')
    parser.add_argument('--style-retry-threshold', type=float)
    parser.add_argument('--max-style-retries', type=int)
    parser.add_argument('--author-name')
    person = parser.add_mutually_exclusive_group()
    for flag, value in (('1st', 'first'), ('2nd', 'second'), ('3rd', 'third')):
        person.add_argument('--' + flag + '-person', dest='person', action='store_const', const=value)
    fiction = parser.add_mutually_exclusive_group()
    fiction.add_argument('--fiction', dest='fiction', action='store_const', const=True)
    fiction.add_argument('--non-fiction', dest='fiction', action='store_const', const=False)
    parser.add_argument('--metrics', action='store_true')
    parser.add_argument('--license', action='store_true')
    return parser


def run_apply(argv):
    import apply_fingerprint as reference

    query = reference.extract_query_arg(argv)
    if query is not None:
        if query.strip().lower() != 'perplexity':
            raise ValueError('Unsupported --query value: ' + query)
        tunables = reference.load_tunables(None)
        print(tunables.get('perplexity_level', 'default'))
        return 0
    if '--license' in argv:
        return reference.print_license_and_exit()
    parser = apply_parser()
    args = parser.parse_args(argv)
    status("Loading configuration and tunables...")
    tunables = reference.load_tunables(args.tunables)
    tunables, level, _ = reference.apply_perplexity_profile(tunables, args.perplexity)
    mandatory = tunables.setdefault("humanizer_mandatory", {})
    for key, value in (("force_local_spelling_LLM", args.local_spelling_llm or args.local_spelling), ("force_local_spelling_rules", args.local_spelling_rules or args.local_spelling)):
        if value is not None:
            mandatory[key] = value
    retry = tunables.setdefault("style_retry", {})
    if args.style_retry_threshold is not None:
        if not 0 <= args.style_retry_threshold <= 1:
            parser.error("--style-retry-threshold must be between 0 and 1")
        retry["threshold"] = args.style_retry_threshold
    if args.no_style_retry:
        retry["enabled"] = False
    if args.max_prompt_tokens is not None and args.max_prompt_tokens <= 0:
        parser.error('--max-prompt-tokens must be positive')
    if args.max_style_retries is not None and not 0 <= args.max_style_retries <= 2**32 - 1:
        parser.error('--max-style-retries must be an unsigned 32-bit integer')
    fp_path = args.fingerprint if args.fingerprint.suffix else args.fingerprint.with_suffix('.json')
    if not fp_path.exists() and (ROOT / fp_path.name).exists():
        fp_path = ROOT / fp_path.name
    fingerprint = read_json(fp_path)
    status(f"Loaded fingerprint: {fp_path.name}")
    if not isinstance(fingerprint, dict):
        raise ValueError('Fingerprint must be a JSON object')
    markdown = args.inp.read_text(encoding='utf-8')
    status(f"Loaded input: {len(markdown.split())} words, {len(markdown.encode('utf-8'))} bytes")
    config_path = args.config or resolve_config(LLM_CONFIG_FILENAME)
    # Checked here so that the message names the user's file, not the temporary copy.
    base_settings = reference.load_config(config_path)
    config = read_config_json(config_path)
    roster_seed = None
    roster_suffix = ''
    if args.roster is not None:
        roster_seed = reference.parse_roster_seed(args.roster)
        roster_suffix = '_roster' + (str(roster_seed) if roster_seed is not None else '')
        roster_path = resolve_config(LLM_ROSTER_FILENAME).resolve()
        reference.load_llm_roster(roster_path, base_settings)
        config['roster_file'] = str(roster_path)
    else:
        config.pop('roster_file', None)
    if args.max_prompt_tokens is not None:
        config['max_prompt_tokens'] = args.max_prompt_tokens
    out = args.out or args.inp.with_suffix(args.inp.suffix + f'.styled{roster_suffix}.md')
    report = out.with_suffix(out.suffix + '.deviations.json')
    inputs = {path.resolve() for path in (args.inp, fp_path, config_path, private_config_path(config_path)) if path}
    if out.resolve() in inputs or report.resolve() in inputs:
        raise ValueError('Output artifacts must not overwrite input files or configuration')
    payload = {'fingerprint': fingerprint, 'markdown': markdown, 'roster_enabled': args.roster is not None}
    for key, value in (('person', args.person), ('fiction', args.fiction), ('author_name', args.author_name), ('perplexity', args.perplexity), ('variance_seed', abs(args.seed) if args.seed is not None else None), ('roster_seed', abs(roster_seed) if roster_seed is not None else None), ('max_retries', 0 if args.no_style_retry else args.max_style_retries)):
        if value is not None:
            payload[key] = value
    payload.update(tunables=tunables, debug=args.debug, perplexity=level)
    status(f'Applying {fp_path.name} to {args.inp.name}')
    with tempfile.TemporaryDirectory(prefix='stylometric-mcp-') as directory:
        runtime_config = Path(directory) / 'config.llm.json'
        if args.roster is not None and args.max_prompt_tokens is not None:
            roster = read_config_json(Path(config['roster_file']))
            entries = roster.get('roster') if isinstance(roster, dict) else roster
            entries = [dict(entry, max_prompt_tokens=args.max_prompt_tokens) if isinstance(entry, dict) else {'model': entry, 'max_prompt_tokens': args.max_prompt_tokens} if isinstance(entry, str) else entry for entry in entries]
            roster_path = Path(directory) / 'roster.json'
            roster_path.write_text(json.dumps(entries), encoding='utf-8')
            config['roster_file'] = str(roster_path)
        runtime_config.write_text(json.dumps(config), encoding='utf-8')
        special = '--roster' if args.roster is not None else '--max-prompt-tokens' if args.max_prompt_tokens is not None else '--debug' if args.debug else None
        with MCPClient(runtime_config, url=running_server(config_path, special)) as client:
            if not args.no_humanizer_guidelines:
                raw, _ = reference.load_general_guidelines()
                if raw:
                    rules = []
                    if not args.no_humanizer_llm_parse:
                        try:
                            rules = cached_guideline_rules(client, reference, raw, config, args.debug)
                        except Exception as exc:
                            status(f"Guideline parsing failed; using regex parser: {exc}")
                    if not rules:
                        rules = reference.normalize_humanizer_rules(reference.parse_humanizer_guidelines(raw), "regex")
                    rules, dropped = reference.filter_humanizer_rules(rules, fingerprint, reference.analyze_markdown_style(markdown), tunables, reference.load_local_spelling_rules(), reference.load_avoid_list())
                    payload["humanizer_rules"] = rules
                    status(f"Humanizer guidelines: {len(rules)} kept, {len(dropped)} dropped")
            result = client.call('apply', payload)
    if args.debug:
        print(json.dumps(result, ensure_ascii=False, indent=2), file=sys.stderr)
    final = result.get('final_markdown')
    if not isinstance(final, str) or not isinstance(result.get('deviations'), list):
        raise RuntimeError('Malformed apply result: missing Markdown or deviations')
    deviations = list(result['deviations'])
    deviations.extend(result.get('postprocess_changes', []))
    deviations.append({'rule_or_field': 'mcp_compliance', 'compliance': result.get('compliance'), 'style_match_probability': result.get('style_match_probability'), 'chunks': result.get('chunks'), 'chunk_models': result.get('chunk_models'), 'llm_usage': result.get('llm_usage')})
    if args.metrics:
        status('Computing input/output metrics using the reference metric functions...')
        weights = tunables.get('humanization_metrics', {}).get('weights', {})
        metrics = {}
        for label, value in (('input', markdown), ('output', final)):
            measured = reference.compute_humanization_metrics(value, fingerprint)
            measured.update(reference.compute_humanization_aggregate(measured.get('scores', {}), weights))
            metrics[label] = measured
            status(f'{label} humanization score: {measured.get("aggregate_score_100", "n/a")}')
        deviations.append({'rule_or_field': 'humanization_metrics', 'metrics': metrics})
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(final, encoding='utf-8')
    report.write_text(json.dumps(deviations, ensure_ascii=False, indent=2), encoding='utf-8')
    status(f'Wrote Markdown: {out}')
    status(f'Wrote deviations: {report}')
    status(f'Style compliance: {result.get("compliance", {}).get("score", "n/a")}')
    checks = result.get('checks') or {}
    if checks.get('sentences_to_compare'):
        status(f"Sentences to compare with the source: {checks['sentences_to_compare']}; see meaning_check in the deviations")
    if checks.get('banned_words_left'):
        status(f"Banned words left: {', '.join(checks['banned_words_left'])}")
    if checks.get('habits_removed'):
        status(f"Mostly removed: {', '.join(name.replace('_', ' ') for name in checks['habits_removed'])}")
    if checks.get('passages_kept'):
        status(f"Passages kept as they were: {checks['passages_kept']}")
    if args.verbose:
        status(f'Chunks: {result.get("chunks", "n/a")}; input/output words: {len(markdown.split())}/{len(final.split())}')
    if any(item.get('rule_or_field') == 'apply.chunk' for item in result['deviations'] if isinstance(item, dict)):
        status('Warning: one or more chunks could not be rewritten; inspect the deviations report.')
        return 1
    return 0


def run_show(argv):
    import show_fingerprint as viewer

    parser = argparse.ArgumentParser(prog='show_fingerprint_MCP.sh')
    parser.add_argument('fingerprint', type=Path)
    parser.add_argument('-o', '--out', type=Path)
    parser.add_argument('--open', action='store_true')
    args = parser.parse_args(argv)
    fingerprint = read_json(args.fingerprint)
    status(f"Loaded fingerprint: {args.fingerprint.name}")
    if not isinstance(fingerprint, dict):
        raise ValueError('Fingerprint must be a JSON object')
    # The server exposes fingerprint retrieval, but no HTML renderer. Stage the
    # input in a private, ephemeral store and retrieve it through the real MCP tool.
    # Render the returned object with the reference viewer for identical HTML.
    with tempfile.TemporaryDirectory(prefix='stylometric-mcp-show-') as directory:
        store = Path(directory)
        (store / 'dashboard.fingerprint.json').write_text(json.dumps(fingerprint, ensure_ascii=False), encoding='utf-8')
        config = store / 'config.llm.json'
        config.write_text('{}', encoding='utf-8')
        status("Prepared temporary fingerprint store")
        with MCPClient(config, store=store) as client:
            retrieved = client.call('get_fingerprint', {'guid': 'dashboard'})
            fingerprint = restore_key_order(retrieved, fingerprint)
            status("Fingerprint retrieved; original key ordering restored")
    status('Rendering MCP-retrieved fingerprint with the reference HTML renderer...')
    out = args.out or Path.cwd() / f'{fingerprint.get("profile_id", "fingerprint")}_dashboard.html'
    if out.resolve() == args.fingerprint.resolve():
        raise ValueError('Dashboard output must not overwrite the fingerprint')
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(viewer.render_dashboard(fingerprint, args.fingerprint, viewer.load_tunables()), encoding='utf-8')
    print(f'Wrote dashboard to: {out}')
    status(f"Dashboard written: {out.stat().st_size} bytes")
    if args.open:
        status("Opening dashboard in browser...")
        webbrowser.open(out.resolve().as_uri())
    return 0


def interrupted(signum, frame):
    raise KeyboardInterrupt


if __name__ == '__main__':
    signal.signal(signal.SIGTERM, interrupted)
    try:
        operation = sys.argv[1]
        raise SystemExit((run_apply if operation == 'apply' else run_show)(sys.argv[2:]))
    except KeyboardInterrupt:
        status('Interrupted.')
        raise SystemExit(130)
    except (OSError, ValueError, RuntimeError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
        status(f'Error: {exc}')
        raise SystemExit(1)
