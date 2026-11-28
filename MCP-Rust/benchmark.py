#!/usr/bin/env python3
"""Development-only benchmark of equivalent Rust and Python scoring workloads."""
import argparse
import hashlib
import json
import platform
import random
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import apply_fingerprint as python_impl


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--runs', type=int, default=15)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--binary', type=Path, default=ROOT / 'MCP-Rust/target/release/stylometric-mcp')
    args = parser.parse_args()
    if args.runs < 1:
        parser.error('--runs must be positive')
    binary = str(args.binary.resolve())
    rng = random.Random(7)
    words = 'system review code quality the a of and function clear reader document test reasoning because however therefore simple small tool'.split()
    sentences = [' '.join(rng.choice(words) for _ in range(rng.randint(6, 22))).capitalize() + '.' for _ in range(1200)]
    corpus = '\n\n'.join(' '.join(sentences[i:i+5]) for i in range(0, 1200, 5))
    reference = '\n\n'.join(' '.join(sentences[i:i+5]) for i in range(0, 300, 5))
    fingerprint = {'measurements': python_impl.compute_measurements(reference), 'targets': {}, 'validators': {}}
    request = {'jsonrpc': '2.0', 'id': 1, 'method': 'tools/call', 'params': {'name': 'rate', 'arguments': {'text': corpus, 'fingerprint': fingerprint}}}
    payload = json.dumps(request) + '\n'

    def score(response):
        result = json.loads(response)['result']
        if result.get('isError'):
            raise RuntimeError(result)
        return result['structuredContent']['compliance']['score']

    with tempfile.TemporaryDirectory(prefix='stylometric-bench-') as cwd:
        def cold():
            return score(subprocess.run([binary, 'serve'], input=payload, text=True, capture_output=True, check=True, timeout=30, cwd=cwd).stdout)

        process = subprocess.Popen([binary, 'serve'], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1, cwd=cwd)
        try:
            def send(request):
                process.stdin.write(json.dumps(request) + '\n')
                process.stdin.flush()
                return process.stdout.readline()

            init = json.loads(send({'jsonrpc': '2.0', 'id': 0, 'method': 'initialize', 'params': {'protocolVersion': '2025-11-25', 'capabilities': {}, 'clientInfo': {'name': 'benchmark', 'version': '1'}}}))
            assert 'result' in init
            process.stdin.write(json.dumps({'jsonrpc': '2.0', 'method': 'notifications/initialized'}) + '\n')
            process.stdin.flush()
            def warm():
                return score(send(request))

            py_score = python_impl.compute_style_compliance(fingerprint, corpus)['score']
            rust_score = cold()
            warm_score = warm()
            operations = {
                'python_measurement': lambda: python_impl.compute_measurements(corpus),
                'python_compliance': lambda: python_impl.compute_style_compliance(fingerprint, corpus),
                'rust_cold_rate': cold,
                'rust_persistent_rate': warm,
                'rust_version': lambda: subprocess.run([binary, '--version'], capture_output=True, check=True, timeout=30),
                'python_import': lambda: subprocess.run([sys.executable, '-c', 'import apply_fingerprint'], cwd=ROOT, capture_output=True, check=True, timeout=30),
            }
            samples = {name: [] for name in operations}
            for operation in operations.values():
                operation()
            for _ in range(args.runs):
                for name, operation in operations.items():
                    start = time.perf_counter_ns()
                    operation()
                    samples[name].append((time.perf_counter_ns() - start) / 1e6)
        finally:
            process.stdin.close()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
    results = {name: {'median_ms': statistics.median(values), 'min_ms': min(values), 'max_ms': max(values), 'raw_ms': values} for name, values in samples.items()}
    parity = abs(py_score-rust_score) <= 1e-9 and abs(py_score-warm_score) <= 1e-9
    report = {'platform': platform.platform(), 'python': sys.version, 'runs': args.runs, 'corpus_words': len(corpus.split()), 'corpus_sha256': hashlib.sha256(corpus.encode()).hexdigest(), 'fingerprint_sha256': hashlib.sha256(json.dumps(fingerprint, sort_keys=True).encode()).hexdigest(), 'binary_sha256': hashlib.sha256(Path(binary).read_bytes()).hexdigest(), 'binary_bytes': Path(binary).stat().st_size, 'scores': {'python': py_score, 'rust_cold': rust_score, 'rust_persistent': warm_score}, 'parity': parity, 'timings': results, 'cold_speedup': results['python_compliance']['median_ms']/results['rust_cold_rate']['median_ms'], 'persistent_speedup': results['python_compliance']['median_ms']/results['rust_persistent_rate']['median_ms']}
    output = json.dumps(report, indent=2) + '\n'
    print(output, end='')
    if args.output:
        args.output.write_text(output)
    return 0 if parity else 1


if __name__ == '__main__':
    sys.exit(main())
