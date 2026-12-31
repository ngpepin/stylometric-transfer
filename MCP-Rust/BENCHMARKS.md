# Benchmarks - Rust vs Python

These figures predate the author profile added in December 2026. They cover the original scoring, which fingerprints without a profile still use; scoring with a profile has not been benchmarked.

## Verified measurements: November 27, 2026

These measurements supersede the November 9 claims. Original raw timings and the original LLM-produced fingerprint were unavailable.

Host: Intel Core i7-13800H, x86-64 Linux, 12 online logical CPUs, shared host without isolation. Rust 1.95.0 release build; Python 3.10.12. Corpus: 16,923 words, 240 paragraphs, 1,200 sentences, 20-word vocabulary, random seed 7. Corpus SHA-256: `b3efdaf1beeb9d589e89089da35bdc1dd8e9fc3defbff5c63534af0eeb982934`. Reference: Python measurements of the first 300 sentences, grouped into five-sentence paragraphs, empty targets and validators. Fifteen runs per operation after warm-up. No LLM calls.

| Operation | Median (ms) | Min (ms) | Max (ms) |
| --- | ---: | ---: | ---: |
| Python measurement alone | 108.919 | 107.813 | 121.588 |
| Python compliance including measurement | 108.278 | 107.349 | 110.630 |
| Rust rate including spawn | 26.381 | 25.239 | 28.485 |
| Rust persistent stdio rate | 23.938 | 22.939 | 34.564 |
| Rust version command | 1.119 | 1.043 | 1.273 |
| Python import | 82.288 | 80.822 | 90.936 |

**Cold Rust vs warm Python: 4.10x speedup.** Persistent MCP: approximately 4.52x; that separate test used the first 300 sentences in one paragraph rather than five-sentence paragraphs.

The old 8x claim double-counted Python measurement, which is already performed by compute_style_compliance. Startup proxies are not full MCP initialization measurements. Both implementations returned exactly 0.9300678619271098 on the direct comparison fixture; this does not establish general parity.

The release executable was 4,827,488 bytes (4.83 MB decimal, 4.60 MiB), dynamically linked to libc, libm, libgcc_s and the Linux loader. No comparable deployed Python size or peak-memory measurement was taken. No live inference, concurrency or authorship accuracy claim is made.

## Reproduce

From the repository root:

```bash
cargo build --manifest-path MCP-Rust/Cargo.toml --release --offline --locked
python3 MCP-Rust/benchmark.py --runs 15
```

The development-only benchmark generates a deterministic corpus and reference, checks scoring parity, and reports raw timings. It is not a Rust runtime dependency. New runs use the same reference for both Rust modes. These historical figures predate subsequent feature work; rerun before making new performance claims.

A second baseline run using the checked-in script and identical references for all three scoring paths returned 109.699 ms Python, 26.286 ms cold Rust, and 23.755 ms persistent Rust (4.17x and 4.62x). All three scores matched exactly. Full raw timings and hashes: `benchmarks/2026-11-27-baseline.json`.

## Expanded Rust implementation

The final feature-port benchmark measured 113.644 ms Python compliance, 35.859 ms cold Rust rate, and 26.452 ms persistent Rust rate: 3.17x cold and 4.30x persistent. The compliance score remained exactly 0.9300678619271098 across all three paths. Binary size: 5,273,384 bytes. The added lexical inventories and entity filtering introduce additional work. The earlier baseline is retained for comparison, not as a claim about the expanded build. Raw data: `benchmarks/2026-11-27-updated.json`.
