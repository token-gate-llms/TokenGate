# Changelog

## v0.2.0 (2026-12-09)

TokenGate v0.2.0 brings learned context selection to vLLM for the released
Qwen3-1.7B and Qwen3.5-2B checkpoints.

- Continuous batching for requests with different original and retained sequence lengths
- A dedicated tiled prefill kernel, with paged attention for decoding
- A [setup guide and inference example](docs/vllm.md) with pinned vLLM and checkpoint revisions
- An [interactive notebook](examples/inference-vllm.ipynb) for inference, accuracy, latency, and request-throughput comparisons
- C++20 build flags for the optional reference attention kernel, supporting the notebook's PyTorch 2.14 environment

The serving examples require Linux and an Ampere or newer NVIDIA GPU. We used
an A100 80 GB for the 32K-token workload. The documented configuration uses
eager execution with prefix caching, chunked prefill, and asynchronous
scheduling disabled.

The vLLM extension remains a separate dependency. Its installation instructions and
the benchmark notebook are maintained here in TokenGate.
