# TokenGate roadmap

We want to make long-context inference blazingly fast on the models you use
every day! Here’s what’s next for TokenGate and where we’d love your input.

## New Models

With [our vLLM extension](docs/vllm.md), you can serve TokenGated Language
Models based on Qwen3-1.7B and Qwen3.5-2B. Which model should we support next?

### Community requests

- Try [Gemma 4 26B A4B (FP8)](https://huggingface.co/RedHatAI/gemma-4-26B-A4B-it-FP8-dynamic)
  with our vLLM extension to see whether TokenGate reduces prefill time

[Browse model requests](https://github.com/token-gate-llms/TokenGate/issues?q=is%3Aissue+in%3Atitle+%22Model+support%22)
or [request support for a new model](https://github.com/token-gate-llms/TokenGate/issues/new?template=model_support.yml).

## Integrations

### vLLM

- [ ] Support [chunked prefill](https://docs.vllm.ai/en/stable/configuration/optimization/#chunked-prefill)
  so we can process a long prompt across several scheduling steps while other
  requests continue generating tokens

## Core

### Python package

- [ ] Publish TokenGate on PyPI so you can install it without cloning the repository
