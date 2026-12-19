# TokenGate roadmap

We want to make long-context inference blazingly fast on the models you use
every day! Here’s what’s next for TokenGate and where we’d love your input.

## New Models

Checkmarks show which models we’ve tested with [our vLLM extension](docs/vllm.md).
The others are candidates for future support!

### Qwen

- [x] [Qwen3-1.7B](benchmarks/configs/vllm_niah_qwen3.yaml)
- [x] [Qwen3.5-2B](benchmarks/configs/vllm_niah_qwen3_5.yaml)
- [ ] Qwen3-4B-Instruct-2507
- [ ] Qwen3-8B
- [ ] Qwen3.5-9B
- [ ] Qwen3.6-27B

### Llama

- [ ] Llama 3.1-8B-Instruct

### Gemma

- [ ] Gemma 4 26B A4B


Which model should we support next?
[Browse model requests](https://github.com/token-gate-llms/TokenGate/issues?q=is%3Aissue+in%3Atitle+%22Model+support%22)
or [request support for a new model](https://github.com/token-gate-llms/TokenGate/issues/new?template=model_support.yml).

## Integrations

### vLLM

- [ ] Support [chunked prefill](https://docs.vllm.ai/en/stable/configuration/optimization/#chunked-prefill)
  so other requests can keep generating tokens while we process a long prompt

### LOTUS

- [ ] Add a fine-tuning API to [LOTUS](https://github.com/lotus-data/lotus)
  so you can train a TokenGated Language Model on labeled examples from a DataFrame

### Fine-tuning libraries

- [ ] Explore how to train the gate and LoRA adapters together with
  [Hugging Face TRL](https://huggingface.co/docs/trl/en/sft_trainer)
- [ ] Explore how to adapt existing [torchtune recipes](https://github.com/meta-pytorch/torchtune/tree/main/recipes)
  for TokenGated Language Models

## Core

### Installation and development

- [ ] Publish TokenGate on PyPI so you can install it without cloning the repository
- [ ] Add a [Pixi](https://pixi.prefix.dev/latest/) environment so contributors
  can run the tests with the same dependencies

## Longer-term research

- **KV cache reuse.** Can we reuse a document’s key-value cache across
  questions while letting the gate select different token states for each one?

## Applications

- **Decision models.** Explore how TokenGate could help models like
  [Jev](https://typesafe.ai/blog/introducing-system-one-models-and-jev)
  answer several questions about the same long document
- **Agent memory.** Help a coding agent follow instructions you gave it
  at the start of a long session
- **Agent trace analysis.** Use a [LOTUS filter](https://lotus-ai.readthedocs.io/en/latest/sem_filter.html)
  to find runs where an agent ignored a failing test
