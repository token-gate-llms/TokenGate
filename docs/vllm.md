# Serve TokenGate with vLLM

This example uses the released Qwen3-1.7B checkpoint to answer one question
about a 32K-token document, with learned context selection and tiled prefill.
The [benchmark notebook](../examples/inference-vllm.ipynb) also supports
Qwen3.5-2B and compares latency, throughput, and accuracy across retention budgets.

## Install and download the checkpoint

You'll need Linux, Git, [uv](https://docs.astral.sh/uv/getting-started/installation/),
curl, and an idle Ampere or newer NVIDIA GPU with a compatible CUDA driver
and toolkit (`nvcc`), plus a C++ compiler. We used an A100 80 GB for this workload.

Run these commands from a directory where you keep your checkouts. They create
`tokengate-vllm` with its own Python 3.12 environment, then download and export
the base model, trained gate, and paired adapter.

```bash
# Install the TokenGate vLLM extension.
git clone --branch lgs/tokengate \
    https://github.com/luis-gasparschroeder/vllm.git tokengate-vllm
cd tokengate-vllm
git checkout 27b09ea73246000f37a6700f72c396c9c2e1abd9

uv venv --python 3.12
source .venv/bin/activate
VLLM_USE_PRECOMPILED=1 uv pip install --torch-backend=auto -e . huggingface_hub

# Download the base model and its trained gate and adapter.
hf download Qwen/Qwen3-1.7B \
    --revision 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e \
    --local-dir models/qwen3-base

hf download liana313/tokengate-niah-qwen3-1.7b \
    gate_step3000.pt lora_step3000.pt \
    --revision af6ce997a12dfd956a8d057917e1ecc24adf81d5 \
    --local-dir models/qwen3-gate

# Prepare the vLLM checkpoint once.
python tools/export_token_gate.py \
    --base models/qwen3-base \
    --gate models/qwen3-gate/gate_step3000.pt \
    --adapter models/qwen3-gate/lora_step3000.pt \
    --output models/qwen3-tokengate

# Download the example inputs.
curl -fL \
    https://raw.githubusercontent.com/token-gate-llms/TokenGate/f4fa36fd84556881fedc9bc2fe8df98c65609e74/examples/data/niah_32k_samples.jsonl \
    -o examples.jsonl
```

## Run one inference

Save this script as `infer.py` in the `tokengate-vllm` directory. It retains up
to 2,048 document tokens, plus the question and instructions outside the
prunable span.

```python
import json

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.renderers.token_gate import tokenize_span


def main():
    model = "models/qwen3-tokengate"
    tokenizer = AutoTokenizer.from_pretrained(model, use_fast=True)

    with open("examples.jsonl") as f:
        sample = json.loads(next(f))

    document = sample["body"].lstrip("\n")
    question = sample["question"]
    message = (
        "Answer the question using only the document below. "
        "Keep your answer short and direct.\n\n"
        f"Question: {question}\n\nDocument:\n{document}\n\nAnswer:"
    )
    text = tokenizer.apply_chat_template(
        [{"role": "user", "content": message}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )

    start = text.index(document)
    prompt, gate_args = tokenize_span(
        tokenizer, text,
        span_start=start, span_end=start + len(document),
        keep_tokens=2048,
    )

    llm = LLM(
        model=model,
        dtype="bfloat16",
        attention_config={"token_gate_prefill_backend": "tiled"},
        enforce_eager=True,
        max_model_len=32768,
        max_num_batched_tokens=32768,
        max_num_scheduled_tokens=32768,
        max_num_seqs=1,
        long_prefill_token_threshold=0,
        async_scheduling=False,
        enable_prefix_caching=False,
        enable_chunked_prefill=False,
        gpu_memory_utilization=0.8,
    )
    sampling = SamplingParams(
        temperature=0, max_tokens=64, extra_args=gate_args,
    )
    answer = llm.generate(prompt, sampling)[0].outputs[0].text
    print(f"Question: {question}\nAnswer: {answer}")


if __name__ == "__main__":
    main()
```

Use `nvidia-smi` to check GPU availability. With the virtual environment active,
run these commands from `tokengate-vllm`. Replace `0` with your idle GPU's index
if needed.

```bash
# Select GPU 0.
export CUDA_VISIBLE_DEVICES=0

# Enable the vLLM model runner required by TokenGate.
export VLLM_USE_V2_MODEL_RUNNER=1

python infer.py
```

The question is “What is the best thing to do in San Francisco?” The expected
answer is “eat a sandwich and sit in Dolores Park on a sunny day.”

`token_gate_prefill_backend="tiled"` selects tiled prefill. `keep_tokens=2048`
sets the retention budget for the document. Try another budget, or provide
your own document and question.

For both supported models, full accuracy tests, and continuous-batching
benchmarks, use the [notebook](../examples/inference-vllm.ipynb).
