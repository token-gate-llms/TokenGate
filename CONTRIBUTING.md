# Contributing to TokenGate

## Before you start

Check the [roadmap](ROADMAP.md) and [search existing issues](https://github.com/token-gate-llms/TokenGate/issues?q=is%3Aissue).
If you’d like to work on an issue, leave a comment describing what you plan to
implement or test.

- [Request model support](https://github.com/token-gate-llms/TokenGate/issues/new?template=model_support.yml) to tell us which checkpoint you’d like to train or serve
- [Suggest a feature](https://github.com/token-gate-llms/TokenGate/issues/new?template=feature_request.md) for other improvements
- [Report a bug](https://github.com/token-gate-llms/TokenGate/issues/new?template=bug_report.md) if something doesn’t work as documented

## Setup

TokenGate requires Python 3.10 or newer and PyTorch 2.9 or newer. To get started:

```bash
git clone https://github.com/token-gate-llms/TokenGate && cd TokenGate
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[train]"
```

For CPU tests, use `uv pip install --torch-backend=cpu -e '.[benchmark]' pytest` instead.
For CUDA training, you can build the fast attention kernel with
`python kernels/fa2bias/build.py` (requires `nvcc`). Without it, inference
falls back to FlexAttention; training needs `attn_backend="flex"`.

## Linting

Run Ruff from the repository root:

```bash
uvx ruff@0.17.8 check .
```

It checks the `E4`, `E7`, `E9` and `F` rules. Some rules that the existing code breaks are ignored in `pyproject.toml`. To see those violations too, run:

```bash
uvx ruff@0.17.8 check . --select E4,E7,E9,F
```

GitHub Actions runs the first command on every pull request. 

## Tests

Tests live under `tests/`, grouped by subsystem. Run each script as a module
from the repository root. These suites run on CPU:

```bash
python -m tests.training.test_trainer_api
python -m tests.training.test_swa_precision
python -m tests.gate.test_split_gate_layer
python -m tests.gate.test_gate_branch_graph
python -m tests.inference.test_inference_api
python -m tests.inference.test_prefill_memory
```

Benchmark regressions live in `tests/benchmarks/`; padding regressions live
in `tests/inference/`. Run these with pytest:

```bash
python -m pytest tests/benchmarks tests/inference/test_prefill_padding.py -q
```

Some tests download public Qwen configs or tokenizers from Hugging Face.
The remaining suites need CUDA, model weights, or prepared data; each script
describes its requirements. For example, these test the released demos:

```bash
python -m tests.examples.test_niah_demo
python -m tests.examples.test_biodexr_demo
```

Performance benchmarks live in `benchmarks/`.

GitHub Actions runs these CPU suites on Python 3.10 and 3.12 for every PR.
Add new CPU suites to `.github/workflows/tests.yml`. GPU suites run manually.

To block failing merges, a repository administrator must require the **Tests**
check on `main` in GitHub's branch protection or rulesets. Require pull requests
and up-to-date branches (or a merge queue); disable bypasses if the rule should
apply to everyone.

## Contributions

- Keep each PR focused and include the relevant test results.
- Raise clear errors for invalid configuration. Inference's documented
  attention fallback should warn.
- Keep code in `tokengate/` and prepared data in `datasets/`. Run dataset
  preparation scripts by path; leave generated stores out of Git.
- Keep `datasets/` without an `__init__.py`: making it a Python package would
  shadow the Hugging Face library.
