# `inference-systems-lab` Package

Pure Python 3.12 + NumPy (`numpy>=1.24.0`, zero `torch`/`scipy` runtime dependencies).

## Package Layout

```text
code/
  pyproject.toml
  README.md
  src/inference_systems_lab/
    __init__.py          # Public API exports
    roofline.py          # Contract 1 KV-cache formulas, Roofline prefill/decode, B*, B_max, GEMV/GEMM probe
    radix_cache.py       # SGLang-style compressed Radix Tree KV cache + Contract 2 coding-agent benchmark
    speculative.py       # Exact Leviathan / DeepSeek-V3 MTP rejection sampling + chi-squared verification
    cli.py               # argparse CLI (roofline | radix | speculative | demo)
  tests/
    test_roofline.py
    test_radix_cache.py
    test_speculative.py
    test_cli.py
```

## Running Tests

```bash
pytest -v
```

`pyproject.toml` sets `pythonpath = ["src"]`, so `pytest` works directly from `code/` without editable installation.

## CLI Usage

```bash
# End-to-end fast CPU demo of all 3 modules
PYTHONPATH=src python -m inference_systems_lab.cli demo

# Individual subcommands with optional JSON / Markdown report export
PYTHONPATH=src python -m inference_systems_lab.cli roofline --hw h100_sxm --seq-len 4096 --json-out /tmp/roofline.json
PYTHONPATH=src python -m inference_systems_lab.cli radix --sessions 4 --turns 8 --capacity 8192 --md-out /tmp/radix.md
PYTHONPATH=src python -m inference_systems_lab.cli speculative --vocab-size 6 --k 3 --samples 6000

# Replay external Contract 2 JSON/JSONL prompt traces (e.g., from topics/coding-agents/v2/)
PYTHONPATH=src python -m inference_systems_lab.cli radix --trace-file path/to/traces.json
```
