# SGLang runtime (generic, config-driven)
Separate venv — never install into vLLM's `.venv` (torch/CUDA pins conflict):

    uv venv --python 3.12 .venv-sglang
    uv pip install --python .venv-sglang/bin/python -r runtimes/sglang/requirements.txt \
      --index-strategy unsafe-best-match --prerelease=allow
    sudo apt-get install -y libnuma1   # sgl-kernel needs libnuma.so.1
    # torchaudio CUDA-match fix (torch cu13 vs cu128 build):
    uv pip install --python .venv-sglang/bin/python --reinstall-package torchaudio \
      torchaudio --index-url https://download.pytorch.org/whl/cu130 \
      --index-strategy unsafe-best-match

Run (from repo root):

    .venv-sglang/bin/python runtimes/sglang/serve.py \
      --config runtimes/sglang/configs/qwen3.5-0.8b.yaml \
      --prompt "What is 2+2?"

## Status: WORKS (Oct 2026)

`sglang[srt]==0.5.21` serves qwen3.5-0.8b natively
(`srt/models/qwen3_5.py`) with `attention_backend: triton` (0.5.2 had no
qwen3_5 support at all). Measured on RTX 4060 8GB, same prompt/128 tokens:
steady-state ~0.9s (~140 tok/s) vs vLLM ~1.2s (~100 tok/s). First generate
is slower (triton/CUDA-graph warmup inside the call) — always compare run1+.
