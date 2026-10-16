# vLLM runtime (generic, config-driven)
Run in WSL2 (GPU is not reachable from native Windows Python):

    wsl python3 runtimes/vllm/serve.py \
      --config runtimes/vllm/configs/qwen3.5-0.8b.yaml \
      --prompt "What is 2+2?"

Or via Docker server (Phase 2):

    docker compose -f runtimes/vllm/docker-compose.vllm.yml up
