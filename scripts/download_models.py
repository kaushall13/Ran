"""Download Qwen3.5 weights into models/qwen/."""
from __future__ import annotations

MODELS = {
    "qwen3.5-0.8b": "Qwen/Qwen3.5-0.8B",
    "qwen3.5-2b": "Qwen/Qwen3.5-2B",
    "qwen3.5-4b": "Qwen/Qwen3.5-4B",
}

TARGETS = {
    "qwen3.5-0.8b": "models/qwen/qwen3.5-0.8b",
    "qwen3.5-2b": "models/qwen/qwen3.5-2b",
    "qwen3.5-4b": "models/qwen/qwen3.5-4b",
}


def main() -> None:  # pragma: no cover - network + disk heavy
    from huggingface_hub import snapshot_download

    for name, repo in MODELS.items():
        snapshot_download(repo_id=repo, local_dir=TARGETS[name])


if __name__ == "__main__":
    main()
