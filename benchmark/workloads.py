"""Build repeatable prompt and output-limit workloads.

YAML means YAML Ain't Markup Language.
Prompt repetition changes text length. It does not measure model tokens.

Flow: Read workload mapping → Check fields → Select seeded prompts → Expand explicit
repetitions → Return request cases
"""

from pathlib import Path
import random

import yaml

SIMPLE_PROMPTS: list[str] = [
    "What is 2+2?",
    "What is the capital of France?",
    "Name one primary color.",
    "What is 10 minus 4?",
    "Who wrote Romeo and Juliet?",
]

MEDIUM_PROMPTS: list[str] = [
    "Explain in two sentences why the sky is blue.",
    "A train goes 60 km/h for 2.5 hours. How far does it travel? Show steps.",
    "Summarize the difference between CPU and GPU in three bullet points.",
    "If a store gives 20% off a $50 item, what is the final price? Explain.",
    "Rewrite this in a formal tone: 'hey, send me the file asap'.",
]

WORKLOADS: dict[str, list[str]] = {
    "simple": SIMPLE_PROMPTS,
    "medium": MEDIUM_PROMPTS,
}

_NAMES = {*WORKLOADS, "short", "long", "mixed", "repeated_prefix", "unique_prefix"}
_FIELDS = {"name", "count", "max_tokens", "priority", "prompt_repeat", "prompts", "prefix"}


def _checked(workload: dict) -> dict:
    """Check workload fields and supply explicit defaults.

    Flow: Mapping supplied → Check field names → Apply defaults → Check types and limits
    → Return checked mapping
    """
    if not isinstance(workload, dict) or set(workload) - _FIELDS:
        raise ValueError("workload must contain supported fields only")
    cfg = {"name": "simple", "count": 20, "max_tokens": 64, "priority": 1, **workload}
    if not isinstance(cfg["name"], str) or cfg["name"] not in _NAMES:
        raise ValueError("unsupported workload name")
    cfg.setdefault("prompt_repeat", 32 if cfg["name"] == "long" else 1)
    for name, minimum, maximum in [("count", 1, 100_000), ("max_tokens", 1, 100_000),
                                    ("priority", 0, 2), ("prompt_repeat", 1, 10_000)]:
        value = cfg[name]
        if type(value) is not int or not minimum <= value <= maximum:
            raise ValueError(f"{name} must be an integer from {minimum} to {maximum}")
    if "prompts" in cfg:
        prompts = cfg["prompts"]
        if not isinstance(prompts, list) or not prompts or any(
            not isinstance(prompt, str) or not prompt.strip() for prompt in prompts
        ):
            raise ValueError("prompts must contain nonempty text")
        if any(len(prompt) > 100_000 for prompt in prompts):
            raise ValueError("each prompt must contain at most 100000 characters")
        cfg["prompts"] = list(prompts)
    if "prefix" in cfg and (not isinstance(cfg["prefix"], str) or not cfg["prefix"].strip()):
        raise ValueError("prefix must contain nonempty text")
    return cfg


def load_workload(path: str | Path) -> dict:
    """Read a workload file and check its mapping.

    Flow: File path supplied → Read YAML → Check mapping → Return workload
    """
    if not isinstance(path, (str, Path)) or not str(path):
        raise ValueError("path must identify a workload file")
    with Path(path).open(encoding="utf-8") as stream:
        return _checked(yaml.safe_load(stream))


def build_cases(workload: dict, seed: int) -> list[dict]:
    """Build request cases with seeded prompt selection and explicit text repetition.

    Flow: Workload and seed supplied → Check inputs → Select prompts → Add prefix and
    repetitions → Select output limits → Return cases
    """
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    cfg = _checked(workload)
    rng = random.Random(seed)
    prompts = cfg.get("prompts", WORKLOADS.get(cfg["name"], MEDIUM_PROMPTS if cfg["name"] == "long" else SIMPLE_PROMPTS))
    prefix = cfg.get("prefix", "Read the following context before answering. " * 16)
    cases = []
    total_characters = 0
    for index in range(cfg["count"]):
        repetitions = cfg["prompt_repeat"]
        if cfg["name"] == "mixed":
            repetitions *= rng.choice([1, 8, 32])
        source = rng.choice(prompts)
        if (len(source) + 1) * repetitions + len(prefix) + 40 > 100_000:
            raise ValueError("expanded prompt exceeds 100000 characters")
        prompt = "\n".join([source] * repetitions)
        group = None
        if cfg["name"] == "repeated_prefix":
            prompt = prefix + "\n" + prompt
            group = "shared"
        elif cfg["name"] == "unique_prefix":
            group = f"unique-{rng.getrandbits(128):032x}"
            prompt = group + "\n" + prefix + "\n" + prompt
        total_characters += len(prompt)
        if total_characters > 10_000_000:
            raise ValueError("workload exceeds 10000000 prompt characters")
        cases.append({"case_id": f"case-{index:06d}", "prompt": prompt,
                      "max_tokens": rng.choice([min(16, cfg["max_tokens"]), cfg["max_tokens"]])
                      if cfg["name"] == "mixed" else cfg["max_tokens"],
                      "priority": cfg["priority"], "prefix_group": group})
    return cases
