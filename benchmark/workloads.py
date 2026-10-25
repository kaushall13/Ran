"""Build repeatable prompt and output-limit workloads.

YAML means YAML Ain't Markup Language.
Prompt repetition changes text length. It does not measure model tokens.

Flow: Read workload mapping → Check fields → Select explicit cases or seeded prompts →
Expand bounded text repetitions → Return request cases in the selected order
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
        value = yaml.safe_load(stream)
    return {"cases": explicit_cases(value)} if isinstance(value, dict) and "cases" in value else _checked(value)


def build_cases(workload: dict, seed: int) -> list[dict]:
    """Build ordered explicit cases or select seeded prompts with bounded text repetition.

    Flow: Workload and seed supplied → Check inputs → Select explicit cases or seeded prompts →
    Add prefixes and repetitions → Keep or select output limits → Return cases
    """
    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    if isinstance(workload, dict) and "cases" in workload:
        return explicit_cases(workload)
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


def build_stress_variants(cases: list[dict], seed: int,
                          variants_per_case: int = 128) -> list[dict]:
    """Build a bounded, seeded set of unique prompt cases.

    Flow: Checked cases and seed supplied → Check limits → Add unique markers → Shuffle with seed → Return cases
    """
    if not isinstance(cases, list) or not cases or len(cases) > 10_000:
        raise ValueError("cases must contain 1 to 10000 entries")
    if type(seed) is not int or not 0 <= seed <= 2**32 - 1:
        raise ValueError("seed must be an integer from zero to 4294967295")
    if type(variants_per_case) is not int or not 1 <= variants_per_case <= 1000:
        raise ValueError("variants_per_case must be from 1 to 1000")
    result = []
    identities = set()
    for case in cases:
        if (not isinstance(case, dict) or not isinstance(case.get("case_id"), str)
                or not isinstance(case.get("prompt"), str)):
            raise ValueError("each case must contain a text identity and prompt")
        order = list(range(variants_per_case))
        random.Random(seed ^ len(result) ^ len(case["case_id"])).shuffle(order)
        for variant in order:
            identity = f"{case['case_id']}-v{variant:04d}"
            if identity in identities:
                raise ValueError("stress variant identities must be unique")
            identities.add(identity)
            prompt = f"[variant {seed:08x}-{len(result):06d}]\n{case['prompt']}"
            if len(prompt) > 100_000:
                raise ValueError("stress variant prompt exceeds 100000 characters")
            result.append({**case, "case_id": identity, "prompt": prompt})
            if len(result) > 100_000:
                raise ValueError("stress workload exceeds 100000 variants")
    if sum(len(case["prompt"]) for case in result) > 10_000_000:
        raise ValueError("stress workload exceeds 10000000 prompt characters")
    return result


def explicit_cases(workload: dict) -> list[dict]:
    """Check named cases and expand their explicit text in the supplied order.

    Repetition changes text length. It does not measure tokens.
    Flow: Case mapping supplied → Check fields and identities → Expand prefix and prompt → Return ordered cases
    """
    if set(workload) != {"cases"} or not isinstance(workload["cases"], list) or not 1 <= len(workload["cases"]) <= 100_000:
        raise ValueError("explicit workload must contain a nonempty cases list only")
    result, identities, total = [], set(), 0
    allowed = {"case_id", "prompt", "max_tokens", "priority", "prefix_group", "prefix", "prefix_repeat", "prompt_repeat"}
    for case in workload["cases"]:
        if not isinstance(case, dict) or set(case) - allowed:
            raise ValueError("explicit case contains unsupported fields")
        identity = case.get("case_id")
        if not isinstance(identity, str) or not identity.strip() or len(identity) > 100 or identity in identities:
            raise ValueError("case_id must contain unique text with at most 100 characters")
        identities.add(identity)
        for field in ("prompt", "prefix"):
            if field == "prefix" and field not in case:
                continue
            if not isinstance(case.get(field), str) or not case[field].strip():
                raise ValueError(f"{field} must contain nonempty text")
        for field, default, maximum in (("max_tokens", None, 100_000), ("priority", 1, 2),
                                        ("prompt_repeat", 1, 10_000), ("prefix_repeat", 1, 10_000)):
            value = case.get(field, default)
            if type(value) is not int or not (0 if field == "priority" else 1) <= value <= maximum:
                raise ValueError(f"invalid explicit case {field}")
        if "prefix_repeat" in case and "prefix" not in case:
            raise ValueError("prefix_repeat requires prefix")
        group = case.get("prefix_group")
        if group is not None and (not isinstance(group, str) or not group.strip()):
            raise ValueError("prefix_group must contain text or null")
        length = (len(case["prompt"]) + 1) * case.get("prompt_repeat", 1)
        length += (len(case.get("prefix", "")) + 1) * case.get("prefix_repeat", 1)
        if length > 100_000 or total + length > 10_000_000:
            raise ValueError("expanded explicit workload exceeds character limits")
        prompt = "\n".join([case["prompt"]] * case.get("prompt_repeat", 1))
        if "prefix" in case:
            prompt = "\n".join([case["prefix"]] * case.get("prefix_repeat", 1)) + "\n" + prompt
        total += len(prompt)
        result.append({"case_id": identity, "prompt": prompt, "max_tokens": case["max_tokens"],
                       "priority": case.get("priority", 1), "prefix_group": group})
    return result
