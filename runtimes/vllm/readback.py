"""Read bounded scheduler settings from a live vLLM process."""
from pathlib import Path
import math


def read_vllm_scheduler_settings(
    process_id: int, proc_root: str | Path = "/proc", maximum_bytes: int = 65536,
) -> dict:
    """Return one live value for each required native scheduler option."""
    if type(process_id) is not int or process_id <= 0:
        raise ValueError("engine process identity must be a positive integer")
    if type(maximum_bytes) is not int or not 1 <= maximum_bytes <= 1024 * 1024:
        raise ValueError("maximum_bytes must be from 1 to 1048576")
    path = Path(proc_root) / str(process_id) / "cmdline"
    with path.open("rb") as stream:
        raw = stream.read(maximum_bytes + 1)
    if len(raw) > maximum_bytes:
        raise ValueError("engine command line exceeds the size limit")
    arguments = [item.decode("utf-8", errors="strict") for item in raw.split(b"\0") if item]

    def integer_argument(name: str) -> int:
        values = []
        for index, item in enumerate(arguments):
            if item == name and index + 1 < len(arguments):
                values.append(arguments[index + 1])
            elif item.startswith(name + "="):
                values.append(item.partition("=")[2])
        if len(values) != 1:
            raise ValueError(f"engine command line must contain one {name} value")
        try:
            value = int(values[0])
        except ValueError as error:
            raise ValueError(f"engine {name} value must be an integer") from error
        if value <= 0:
            raise ValueError(f"engine {name} value must be positive")
        return value

    toggles = [item for item in arguments if item in (
        "--enable-chunked-prefill", "--no-enable-chunked-prefill")]
    if len(toggles) != 1:
        raise ValueError("engine command line must contain one chunked-prefill toggle")
    settings = {
        "max_num_seqs": integer_argument("--max-num-seqs"),
        "max_num_batched_tokens": integer_argument("--max-num-batched-tokens"),
        "enable_chunked_prefill": toggles[0] == "--enable-chunked-prefill",
    }
    if settings["max_num_batched_tokens"] < settings["max_num_seqs"]:
        raise ValueError("engine token budget is below its sequence capacity")
    return settings


def read_vllm_cache_metrics_settings(
    process_id: int, proc_root: str | Path = "/proc", maximum_bytes: int = 65536,
) -> dict:
    """Return one exact cache-metrics flag pair from an owned vLLM process."""
    if type(process_id) is not int or process_id <= 0:
        raise ValueError("engine process identity must be a positive integer")
    if type(maximum_bytes) is not int or not 1 <= maximum_bytes <= 1024 * 1024:
        raise ValueError("maximum_bytes must be from 1 to 1048576")
    with (Path(proc_root) / str(process_id) / "cmdline").open("rb") as stream:
        raw = stream.read(maximum_bytes + 1)
    if len(raw) > maximum_bytes:
        raise ValueError("engine command line exceeds the size limit")
    arguments = [item.decode("utf-8", errors="strict") for item in raw.split(b"\0") if item]
    if arguments.count("--kv-cache-metrics") != 1:
        raise ValueError("engine command line must contain one --kv-cache-metrics flag")
    values = []
    for index, item in enumerate(arguments):
        if item == "--kv-cache-metrics-sample" and index + 1 < len(arguments):
            values.append(arguments[index + 1])
        elif item.startswith("--kv-cache-metrics-sample="):
            values.append(item.partition("=")[2])
    if len(values) != 1:
        raise ValueError("engine command line must contain one --kv-cache-metrics-sample value")
    try:
        sample = float(values[0])
    except ValueError as error:
        raise ValueError("engine cache-metrics sample must be numeric") from error
    if not math.isfinite(sample) or not 0 < sample <= 1:
        raise ValueError("engine cache-metrics sample must be in (0, 1]")
    return {"kv_cache_metrics": True, "kv_cache_metrics_sample": sample}


def read_vllm_quantization_settings(
    process_id: int, proc_root: str | Path = "/proc", maximum_bytes: int = 65536,
) -> dict:
    """Return the exact model, activation dtype, and optional quantization format.

    Flow: Read one bounded process command line → Check required and optional arguments →
    Return verified model settings
    """
    if type(process_id) is not int or process_id <= 0:
        raise ValueError("engine process identity must be a positive integer")
    if type(maximum_bytes) is not int or not 1 <= maximum_bytes <= 1024 * 1024:
        raise ValueError("maximum_bytes must be from 1 to 1048576")
    with (Path(proc_root) / str(process_id) / "cmdline").open("rb") as stream:
        raw = stream.read(maximum_bytes + 1)
    if len(raw) > maximum_bytes:
        raise ValueError("engine command line exceeds the size limit")
    arguments = [item.decode("utf-8", errors="strict") for item in raw.split(b"\0") if item]

    def option(name: str, *, required: bool) -> str | None:
        values = []
        for index, item in enumerate(arguments):
            if item == name:
                if index + 1 >= len(arguments) or arguments[index + 1].startswith("--"):
                    raise ValueError(f"engine {name} value is missing")
                values.append(arguments[index + 1])
            elif item.startswith(name + "="):
                values.append(item.partition("=")[2])
        if len(values) > 1 or (required and len(values) != 1):
            raise ValueError(f"engine command line must contain one {name} value")
        if values and not values[0]:
            raise ValueError(f"engine {name} value must not be empty")
        return values[0] if values else None

    settings = {
        "model_path": option("--model", required=True),
        "dtype": option("--dtype", required=True),
        "quantization": option("--quantization", required=False),
    }
    if settings["dtype"] not in ("bfloat16", "float16", "auto"):
        raise ValueError("engine dtype is unsupported")
    if settings["quantization"] not in (None, "compressed-tensors"):
        raise ValueError("engine quantization format is unsupported")
    return settings
