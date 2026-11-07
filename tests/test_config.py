"""Check service limits, engine commands, and request input copies.

Use repository settings without loading a device library.

Flow: Repository configuration and controlled inputs supplied → Check server limits and
commands → Check request data copies
"""
import json
import pytest
from types import SimpleNamespace

from inference.config import ServiceConfig, load_service_config, validate_service_config
from inference.recovery import RecoveryPolicy
from inference.request import InferenceRequest
from runtimes.vllm.serve import build_server_command
from runtimes.sglang.serve import build_server_command as build_sglang_server_command
from runtimes.settings import build_launch_spec, check_engine_settings

NGRAM_CONFIG = {"method": "ngram", "num_speculative_tokens": 2,
                "prompt_lookup_min": 2, "prompt_lookup_max": 4}


def test_service_settings_and_engine_command():
    """Build a local server command and reject multiple service workers.

    Flow: Configuration loaded → Server command built → Interpreter and capacity checked →
    Multiple workers selected → Configuration rejection checked
    """
    cfg = load_service_config("configs/service.yaml")
    command = build_server_command(dict(cfg.model), "/engine/python")
    assert command[:3] == ["/engine/python", "-m", "runtimes.vllm.server"]
    assert command[command.index("--max-num-seqs") + 1] == "2"
    cfg.workers = 2
    with pytest.raises(ValueError):
        validate_service_config(cfg)


def test_engine_experiment_settings_use_strict_types():
    """Reject boolean capacities and nonboolean experiment toggles.

    Flow: Model settings copied → Invalid numeric or eager type assigned → Setting check rejects it
    """
    model = dict(load_service_config("configs/service.yaml").model)
    for key, value in (("tensor_parallel_size", True), ("gpu_memory_utilization", True),
                       ("enforce_eager", 1)):
        invalid = dict(model, **{key: value})
        with pytest.raises(ValueError):
            check_engine_settings(invalid)
    model["enforce_eager"] = False
    check_engine_settings(model)
    with pytest.raises(ValueError, match="unsupported engine setting"):
        check_engine_settings(dict(model, ignored_experiment_flag=True))


def test_weight_quantization_maps_to_vllm_and_is_rejected_by_sglang(monkeypatch):
    """Map only the pinned compressed-tensors method to vLLM."""
    from runtimes.sglang.serve import load_model as load_sglang_model
    from runtimes.vllm.serve import load_model
    import sys
    from types import ModuleType

    model = dict(load_service_config("configs/service.yaml").model)
    assert "--quantization" not in build_server_command(model, "/engine/python")
    for invalid in (True, "compressed_tensors", "awq", ""):
        with pytest.raises(ValueError, match="quantization"):
            check_engine_settings(dict(model, quantization=invalid))
    candidate = dict(model, quantization="compressed-tensors")
    command = build_server_command(candidate, "/engine/python")
    assert command.count("--quantization") == 1
    assert command[command.index("--quantization") + 1] == "compressed-tensors"

    calls = []
    module = ModuleType("vllm")
    module.LLM = lambda **kwargs: calls.append(kwargs) or "engine"
    monkeypatch.setitem(sys.modules, "vllm", module)
    assert load_model(candidate) == "engine"
    assert calls[-1]["quantization"] == "compressed-tensors"
    for check in (check_engine_settings, build_sglang_server_command, load_sglang_model):
        with pytest.raises(ValueError, match="only by vLLM"):
            check(dict(candidate, runtime="sglang"))


@pytest.mark.parametrize("speculative", [
    None, True, [], {},
    dict(NGRAM_CONFIG, method="ngram_gpu"),
    dict(NGRAM_CONFIG, model="/draft/model"),
    {key: value for key, value in NGRAM_CONFIG.items() if key != "prompt_lookup_max"},
    dict(NGRAM_CONFIG, num_speculative_tokens=True),
    dict(NGRAM_CONFIG, num_speculative_tokens=2.0),
    dict(NGRAM_CONFIG, num_speculative_tokens=0),
    dict(NGRAM_CONFIG, num_speculative_tokens=4097),
    dict(NGRAM_CONFIG, prompt_lookup_min="2"),
    dict(NGRAM_CONFIG, prompt_lookup_min=5),
    dict(NGRAM_CONFIG, prompt_lookup_max=False),
    dict(NGRAM_CONFIG, prompt_lookup_max=4097),
])
def test_speculative_settings_reject_unsupported_mappings(speculative):
    """Reject unsupported prompt-lookup fields and types."""
    model = dict(load_service_config("configs/service.yaml").model)
    with pytest.raises(ValueError, match="speculative_config"):
        check_engine_settings(dict(model, speculative_config=speculative))


def test_speculative_settings_require_boolean_controls_and_synchronous_scheduling():
    """Check exact common-control types and the scheduling restriction."""
    model = dict(load_service_config("configs/service.yaml").model)
    for key in ("async_scheduling", "enable_prefix_caching"):
        for value in (None, 0, 1, "false"):
            with pytest.raises(ValueError, match=key):
                check_engine_settings(dict(model, **{key: value}))
    with pytest.raises(ValueError, match="asynchronous scheduling"):
        check_engine_settings(dict(model, speculative_config=dict(NGRAM_CONFIG),
                                   async_scheduling=True))
    check_engine_settings(dict(model, speculative_config=dict(NGRAM_CONFIG),
                               async_scheduling=False, enable_prefix_caching=False))


def test_vllm_speculative_flags_are_exact_and_optional():
    """Emit one JSON argument and explicit controls only when supplied."""
    model = dict(load_service_config("configs/service.yaml").model)
    legacy = build_server_command(dict(model), "/engine/python")
    assert not any("speculative-config" in item or "async-scheduling" in item
                   or "prefix-caching" in item for item in legacy)
    candidate = dict(model, speculative_config=dict(NGRAM_CONFIG),
                     async_scheduling=False, enable_prefix_caching=False)
    command = build_server_command(candidate, "/engine/python")
    assert command.count("--speculative-config") == 1
    serialized = command[command.index("--speculative-config") + 1]
    assert " " not in serialized
    assert json.loads(serialized) == {"method": "ngram", "num_speculative_tokens": 2,
                                      "prompt_lookup_min": 2, "prompt_lookup_max": 4}
    assert command.count("--no-async-scheduling") == 1
    assert command.count("--no-enable-prefix-caching") == 1
    enabled = build_server_command(dict(model, async_scheduling=True,
                                        enable_prefix_caching=True), "/engine/python")
    assert enabled.count("--async-scheduling") == 1
    assert enabled.count("--enable-prefix-caching") == 1


def test_standalone_vllm_forwards_explicit_speculative_fields(monkeypatch):
    """Forward checked settings without changing caller-owned mappings."""
    import sys
    from types import ModuleType
    from runtimes.vllm.serve import load_model

    calls = []
    module = ModuleType("vllm")
    module.LLM = lambda **kwargs: calls.append(kwargs) or "engine"
    monkeypatch.setitem(sys.modules, "vllm", module)
    model = dict(load_service_config("configs/service.yaml").model)
    assert load_model(model) == "engine"
    assert not {"speculative_config", "async_scheduling", "enable_prefix_caching"}.intersection(calls[-1])
    candidate = dict(model, speculative_config=dict(NGRAM_CONFIG),
                     async_scheduling=False, enable_prefix_caching=False)
    original_path = candidate["model_path"]
    assert load_model(candidate) == "engine"
    assert calls[-1]["speculative_config"] == {
        "method": "ngram", "num_speculative_tokens": 2,
        "prompt_lookup_min": 2, "prompt_lookup_max": 4,
    }
    assert calls[-1]["async_scheduling"] is False
    assert calls[-1]["enable_prefix_caching"] is False
    assert candidate["model_path"] == original_path
    assert calls[-1]["speculative_config"] is not candidate["speculative_config"]
    with pytest.raises(ValueError, match="asynchronous scheduling"):
        load_model(dict(candidate, async_scheduling=True))


@pytest.mark.parametrize("field,value", [
    ("speculative_config", NGRAM_CONFIG),
    ("async_scheduling", False),
    ("enable_prefix_caching", False),
])
def test_sglang_rejects_every_speculative_experiment_field(field, value):
    """Reject every vLLM experiment field before SGLang startup."""
    from runtimes.sglang.serve import load_model

    model = dict(load_service_config("configs/service.sglang.yaml").model, **{field: value})
    for check in (check_engine_settings, build_sglang_server_command, load_model):
        with pytest.raises(ValueError, match="only by vLLM"):
            check(dict(model))


def test_launch_spec_records_explicit_speculative_settings(monkeypatch):
    """Include the requested prompt-lookup mapping and common controls in launch evidence."""
    import runtimes.settings as settings

    monkeypatch.setattr(settings.subprocess, "run", lambda *args, **kwargs:
                        SimpleNamespace(stdout="0.30.0\n"))
    model = dict(load_service_config("configs/service.yaml").model,
                 speculative_config=dict(NGRAM_CONFIG), async_scheduling=False,
                 enable_prefix_caching=False)
    launch = build_launch_spec("vllm", model, "/engine/python")
    assert launch["settings"]["speculative_config"] == {
        "method": "ngram", "num_speculative_tokens": 2,
        "prompt_lookup_min": 2, "prompt_lookup_max": 4,
    }
    assert launch["settings"]["async_scheduling"] is False
    assert launch["settings"]["enable_prefix_caching"] is False
    model["speculative_config"]["num_speculative_tokens"] = 4
    assert launch["settings"]["speculative_config"]["num_speculative_tokens"] == 2


def test_prefill_settings_require_supported_types_and_sequence_capacity():
    """Check exact types, the sequence lower bound, and context-independent budgets."""
    model = dict(load_service_config("configs/service.yaml").model)
    model["max_num_seqs"] = 8
    model["max_model_len"] = 4096
    model["max_num_batched_tokens"] = 8192
    model["enable_chunked_prefill"] = True
    check_engine_settings(model)
    for value in (True, 0, -1, 7, 2048.0, "2048", float("inf"), float("nan")):
        invalid = dict(model, max_num_batched_tokens=value)
        with pytest.raises(ValueError, match="max_num_batched_tokens"):
            check_engine_settings(invalid)
    for value in (1, "true", None):
        invalid = dict(model, enable_chunked_prefill=value)
        with pytest.raises(ValueError, match="enable_chunked_prefill"):
            check_engine_settings(invalid)


def test_vllm_prefill_flags_are_explicit_and_optional():
    """Map explicit prefill settings and retain the legacy command when absent."""
    model = dict(load_service_config("configs/service.yaml").model)
    legacy = build_server_command(dict(model), "/engine/python")
    assert "--max-num-batched-tokens" not in legacy
    assert "--enable-chunked-prefill" not in legacy
    assert "--no-enable-chunked-prefill" not in legacy

    model.update(max_num_batched_tokens=512, enable_chunked_prefill=True)
    enabled = build_server_command(dict(model), "/engine/python")
    assert enabled[enabled.index("--max-num-batched-tokens") + 1] == "512"
    assert enabled.count("--enable-chunked-prefill") == 1
    assert "--no-enable-chunked-prefill" not in enabled

    model["enable_chunked_prefill"] = False
    disabled = build_server_command(dict(model), "/engine/python")
    assert disabled.count("--no-enable-chunked-prefill") == 1
    assert "--enable-chunked-prefill" not in disabled


def test_vllm_cache_metrics_flags_are_checked_and_optional():
    """Map explicit cache-metrics settings and keep legacy launches unchanged."""
    model = dict(load_service_config("configs/service.yaml").model)
    legacy = build_server_command(model, "/engine/python")
    assert "--kv-cache-metrics" not in legacy
    assert "--kv-cache-metrics-sample" not in legacy

    model.update(kv_cache_metrics=True, kv_cache_metrics_sample=1.0)
    command = build_server_command(model, "/engine/python")
    assert command.count("--kv-cache-metrics") == 1
    assert command[command.index("--kv-cache-metrics-sample") + 1] == "1.0"
    for value in (True, 0, -0.1, 1.1, float("inf"), float("nan"), "1"):
        with pytest.raises(ValueError, match="kv_cache_metrics_sample"):
            check_engine_settings(dict(model, kv_cache_metrics_sample=value))
    with pytest.raises(ValueError, match="requires enabled metrics"):
        check_engine_settings({key: value for key, value in model.items()
                               if key != "kv_cache_metrics"})


def test_cache_metrics_are_rejected_by_direct_loaders(monkeypatch):
    """Reject server-only metrics in both standalone engine loaders."""
    from runtimes.sglang.serve import load_model as load_sglang_model
    from runtimes.vllm.serve import load_model as load_vllm_model

    model = dict(load_service_config("configs/service.yaml").model)
    model.update(kv_cache_metrics=True, kv_cache_metrics_sample=1.0)
    for loader in (load_vllm_model, load_sglang_model):
        with pytest.raises(ValueError, match="cache metric settings|cache metrics"):
            loader(model)


def test_cache_metrics_are_rejected_by_sglang_settings():
    """Reject vLLM cache flags through all checked SGLang settings paths."""
    from runtimes.sglang.serve import load_model as load_sglang_model

    model = dict(load_service_config("configs/service.sglang.yaml").model)
    model.update(kv_cache_metrics=True, kv_cache_metrics_sample=1.0)
    for check in (build_sglang_server_command, load_sglang_model):
        with pytest.raises(ValueError, match="only by vLLM"):
            check(dict(model))
    with pytest.raises(ValueError, match="only by vLLM"):
        check_engine_settings(dict(model, runtime="sglang"))


def test_standalone_vllm_forwards_only_explicit_prefill_fields(monkeypatch):
    """Forward explicit scheduler settings to standalone vLLM without changing defaults."""
    import sys
    from types import ModuleType

    from runtimes.vllm.serve import load_model

    calls = []
    module = ModuleType("vllm")
    module.LLM = lambda **kwargs: calls.append(kwargs) or "engine"
    monkeypatch.setitem(sys.modules, "vllm", module)
    cfg = dict(load_service_config("configs/service.yaml").model)
    cfg.update(max_num_batched_tokens=512, enable_chunked_prefill=False)
    original_path = cfg["model_path"]
    assert load_model(cfg) == "engine"
    assert calls[-1]["max_num_batched_tokens"] == 512
    assert calls[-1]["enable_chunked_prefill"] is False
    assert cfg["model_path"] == original_path

    cfg.pop("max_num_batched_tokens")
    cfg.pop("enable_chunked_prefill")
    load_model(cfg)
    assert "max_num_batched_tokens" not in calls[-1]
    assert "enable_chunked_prefill" not in calls[-1]


def test_sglang_rejects_vllm_prefill_settings_in_both_paths():
    """Reject vLLM-only settings before SGLang command construction or engine import."""
    from runtimes.sglang.serve import load_model

    model = dict(load_service_config("configs/service.sglang.yaml").model)
    model["max_num_batched_tokens"] = 512
    for check in (check_engine_settings, build_sglang_server_command, load_model):
        with pytest.raises(ValueError, match="only by vLLM"):
            check(dict(model))


def test_launch_spec_records_explicit_prefill_settings(monkeypatch):
    """Keep requested scheduler settings in launch evidence."""
    import runtimes.settings as settings

    monkeypatch.setattr(settings.subprocess, "run", lambda *args, **kwargs:
                       SimpleNamespace(stdout="0.30.0\n"))
    cfg = dict(load_service_config("configs/service.yaml").model)
    cfg.update(max_num_batched_tokens=1024, enable_chunked_prefill=True)
    spec = build_launch_spec("vllm", cfg, "/engine/python")
    assert spec["settings"]["max_num_batched_tokens"] == 1024
    assert spec["settings"]["enable_chunked_prefill"] is True


def test_launch_spec_records_quantization_treatment(monkeypatch):
    """Keep the resolved checkpoint and explicit quantization method in launch evidence."""
    import runtimes.settings as settings

    monkeypatch.setattr(settings.subprocess, "run", lambda *args, **kwargs:
                       SimpleNamespace(stdout="0.30.0\n"))
    cfg = dict(load_service_config("configs/service.yaml").model,
               quantization="compressed-tensors")
    spec = build_launch_spec("vllm", cfg, "/engine/python")
    assert spec["settings"]["model_path"].endswith("models/qwen/qwen3.5-0.8b")
    assert spec["settings"]["quantization"] == "compressed-tensors"


def test_capacity_points_map_matching_native_sequence_limits():
    """Map each planned capacity point to equal gateway and native sequence limits.

    Flow: Point settings loaded → Match admission and engine limits → Check native arguments
    """
    for expected in (2, 4, 8):
        cfg = load_service_config("Ideas/phase2/configs/idea-4-service-compiled.yaml")
        cfg.model["max_num_seqs"] = expected
        cfg.admission.max_in_flight = expected
        cfg = validate_service_config(cfg)
        command = build_server_command(dict(cfg.model), "/engine/python")
        assert cfg.admission.max_in_flight == cfg.model["max_num_seqs"] == expected
        assert command[command.index("--max-num-seqs") + 1] == str(expected)


def test_vllm_launcher_rejects_unmapped_attention_backend():
    """Reject a known setting when the selected launcher does not map it.

    Flow: vLLM settings supplied with an SGLang-only option → Command builder refuses it
    """
    model = dict(load_service_config("configs/service.yaml").model)
    model["attention_backend"] = "triton"
    with pytest.raises(ValueError, match="not mapped by the vLLM launcher"):
        build_server_command(model, "/engine/python")


def test_sglang_launcher_keeps_its_supported_attention_backend():
    """Keep the existing SGLang attention mapping after stricter setting checks.

    Flow: SGLang service loaded → Native command built → Attention backend and graph flags checked
    """
    model = dict(load_service_config("configs/service.sglang.yaml").model)
    command = build_sglang_server_command(model, "/engine-sglang/python")
    assert command[command.index("--attention-backend") + 1] == "triton"
    assert "--disable-cuda-graph" in command


def test_launch_spec_checks_pinned_version_and_maps_eager(monkeypatch):
    """Check the selected package version and preserve the exact eager argument mapping.

    Flow: Checked model supplied → Version probe controlled → Launch spec built → Version mismatch rejected
    """
    import runtimes.settings as settings

    cfg = dict(load_service_config("configs/service.yaml").model)
    monkeypatch.setattr(settings.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout="0.30.0\n"))
    spec = build_launch_spec("vllm", cfg, "/engine/python")
    assert spec["engine_version"] == "0.30.0"
    assert "--enforce-eager" in spec["command"]
    cfg["enforce_eager"] = False
    spec = build_launch_spec("vllm", cfg, "/engine/python")
    assert "--enforce-eager" not in spec["command"]
    monkeypatch.setattr(settings.subprocess, "run", lambda *args, **kwargs: SimpleNamespace(stdout="9.9.9\n"))
    with pytest.raises(ValueError, match="unsupported vllm version"):
        build_launch_spec("vllm", cfg, "/engine/python")


def test_request_intake_limits_are_loaded_and_checked():
    """Load intake limits and reject invalid byte and time values.

    Flow: Service settings loaded → Check configured limits → Set an invalid byte limit → Check rejection → Set a nonfinite upload limit → Check rejection
    """

    cfg = load_service_config("configs/service.yaml")
    assert cfg.max_body_bytes == 262144
    assert cfg.max_upload_s == 5.0
    assert cfg.admission.max_intake == 16
    cfg.max_body_bytes = 0
    with pytest.raises(ValueError, match="max_body_bytes"):
        validate_service_config(cfg)
    cfg.max_body_bytes = 262144
    cfg.max_upload_s = float("inf")
    with pytest.raises(ValueError, match="max_upload_s"):
        validate_service_config(cfg)


def test_tokenization_timeout_and_default_token_budget():
    """Load the count timeout and resolve the omitted service budget from model capacity.

    Flow: Service configuration loaded → Token deadline and explicit budget checked → Budget omitted → Capacity-derived budget checked → Invalid deadline rejected
    """
    cfg = load_service_config("configs/service.yaml")
    assert cfg.tokenization_timeout_s == 2.0
    assert cfg.admission.max_tokens_in_flight == 6144
    cfg.admission.max_tokens_in_flight = None
    cfg = validate_service_config(cfg)
    assert cfg.admission.max_tokens_in_flight == cfg.admission.max_in_flight * cfg.model["max_model_len"]
    cfg.tokenization_timeout_s = float("inf")
    with pytest.raises(ValueError, match="tokenization_timeout_s"):
        validate_service_config(cfg)


def test_send_stall_setting_is_loaded_and_checked(tmp_path):
    """Load the response write limit and reject unsafe values.

    Flow: Both service settings loaded → Default checked → Invalid limits supplied → Rejections checked
    """
    for path in ("configs/service.yaml", "configs/service.sglang.yaml"):
        cfg = load_service_config(path)
        assert cfg.send_stall_s == 2.0
        cfg.send_stall_s = 0
        with pytest.raises(ValueError, match="send_stall_s"):
            validate_service_config(cfg)
    cfg = load_service_config("configs/service.yaml")
    for value in (True, float("inf"), float("nan"), -1, "2"):
        cfg.send_stall_s = value
        with pytest.raises(ValueError, match="send_stall_s"):
            validate_service_config(cfg)
    cfg.send_stall_s = 2.0
    legacy = ServiceConfig("vllm", {}, "http://127.0.0.1:8001/v1", "127.0.0.1",
                           8000, 1, cfg.admission, cfg.timeouts, 512, 262144, 5.0,
                           tmp_path / "requests.jsonl", 5.0, 2.0, cfg.recovery)
    assert legacy.send_stall_s == 2.0


def test_sglang_prompt_limit_matches_backend_input_limit():
    """Load the prompt limit that protects SGLang from its internal input cap.

    Flow: SGLang service settings loaded → Prompt limit checked → Invalid limit rejected
    """
    cfg = load_service_config("configs/service.sglang.yaml")
    assert cfg.model["max_prompt_tokens"] == 4089
    cfg.model["max_prompt_tokens"] = cfg.model["max_model_len"] + 1
    with pytest.raises(ValueError, match="max_prompt_tokens"):
        validate_service_config(cfg)


def test_recovery_policy_defaults_and_validation():
    """Load the retry policy and reject unsafe counts, delays, and unknown keys.

    Flow: Both service settings loaded → Defaults and limits checked → Invalid policies supplied → Rejections checked
    """
    for path in ("configs/service.yaml", "configs/service.sglang.yaml"):
        assert load_service_config(path).recovery == RecoveryPolicy()
    for values in ({"max_retries": True}, {"initial_delay_s": 0},
                   {"max_delay_s": 0.1, "initial_delay_s": 1}, {"extra": 1}):
        with pytest.raises(ValueError):
            RecoveryPolicy.from_dict(values)


def test_request_copies_caller_dictionaries():
    """Keep nested caller changes outside the request input data.

    Flow: Nested caller data supplied → Request created → Caller data changed → Request copy
    checked
    """
    source = {"nested": {"value": 1}}
    request = InferenceRequest(prompt="x", sampling=source)
    source["nested"]["value"] = 2
    assert request.sampling["nested"]["value"] == 1
