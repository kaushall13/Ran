"""Check service limits, engine commands, and request input copies.

Use repository settings without loading a device library.

Flow: Repository configuration and controlled inputs supplied → Check server limits and
commands → Check request data copies
"""
import pytest
from types import SimpleNamespace

from inference.config import ServiceConfig, load_service_config, validate_service_config
from inference.recovery import RecoveryPolicy
from inference.request import InferenceRequest
from runtimes.vllm.serve import build_server_command
from runtimes.sglang.serve import build_server_command as build_sglang_server_command
from runtimes.settings import build_launch_spec, check_engine_settings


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
