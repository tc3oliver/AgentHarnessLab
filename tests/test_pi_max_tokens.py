"""Pi's per-turn output budget (`maxTokens`): the eval runner option and the OpenEnv server patch."""

import json
from pathlib import Path

import pytest

from agent_harness_lab.core.config import HarnessConfig, InferenceConfig, ModelConfig, read_yaml
from agent_harness_lab.harness.harbor import PiHarness
from agent_harness_lab.training.serve_args import models_json_with_max_tokens, pi_max_tokens

ROOT = Path(__file__).resolve().parents[1]
MODEL = ModelConfig(id="Qwen/Qwen3.8-27B", revision="37561816e66b5b9153b1b64c10968c18c1e6f4a0")
INFERENCE = InferenceConfig(backend="vllm", base_url="http://127.0.0.1:8100/v1", api_key_env="KEY")


def test_the_eval_runner_passes_max_output_tokens_to_pis_agent_options() -> None:
    config = HarnessConfig(**read_yaml(ROOT / "configs/harnesses/pi-reference-8192.yaml"))
    kwargs = PiHarness().harbor_agent(config, MODEL, INFERENCE)["kwargs"]
    assert kwargs == {"version": "1.5.2", "max_output_tokens": 8192, "max_turns": 100}
    plain = HarnessConfig(**read_yaml(ROOT / "configs/harnesses/pi-reference.yaml"))
    assert "max_output_tokens" not in PiHarness().harbor_agent(plain, MODEL, INFERENCE)["kwargs"]  # unchanged


def models_json(base_url: str, api_key: str, model: str) -> str:  # the shape of openenv.harbor.install_fixes
    return json.dumps({"providers": {"p": {"baseUrl": base_url, "models": [{"id": model}]}}}, indent=2)


def test_the_server_patch_sets_max_tokens_on_the_models_json_only_when_asked() -> None:
    patched = json.loads(models_json_with_max_tokens(models_json, 8192)("http://x", "k", "m"))
    assert patched["providers"]["p"]["models"] == [{"id": "m", "maxTokens": 8192}]
    assert patched["providers"]["p"]["baseUrl"] == "http://x"
    assert pi_max_tokens({}) is None and pi_max_tokens({"PI_MAX_OUTPUT_TOKENS": ""}) is None
    assert pi_max_tokens({"PI_MAX_OUTPUT_TOKENS": "8192"}) == 8192
    for bad in ("0", "-1", "abc", "1.5"):
        with pytest.raises(ValueError, match="positive integer"):
            pi_max_tokens({"PI_MAX_OUTPUT_TOKENS": bad})
