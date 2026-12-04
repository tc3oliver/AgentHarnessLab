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


def test_the_server_script_has_one_knob_for_the_cap_and_pis_models_json(tmp_path: Path) -> None:
    import subprocess

    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    fake = venv / "bin/python"
    fake.write_text('#!/bin/bash\necho "PI=$PI_MAX_OUTPUT_TOKENS $*"\n')
    fake.chmod(0o755)

    def serve(**extra: str) -> subprocess.CompletedProcess[str]:
        env = {"PATH": "/usr/bin:/bin", "VENV": str(venv), "AGENTLAB_API_KEY": "k", **extra}
        return subprocess.run(  # noqa: S603
            ["bash", str(ROOT / "scripts/rl/serve_openenv.sh"), str(tmp_path)],  # noqa: S607
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    default = serve()
    assert (
        default.returncode == 0
        and "PI=4096" in default.stdout
        and "--max-output-tokens 4096" in default.stdout
    )
    wide = serve(PI_MAX_OUTPUT_TOKENS="8192")
    assert "PI=8192" in wide.stdout and "--max-output-tokens 8192" in wide.stdout
    for bad in ("0", "abc", "-5", "08192"):
        assert serve(PI_MAX_OUTPUT_TOKENS=bad).returncode == 2, bad
