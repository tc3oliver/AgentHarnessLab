"""GRPO run on SWE tasks: Qwen3.8-27B with a LoRA, Pi rollouts through OpenEnv, TRL 1.19.0 AsyncGRPO.

Derived from the rung 5 pilot (itself adapted from TRL v1.19.0 examples/async_grpo_harbor/async_grpo_harbor.py,
Apache-2.0). Kept from the pilot, all on the trainer side so the vLLM server keeps its security settings:
- vLLM runs without VLLM_SERVER_DEV_MODE (its dev routes are unauthenticated): `get_server_info` returns the
  known settings (SERVER_INFO must match the serve command) and `pause` / `resume` do nothing. That is safe only
  because LoRA sync is a hot-load under a new adapter name, never an in-place weight write.
- TRL's vLLM client sends no API key; requests to VLLM_URL get $AGENTLAB_API_KEY.
- Tree attention uses the image's ROCm flash_attn.
- Full-vocabulary sampling (top_k -1, top_p 1).
- The session factory gets the endpoint key explicitly (an empty one overrides the server's and the capability
  probe then caches the endpoint as eval-only until the server restarts).
Changed from the pilot: tasks come from a staged selection directory (`agentlab selection stage`), not from
examples/smoke_tasks; the reward is the verifier alone; hyperparameters are `agent_harness_lab.training.grpo.Run1`
(the pre-registered plan); checkpoints are saved; a callback stops the run on the plan's stop conditions.

Usage: grpo_swe.py OPENENV_URL STAGED_TASKS_DIR_AS_SERVED OUTPUT_DIR
"""

import json
import logging
import os
import sys
from functools import partial
from urllib.parse import urlsplit

import aiohttp
import flash_attn
import requests

import trl.trainer.async_grpo_trainer as ag
from trl.generation.async_vllm_client import AsyncVLLMClient

from agent_harness_lab.training.grpo import Run1, stop_reason, verifier_reward  # stdlib only: mounted source

VLLM_URL = os.environ["VLLM_URL"]
KEY = os.environ["AGENTLAB_API_KEY"]
RUN = Run1()
_vllm = urlsplit(VLLM_URL).netloc
SERVER_INFO = {
    "lora_config": {"max_lora_rank": RUN.lora_rank, "max_loras": 4},
    "parallel_config": {"data_parallel_size": 1},
    "model_config": {"logprobs_mode": "processed_logprobs"},
    "weight_transfer_config": None,
}

_request = requests.sessions.Session.request


def _authed(self, method, url, *args, headers=None, **kwargs):
    if urlsplit(url).netloc == _vllm:
        headers = {**(headers or {}), "Authorization": f"Bearer {KEY}"}
    return _request(self, method, url, *args, headers=headers, **kwargs)


requests.sessions.Session.request = _authed
_aio_request = aiohttp.ClientSession._request


async def _aio_authed(self, method, url, *args, headers=None, **kwargs):
    if urlsplit(str(url)).netloc == _vllm:
        headers = {**(headers or {}), "Authorization": f"Bearer {KEY}"}
    return await _aio_request(self, method, url, *args, headers=headers, **kwargs)


aiohttp.ClientSession._request = _aio_authed
AsyncVLLMClient.get_server_info = lambda self: SERVER_INFO
AsyncVLLMClient.pause = lambda self: None
AsyncVLLMClient.resume = lambda self: None
ag._flash_attn = lambda: flash_attn

from datasets import Dataset
from harbor_env.harness import HarborSessionFactory
from peft import LoraConfig
from transformers import AutoTokenizer, TrainerCallback

from trl import AsyncGRPOConfig
from trl.experimental.async_grpo.openenv_harness import HarnessAsyncGRPOTrainer

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


class PlanStop(TrainerCallback):
    """Ends the run on the plan's stop conditions and says why. The wall limit stays the hard stop."""

    def __init__(self, out):
        self.out = out

    def on_log(self, args, state, control, logs=None, **kwargs):
        reason = stop_reason(state.log_history)
        if reason:
            logging.error("stop condition: %s", reason)
            with open(os.path.join(self.out, "STOPPED"), "w") as f:
                f.write(reason + "\n")
            control.should_training_stop = True


def main() -> None:
    server, split, out = sys.argv[1], sys.argv[2], sys.argv[3]
    factory = partial(
        HarborSessionFactory,
        server,
        split=split,
        harness="pi",
        sandbox="docker",
        llm_url=os.environ["ROLLOUT_LLM_URL"],
        model=RUN.model,
        api_key=KEY,
        agent_timeout_sec=RUN.agent_timeout_sec,
        agent_step_limit=RUN.agent_step_limit,
        reward_key="reward",
        sampling={"temperature": RUN.temperature, "top_p": 1.0, "top_k": -1},
        purpose="train",
    )
    meta = factory()
    try:
        dataset = Dataset.from_list(meta.prompt_rows())
    finally:
        if meta._env is not None:
            meta._env.close()
    os.makedirs(out, exist_ok=True)
    print(json.dumps({"tasks": len(dataset), "output": out, "plan": RUN.as_dict()}), flush=True)
    config = AsyncGRPOConfig(
        output_dir=out,
        vllm_server_base_url=VLLM_URL,
        **RUN.trl_args(),
    )
    trainer = HarnessAsyncGRPOTrainer(
        model="/model",
        harness_session_factory=factory,
        args=config,
        train_dataset=dataset,
        processing_class=AutoTokenizer.from_pretrained("/model"),
        rollout_reward_fn=verifier_reward,
        callbacks=[PlanStop(out)],
        # The language-model projections by name, as the reference Pi adapter; "all-linear" also matches the
        # vision tower, whose modules vLLM rejects.
        peft_config=LoraConfig(
            r=RUN.lora_rank, lora_alpha=RUN.lora_alpha, target_modules=list(RUN.lora_targets)
        ),
    )
    trainer.train()
    with open(os.path.join(out, "log_history.json"), "w") as f:
        json.dump(trainer.state.log_history, f, indent=1)


if __name__ == "__main__":
    main()
