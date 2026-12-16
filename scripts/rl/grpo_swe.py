"""GRPO run on SWE tasks: Qwen3.8-27B with a LoRA, Pi rollouts through OpenEnv, TRL 1.19.0 AsyncGRPO.

Derived from the rung 5 pilot (itself adapted from TRL v1.19.0 examples/async_grpo_harbor/async_grpo_harbor.py,
Apache-2.0). Kept from the pilot, all on the trainer side so the vLLM server keeps its security settings:
- vLLM runs without VLLM_SERVER_DEV_MODE (its dev routes are unauthenticated): `get_server_info` returns the
  known settings (SERVER_INFO must match the serve command: `run_grpo_swe.sh` reads the engine and refuses one
  that does not, see `grpo.serving_problems`) and `pause` / `resume` do nothing. That is safe only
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

import contextlib
import json
import logging
import os
import signal
import sys
import threading
import time
from dataclasses import asdict
from functools import partial
from urllib.parse import urlsplit

import aiohttp
import flash_attn
import requests

import trl.trainer.async_grpo_trainer as ag
from trl.generation.async_vllm_client import AsyncVLLMClient

from agent_harness_lab.training import qwen4_patch
from agent_harness_lab.training.grpo import (
    EngineModels,
    QWEN4_MODEL,
    RewardLedger,
    StepClock,
    add_memory_peak,
    harness_duration_reason,
    CONCURRENCY_DELAY_S,
    concurrency_report,
    ledgered,
    log_step,
    make_adapter_readable,
    in_flight,
    adapter_sha1,
    init_adapter_from_env,
    init_adapter_problems,
    read_rows,
    run1_from_env,
    stop_reason,
    verifier_reward,
)  # stdlib only: mounted source
from agent_harness_lab.training.joint import (
    DURATION_RULE,
    harness_report,
    interleave,
    joint_specs,
    kept_tasks,
    routing_factory,
)

VLLM_URL = os.environ["VLLM_URL"]
KEY = os.environ["AGENTLAB_API_KEY"]
# S0 (the 3-step smoke, docs/plans/swe-grpo-run1.md) shortens the run with MAX_STEPS and LIMIT (wall limit in seconds) and may lower
# MAX_CONCURRENT_ROLLOUTS; GRAD_ACCUM (1 to 8) sets the micro-batches per step and the generator's token lead; S3 uses the pre-registered values and the concurrency S0 decided. What is used is printed in the "plan"
# line and written to <out>/plan.json (with the overrides).
RUN, OVERRIDES = run1_from_env(os.environ)
INIT_ADAPTER = init_adapter_from_env(
    os.environ
)  # S3c: start from this LoRA (the reference Pi adapter), not from a fresh one
MODEL_INIT_KWARGS = {}
if RUN.model == QWEN4_MODEL:  # tree packing of Qwen4: dense attention, dilated PLE convolution (qwen4_patch)
    qwen4_patch.apply()
    ag.create_model_from_path = qwen4_patch.with_tree_layer_types(ag.create_model_from_path)
    MODEL_INIT_KWARGS = qwen4_patch.model_init_kwargs(json.load(open("/model/config.json")))
HARNESS = "pi"  # the one harness this trainer script rolls out; written to plan.json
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
    """Ends the run on the plan's stop conditions, saves, and says why.

    Checked after every log and every step: the plan's conditions, the reward function's `STOP_INFRA` file (the
    session ledger runs in a TRL worker process), and the time (`Run1.stop_margin_s` before the wall limit, or 1.2
    times the longest step so far if that is more, so that a step that starts at the limit still ends, and the adapter
    and the log are written, before the container's `timeout` fires).
    """

    def __init__(self, out, specs=None):
        # specs: the harnesses of a joint run; None keeps the Pi-only checks
        self.out, self.specs = out, specs
        self.started, self.started_epoch = time.monotonic(), time.time()
        self.longest_step_s, self._step_start, self.stopped = 0.0, None, False
        self.step_ends = {}  # step -> epoch end time, for the in-flight check
        self.concurrency_reported, self._concurrency_lock = False, threading.Lock()
        self.clock = StepClock()  # step time per step, and a warning for a slow one (log only, never a stop)

    def on_step_begin(self, args, state, control, **kwargs):
        self._step_start = time.monotonic()

    def _check(self, state, control):
        if self.stopped:  # the first reason stands: an orderly stop closes sessions, which must not look like an infra failure
            control.should_training_stop = True
            return
        reason = None
        infra = os.path.join(self.out, "STOP_INFRA")
        if os.path.exists(infra):
            reason = open(infra).read().strip()
        reason = reason or stop_reason(
            state.log_history,
            time.monotonic() - self.started,
            run=RUN,
            longest_step_s=self.longest_step_s,
            check_duration=False,  # replaced by the agent's own time, below (Amendment 10)
        )
        if reason is None:
            timeouts = (
                {s.name: s.agent_timeout_sec for s in self.specs}
                if self.specs
                else {HARNESS: RUN.agent_timeout_sec}
            )
            with contextlib.suppress(OSError, ValueError):  # no rollouts logged yet
                reason = harness_duration_reason(
                    read_rows(os.path.join(self.out, "rollouts.jsonl")), timeouts, RUN
                )
        if reason:
            self.stopped = True
            logging.error("stop condition: %s", reason)
            with open(os.path.join(self.out, "STOPPED"), "w") as f:
                f.write(reason + "\n")
            control.should_training_stop = True
            control.should_save = True

    def on_save(self, args, state, control, **kwargs):
        make_adapter_readable(
            self.out
        )  # the step-10 checkpoint, for an evaluation if final/ is never written

    def on_log(self, args, state, control, logs=None, **kwargs):
        import torch

        # the peak of this log's interval goes into log_history.json
        add_memory_peak(state.log_history, logs, torch.cuda)
        self._check(state, control)

    def _report_harnesses(self, step, end_time):
        """Samples and trainable tokens per harness logged since the previous step ended (and their share),
        to the log and `harness_steps.jsonl`. Bookkeeping: never raises."""
        try:
            since = self.step_ends.get(step - 1, self.started_epoch)
            report = harness_report(read_rows(os.path.join(self.out, "rollouts.jsonl")), since, end_time)
            samples = sum(v["samples"] for v in report.values()) or 1
            tokens = sum(v["tokens"] for v in report.values()) or 1
            for entry in report.values():
                entry["sample_share"] = round(entry["samples"] / samples, 3)
                entry["token_share"] = round(entry["tokens"] / tokens, 3)
            logging.info("step %s: per harness %s", step, report)
            with open(os.path.join(self.out, "harness_steps.jsonl"), "a", encoding="utf-8") as f:
                row = {"step": step, "end_time": round(end_time, 1), "harnesses": report}
                f.write(json.dumps(row) + "\n")
        except Exception:
            logging.exception("step %s: could not report per harness (training goes on)", step)

    def _report_concurrency(self):
        """Amendment 8's check, once: the peak in flight between the end of step 1 and the end of step 3, read from
        `rollouts.jsonl` late enough (step 4 ends, or 460 s after step 3) to count the rollouts that were still
        running at the end of step 3. Never raises."""
        with (
            self._concurrency_lock
        ):  # the timer and step 4 may both come; only a successful read counts as done
            if self.concurrency_reported or 1 not in self.step_ends or 3 not in self.step_ends:
                return
            try:
                rows = read_rows(os.path.join(self.out, "rollouts.jsonl"))
                found = in_flight(rows, self.step_ends[1], self.step_ends[3])
                if found is None:
                    logging.warning(
                        "no rollout with a start and end time between steps 1 and 3 in rollouts.jsonl"
                    )
                    return  # not reported: step 4 may find them
                line, low = concurrency_report(found[0], found[1], RUN)
            except Exception:
                logging.exception("could not compute the rollouts in flight (training goes on)")
                return
            self.concurrency_reported = True
        (logging.warning if low else logging.info)("%s", line)

    def on_step_end(self, args, state, control, **kwargs):
        if self._step_start is not None:
            step_s = time.monotonic() - self._step_start
            self.longest_step_s = max(self.longest_step_s, step_s)
            self.step_ends[state.global_step] = end_time = time.time()
            log_step(self.clock, self.out, state.global_step, step_s, end_time)  # never raises
            if self.specs:
                self._report_harnesses(state.global_step, end_time)
            if state.global_step == 3:
                timer = threading.Timer(CONCURRENCY_DELAY_S, self._report_concurrency)
                timer.daemon = True
                timer.start()
            elif state.global_step == 4:
                self._report_concurrency()
        self._check(state, control)


def load_init_adapter(trainer, path):
    """Copy a LoRA's tensors into the trainer's freshly built (random-A, zero-B) adapter, which stays trainable.

    Equivalent to `PeftModel.from_pretrained(model, path, is_trainable=True)`, which cannot be used here: the trainer
    builds the PeftModel itself from `peft_config` (and refuses a PeftModel together with one). The adapter's settings are
    checked against the plan first (`init_adapter_problems`), so the trainer's LoRA and the file have the same tensors.
    TRL's cold sync at the start of training publishes these weights as `trl-policy-v1`, so the engine serves what the
    trainer holds. Every tensor is compared after the copy; a missing, extra or different one stops the run before step 1."""
    import torch
    from peft import set_peft_model_state_dict
    from safetensors.torch import load_file

    problems = init_adapter_problems(json.load(open(os.path.join(path, "adapter_config.json"))), RUN)
    if problems:
        sys.exit("the init adapter does not match the plan: " + "; ".join(problems))
    state = load_file(os.path.join(path, "adapter_model.safetensors"))
    model = trainer.accelerator.unwrap_model(trainer.model)
    set_peft_model_state_dict(model, state, adapter_name=trainer._adapter_name)
    infix = f".{trainer._adapter_name}."
    params = {
        name.replace(f".lora_A{infix}", ".lora_A.").replace(f".lora_B{infix}", ".lora_B."): param
        for name, param in model.named_parameters()
        if ".lora_" in name
    }
    missing, extra = sorted(set(params) - set(state)), sorted(set(state) - set(params))
    different = [
        key
        for key, param in params.items()
        if key in state and not torch.equal(param.detach().cpu(), state[key].to(param.dtype))
    ]
    trainable = sum(param.requires_grad for param in params.values())
    if missing or extra or different or trainable != len(params):
        sys.exit(
            f"init adapter {path}: {len(missing)} tensors missing in the file, {len(extra)} not in the model, "
            f"{len(different)} differ after the copy, {len(params) - trainable} not trainable "
            f"(first: {(missing + extra + different)[:3]})"
        )
    logging.info("init adapter %s loaded: %d tensors, all trainable", path, len(params))


def write_history(trainer, out):
    with open(os.path.join(out, "log_history.json"), "w") as f:
        json.dump(trainer.state.log_history, f, indent=1)


def main() -> None:
    server, split, out = sys.argv[1], sys.argv[2], sys.argv[3]
    # JOINT_HARNESSES set: one run over Pi and the other harnesses, see `agent_harness_lab.training.joint`.
    specs = joint_specs(os.environ, RUN, server, split, HARNESS)
    ledger = RewardLedger(
        os.path.join(out, "STOP_INFRA"),
        log_file=os.path.join(out, "rollouts.jsonl"),
        step_limit=RUN.agent_step_limit,
        # Qwen4: a rollout whose adapter the weight sync unloaded under it is stale, not an infrastructure failure
        **({"loaded_models": EngineModels(VLLM_URL, KEY)} if RUN.model == QWEN4_MODEL else {}),
        **(
            {
                "harness_windows": {s.name: s.window for s in specs},
                "step_limits": {s.name: s.agent_step_limit for s in specs},
            }
            if specs
            else {}
        ),
    )
    os.makedirs(out, exist_ok=True)
    common = dict(  # noqa: C408
        sandbox="docker",
        llm_url=os.environ["ROLLOUT_LLM_URL"],
        model=RUN.model,
        api_key=KEY,
        reward_key="reward",
        sampling={"temperature": RUN.temperature, "top_p": 1.0, "top_k": -1},
        purpose="train",
    )
    if specs:
        make = partial(routing_factory, specs, HarborSessionFactory, **common)
    else:
        make = partial(
            HarborSessionFactory,
            server,
            split=split,
            harness=HARNESS,
            agent_timeout_sec=RUN.agent_timeout_sec,
            agent_step_limit=RUN.agent_step_limit,
            **common,
        )
    # Every rollout outcome, including a sandbox that never started, reaches the ledger: TRL skips the reward
    # function for those. Picklable: TRL builds the factory again in its rollout worker.
    factory = partial(ledgered, make, ledger)
    meta = make()
    try:
        if specs:
            dataset = Dataset.from_list(interleave(meta.prompt_rows(), {s.name: s.share for s in specs}))
        else:
            dataset = Dataset.from_list(meta.prompt_rows())
    finally:
        for factory_ in meta.factories.values() if specs else [meta]:
            if factory_._env is not None:
                factory_._env.close()
    print(json.dumps({"tasks": len(dataset), "output": out, "plan": RUN.as_dict()}), flush=True)
    os.makedirs(out, exist_ok=True)
    with open(
        os.path.join(out, "plan.json"), "w"
    ) as f:  # the effective plan and what differs from Run1 (S0 only)
        json.dump(
            {
                "plan": RUN.as_dict(),
                "overrides": OVERRIDES,
                "tasks": len(dataset),
                "harness": HARNESS,
                "init_adapter": (
                    {"path": INIT_ADAPTER, "sha1": adapter_sha1(INIT_ADAPTER)} if INIT_ADAPTER else None
                ),
            }
            | (
                {
                    "harnesses": [asdict(s) for s in specs],
                    "duration_rule": DURATION_RULE,
                    "kept_tasks": kept_tasks(dataset),
                }
                if specs
                else {}
            ),
            f,
            indent=1,
        )
    config = AsyncGRPOConfig(
        output_dir=out,
        vllm_server_base_url=VLLM_URL,
        **(
            {"trust_remote_code": True, "model_init_kwargs": MODEL_INIT_KWARGS}
            if RUN.trust_remote_code
            else {}
        ),
        **RUN.trl_args(),
    )
    try:
        trainer = HarnessAsyncGRPOTrainer(
            model="/model",
            harness_session_factory=factory,
            args=config,
            train_dataset=dataset,
            processing_class=AutoTokenizer.from_pretrained(
                "/model", **({"trust_remote_code": True} if RUN.trust_remote_code else {})
            ),
            rollout_reward_fn=verifier_reward,
            callbacks=[PlanStop(out, specs)],
            # The language-model projections by name, as the reference Pi adapter; "all-linear" also matches the
            # vision tower, whose modules vLLM rejects.
            peft_config=LoraConfig(
                r=RUN.lora_rank, lora_alpha=RUN.lora_alpha, target_modules=list(RUN.lora_targets)
            ),
        )
    finally:
        qwen4_patch.restore_layer_types()  # TRL has checked the layer types; nothing to do for other models

    if INIT_ADAPTER:
        load_init_adapter(
            trainer, INIT_ADAPTER
        )  # before train(): the optimizer and the cold sync see these weights

    # SIGTERM (the container's `timeout`, a watchdog's `docker stop`) leaves 60 s before SIGKILL: write the log, then
    # try to save the adapter to final/ (a LoRA is some hundreds of MB). The handler runs in the main thread between
    # two bytecodes, so the adapter may include a half-finished step; if saving fails, the last checkpoint stands.
    def on_term(signum, frame):
        write_history(trainer, out)
        try:
            trainer.save_model(os.path.join(out, "final"))
            make_adapter_readable(out)
        except BaseException:
            logging.exception("saving the adapter on SIGTERM failed")
        sys.exit(143)

    signal.signal(signal.SIGTERM, on_term)
    try:
        trainer.train()
        trainer.save_model(os.path.join(out, "final"))
        make_adapter_readable(out)
    finally:
        write_history(trainer, out)


if __name__ == "__main__":
    main()
