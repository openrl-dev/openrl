"""E2E RL loop checks across loss functions, weight sync modes, and worker topologies."""

from __future__ import annotations

import math
import statistics
from typing import Any, cast

import pytest

from tests.e2e.helpers import open_model, steps, types

pytestmark = pytest.mark.e2e


def run_rl_steps(trainer: Any, tok: Any, loss_fn: str, n_steps: int) -> list[float]:
  ptoks = tok.encode("Question: What is 2 + 2?\nAnswer:", add_special_tokens=True)
  prompt, params = types.ModelInput.from_ints(tokens=ptoks), types.SamplingParams(max_tokens=16, temperature=1.0)
  rewards_out: list[float] = []
  for _ in range(n_steps):
    seqs = trainer.save_weights_and_get_sampling_client().result().sample(prompt=prompt, num_samples=8, sampling_params=params).result().sequences
    assert seqs and all(s.tokens and len(s.tokens) == len(s.logprobs or []) for s in seqs)
    rews = [1.0 if "4" in tok.decode(s.tokens) else 0.0 for s in seqs]
    mean_r = statistics.fmean(rews)
    rewards_out.append(mean_r)
    advs = [r - mean_r for r in rews]
    if all(abs(a) < 1e-8 for a in advs):
      advs = [1.0] * len(rews)
    pad = [0.0] * (len(ptoks) - 1)
    datums = [
      types.Datum(
        model_input=types.ModelInput.from_ints(tokens=(ptoks + list(s.tokens))[:-1]),
        loss_fn_inputs=cast(
          Any,
          {
            "target_tokens": (ptoks + list(s.tokens))[1:],
            "weights": pad + [1.0] * len(s.tokens),
            "logprobs": pad + list(s.logprobs or []),
            "advantages": pad + [a] * len(s.tokens),
          },
        ),
      )
      for s, a in zip(seqs, advs)
    ]
    res = trainer.forward_backward(datums, loss_fn).result()
    trainer.optim_step(types.AdamParams(learning_rate=1e-5, grad_clip_norm=1.0)).result()
    assert math.isfinite(float(res.metrics.get("loss:mean", 0.0)))
    diffs = [
      abs(tlp - slp)
      for s, out in zip(seqs, res.loss_fn_outputs, strict=True)
      for tlp, slp in zip(out["logprobs"].tolist()[len(pad) :], s.logprobs or [], strict=True)
    ]
    assert diffs and all(math.isfinite(d) for d in diffs), f"non-finite logprob diffs: {diffs[:8]!r}"
    mean_diff = statistics.fmean(diffs)
    assert mean_diff < 0.25, f"trainer/sampler logprob mismatch after weight sync: mean_abs_diff={mean_diff:.4f}"
  assert trainer.save_state("final").result().path.startswith("tinker://")
  return rewards_out


@pytest.mark.lora
def test_rl_lora_is() -> None:
  with open_model(mode="lora", recipe="rl") as (tr, tok):
    run_rl_steps(tr, tok, "importance_sampling", steps())


@pytest.mark.lora
def test_rl_lora_ppo() -> None:
  with open_model(mode="lora", recipe="rl") as (tr, tok):
    run_rl_steps(tr, tok, "ppo", steps())


@pytest.mark.lora
@pytest.mark.slow
def test_rl_lora_exclusive() -> None:
  with open_model(mode="lora", recipe="rl", exclusive="true") as (tr, tok):
    run_rl_steps(tr, tok, "importance_sampling", steps())


@pytest.mark.lora
@pytest.mark.slow
def test_rl_lora_2_samplers() -> None:
  with open_model(mode="lora", recipe="rl", sampler_replicas="2") as (tr, tok):
    run_rl_steps(tr, tok, "importance_sampling", steps())


@pytest.mark.lora
@pytest.mark.gpu
@pytest.mark.slow
def test_rl_automodel_2gpu() -> None:
  with open_model(mode="lora", recipe="rl", trainer_backend="automodel", trainer_device_count="2", exclusive="true") as (tr, tok):
    run_rl_steps(tr, tok, "importance_sampling", steps())


@pytest.mark.fft
@pytest.mark.gpu
def test_rl_fft_delta() -> None:
  with open_model(mode="full", recipe="rl", weight_sync="delta") as (tr, tok):
    run_rl_steps(tr, tok, "importance_sampling", steps())


@pytest.mark.fft
def test_rl_fft_full() -> None:
  with open_model(mode="full", recipe="rl", weight_sync="full") as (tr, tok):
    run_rl_steps(tr, tok, "importance_sampling", steps())
