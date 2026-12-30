"""E2E RL loop checks across loss functions, weight sync modes, and worker topologies."""

from __future__ import annotations

import math
import os
import statistics
from typing import Any, cast

import pytest

from tests.e2e.helpers import accel, open_model, steps, types

pytestmark = pytest.mark.e2e


def _parity_stats(trainer_lps: list[float], sampler_lps: list[float]) -> tuple[float, float, float, float]:
  """Return `(mean_abs_diff, p99_abs_diff, max_abs_diff, reverse_kl)` for aligned per-token logprobs."""
  signed = [tlp - slp for tlp, slp in zip(trainer_lps, sampler_lps, strict=True)]
  assert signed and all(math.isfinite(d) for d in signed), f"non-finite logprob diffs: {signed[:8]!r}"
  abs_diffs = sorted(abs(d) for d in signed)
  mean_abs = statistics.fmean(abs_diffs)
  p99_idx = min(len(abs_diffs) - 1, max(0, int(math.ceil(0.99 * len(abs_diffs))) - 1))
  p99_abs = abs_diffs[p99_idx]
  max_abs = abs_diffs[-1]
  kl = statistics.fmean((math.exp(max(-20.0, min(20.0, d))) - 1.0) - max(-20.0, min(20.0, d)) for d in signed)
  return mean_abs, p99_abs, max_abs, kl


def assert_logprob_parity(
  seqs: list[Any],
  loss_fn_outputs: list[dict[str, Any]],
  prompt_pad_len: int,
  *,
  max_mean_diff: float | None = None,
  max_p99_diff: float | None = None,
  max_kl: float | None = None,
  label: str = "rl_step",
) -> tuple[float, float, float, float]:
  relaxed = accel() == "tpu" or os.getenv("SAMPLER_DTYPE", "").strip().lower().startswith("fp8")
  mean_limit = max_mean_diff if max_mean_diff is not None else (0.15 if relaxed else 0.05)
  p99_limit = max_p99_diff if max_p99_diff is not None else (0.50 if relaxed else 0.30)
  kl_limit = max_kl if max_kl is not None else (0.05 if relaxed else 0.01)

  trainer_lps = [
    float(tlp)
    for s, out in zip(seqs, loss_fn_outputs, strict=True)
    for tlp in out["logprobs"].tolist()[prompt_pad_len : prompt_pad_len + len(s.tokens)]
  ]
  sampler_lps = [float(slp) for s in seqs for slp in (s.logprobs or [])]
  mean_abs, p99_abs, max_abs, kl = _parity_stats(trainer_lps, sampler_lps)
  print(f"[parity:{label}] n={len(trainer_lps)} mean|dlogp|={mean_abs:.4f} p99={p99_abs:.4f} max={max_abs:.4f} kl={kl:.5f}")
  assert mean_abs < mean_limit, (
    f"{label}: trainer/sampler logprob mismatch after weight sync: mean={mean_abs:.4f} (limit {mean_limit}), "
    f"p99={p99_abs:.4f}, max={max_abs:.4f}, kl={kl:.5f}"
  )
  # Only enforce p99 when at least 100 tokens are sampled so p99 does not degenerate to max (a single outlier token).
  if len(trainer_lps) >= 100:
    assert p99_abs < p99_limit, (
      f"{label}: trainer/sampler tail logprob mismatch: p99={p99_abs:.4f} (limit {p99_limit}), mean={mean_abs:.4f}, max={max_abs:.4f}, kl={kl:.5f}"
    )
  assert kl < kl_limit, f"{label}: trainer/sampler reverse KL too high: kl={kl:.5f} (limit {kl_limit}), mean={mean_abs:.4f}, max={max_abs:.4f}"
  return mean_abs, p99_abs, max_abs, kl


def run_rl_steps(trainer: Any, tok: Any, loss_fn: str, n_steps: int) -> list[float]:
  ptoks = tok.encode("Question: What is 2 + 2?\nAnswer:", add_special_tokens=True)
  prompt, params = types.ModelInput.from_ints(tokens=ptoks), types.SamplingParams(max_tokens=16, temperature=1.0)
  rewards_out: list[float] = []
  for step_idx in range(n_steps):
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
    assert_logprob_parity(seqs, res.loss_fn_outputs, len(pad), label=f"{loss_fn}:step{step_idx}")
  assert trainer.save_state("final").result().path.startswith("tinker://")
  return rewards_out


@pytest.mark.fft
@pytest.mark.gpu
def test_rl_fft_prefix_cache_and_weight_sync_parity() -> None:
  """Verify tight trainer/sampler logprob & KL parity across FFT delta sync with a long shared prefix.

  Warms vLLM's prefix cache (>64 shared tokens across multiple 16-token KV blocks), takes a deliberate
  weight-moving optimizer step, syncs weights via sparse delta, then re-samples on the exact same shared
  prefix to catch stale prefix caches, BF16 lm_head truncation, and checkpoint dtype drift end-to-end.
  """
  shared_prefix = (
    "You are a precise mathematical assistant. Always show clear step-by-step reasoning and double-check "
    "every intermediate calculation before giving your final numeric answer. "
    "Context: this evaluation suite measures exact numerical consistency between the training forward pass "
    "and the inference sampler across multiple consecutive weight-synchronization steps when prefix caching "
    "is enabled on long shared prompts. Follow every instruction carefully and format answers concisely.\n"
  )
  with open_model(mode="full", recipe="rl", weight_sync="delta") as (trainer, tok):
    assert len(tok.encode(shared_prefix, add_special_tokens=False)) >= 64
    prompts = [
      tok.encode(shared_prefix + "Question: What is 17 + 25?\nAnswer:", add_special_tokens=True),
      tok.encode(shared_prefix + "Question: What is 19 + 23?\nAnswer:", add_special_tokens=True),
    ]
    params = types.SamplingParams(max_tokens=24, temperature=1.0)
    for step_idx, ptoks in enumerate(prompts):
      sampler = trainer.save_weights_and_get_sampling_client().result()
      seqs = sampler.sample(prompt=types.ModelInput.from_ints(tokens=ptoks), num_samples=8, sampling_params=params).result().sequences
      assert seqs and all(s.tokens and len(s.tokens) == len(s.logprobs or []) for s in seqs)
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
              # Uniform positive advantages guarantee non-cancelling gradients so weights move before step 1.
              "advantages": pad + [1.0] * len(s.tokens),
            },
          ),
        )
        for s in seqs
      ]
      res = trainer.forward_backward(datums, "importance_sampling").result()
      assert_logprob_parity(seqs, res.loss_fn_outputs, len(pad), label=f"fft_prefix_sync:step{step_idx}")
      # Use a larger LR on step 0 so weights move meaningfully and a stale prefix cache would fail loudly on step 1.
      step_res = trainer.optim_step(types.AdamParams(learning_rate=5e-5, grad_clip_norm=1.0)).result()
      assert float(step_res.metrics.get("grad_norm:mean", 0.0)) > 0.0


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
