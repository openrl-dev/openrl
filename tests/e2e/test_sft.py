"""E2E SFT overfit, checkpoint resume, and LoRA sampling checks."""

from __future__ import annotations

import math
from typing import Any, cast

import pytest

from tests.e2e.helpers import http_json, open_model, steps, types

pytestmark = pytest.mark.e2e


def sft_step(trainer: Any, tok: Any, lr: float) -> float:
  prompt = tok.encode("Question: What is 2 + 2?\nAnswer:", add_special_tokens=False)
  completion = tok.encode(" 4", add_special_tokens=False) + ([tok.eos_token_id] if tok.eos_token_id is not None else [])
  datum = types.Datum(
    model_input=types.ModelInput.from_ints(tokens=(prompt + completion)[:-1]),
    loss_fn_inputs=cast(Any, {"target_tokens": (prompt + completion)[1:], "weights": ([0.0] * len(prompt) + [1.0] * len(completion))[1:]}),
  )
  out = trainer.forward_backward([datum], "cross_entropy").result()
  trainer.optim_step(types.AdamParams(learning_rate=lr, grad_clip_norm=1.0)).result()
  loss = float(out.metrics.get("loss:sum", 0.0)) / len(completion)
  assert math.isfinite(loss), f"non-finite SFT loss: {loss!r}"
  return loss


def run_sft_overfit_and_resume(mode: str) -> None:
  lr = 1e-3 if mode == "lora" else 1e-5
  extra = {"weight_sync": "full"} if mode == "full" else {}
  with open_model(mode=mode, recipe="sft", **extra) as (tr, tok):
    l0 = sft_step(tr, tok, 0.0)
    for _ in range(max(steps(), 2)):
      sft_step(tr, tok, lr)
    l1 = sft_step(tr, tok, 0.0)
    assert (l0 - l1) / (abs(l0) or 1.0) >= 0.02, f"loss did not drop: {l0:.4f} -> {l1:.4f}"
    assert isinstance(http_json(f"/api/v1/openrl/models/{tr.model_id}"), dict)

    ckpt = tr.save_state("sft-final").result().path
    assert ckpt.startswith("tinker://")
    with open_model(mode=mode, recipe="sft", from_state=ckpt, **extra) as (resumed, _):
      l_resumed = sft_step(resumed, tok, 0.0)
      assert l_resumed < l0 and l_resumed <= l1 * 1.25 + 0.05, f"resumed loss {l_resumed:.4f} did not match trained {l1:.4f} (initial {l0:.4f})"

    if mode == "lora":
      out = (
        tr.save_weights_and_get_sampling_client()
        .result()
        .sample(
          prompt=types.ModelInput.from_ints(tok.encode("Question: What is 2 + 2?\nAnswer:", add_special_tokens=False)),
          num_samples=1,
          sampling_params=types.SamplingParams(max_tokens=8, temperature=0.0),
        )
        .result()
      )
      assert out.sequences and "4" in tok.decode(out.sequences[0].tokens, skip_special_tokens=True)


@pytest.mark.lora
def test_sft_lora() -> None:
  run_sft_overfit_and_resume("lora")


@pytest.mark.fft
def test_sft_full() -> None:
  run_sft_overfit_and_resume("full")
