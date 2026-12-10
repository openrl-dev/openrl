"""E2E Text-to-SQL SFT + GRPO recipe check via examples/text-to-sql/texttosql_sft_grpo.py."""

from __future__ import annotations

import math
import statistics

import pytest

from tests.e2e.helpers import base_url, log_root, model_name, run_script, steps

pytestmark = pytest.mark.e2e


@pytest.mark.lora
@pytest.mark.slow
def test_textsql_lora() -> None:
  rows = run_script(
    "textsql_lora",
    [
      "examples/text-to-sql/texttosql_sft_grpo.py",
      "gemma4_e2b_rl_recipe",
      "phase=full",
      f"base_url={base_url()}",
      f"log_dir={log_root() / 'textsql_lora'}",
      f"model.base_model={model_name()}",
      f"model.tokenizer_name={model_name()}",
      "model.rank=16",
      "dataset.train_limit=64",
      "dataset.rl_train_limit=64",
      "dataset.eval_limit=8",
      "dataset.eval_max_tokens=64",
      "sft.steps=2",
      "sft.eval_every=2",
      f"rl.steps={steps()}",
      "rl.prompts_per_step=4",
      "rl.samples_per_prompt=4",
      "rl.max_tokens=64",
      f"rl.eval_every={max(steps(), 1)}",
      "fine_tuning_type=lora",
    ],
    mode="lora",
  )
  sft_train = [r for r in rows if r.get("phase") == "sft_train"]
  rl_train = [r for r in rows if r.get("phase") == "rl_train"]
  rl_eval = [r for r in rows if r.get("phase") == "rl_eval"]
  assert len(sft_train) >= 2 and all(math.isfinite(float(r["loss"])) for r in sft_train)
  assert len(rl_train) >= steps(), f"expected >= {steps()} rl_train rows, got {len(rl_train)}"
  assert sum(int(r["num_rollouts"]) for r in rl_train) >= steps() * 8
  for r in rl_train:
    for k in ("loss", "reward", "compile_rate", "execution_match"):
      assert math.isfinite(float(r[k])), f"non-finite {k}: {r}"
  mean_compile = statistics.fmean(float(r["compile_rate"]) for r in rl_train)
  mean_reward = statistics.fmean(float(r["reward"]) for r in rl_train)
  assert mean_compile >= 0.30, f"low SQL compile_rate: {mean_compile:.3f}"
  assert mean_reward > 0.30, f"low SQL reward: {mean_reward:.3f}"
  assert rl_eval, "no rl_eval rows recorded"
  ev = rl_eval[-1]
  assert float(ev["execution_match"]) >= 0.25, f"low SQL execution_match: {ev}"
  assert float(ev["similarity"]) >= 0.40, f"low SQL similarity: {ev}"
