"""E2E GSM8K RL convergence and trainer/sampler parity checks."""

from __future__ import annotations

import asyncio
import json
import logging
import math
import os
import re
import shutil
import statistics
from typing import Any

import pytest

from tests.e2e.helpers import MODEL_ID_RE, accel, base_url, build_tags, delete_model, log_root, model_name, scoped_tags, steps

pytestmark = pytest.mark.e2e

# Trainer->sampler parity tolerances: (max_|kl_v1|, max_kl_v2, max_logprob_diff).
PRECISION_BOUNDS: dict[tuple[str, str], tuple[float, float, float]] = {
  ("bfloat16", "bfloat16"): (0.015, 0.02, 5.0),
  ("bfloat16", "float32"): (0.015, 0.02, 5.0),
  ("bfloat16", "fp8"): (0.03, 0.05, 8.0),
  ("float32", "bfloat16"): (0.015, 0.02, 5.0),
  ("float32", "float32"): (0.005, 0.005, 1.0),
}


def run_gsm8k(name: str, *, mode: str = "lora", **metadata: str) -> list[dict[str, Any]]:
  from tinker_cookbook.completers import TinkerTokenCompleter
  from tinker_cookbook.recipes.math_rl.math_env import Gsm8kDatasetBuilder
  from tinker_cookbook.rl import train as rl_train
  from tinker_cookbook.rl.metric_util import RLTestSetEvaluator

  model, n_steps = model_name(), steps()
  if "gemma" in model.lower():
    import importlib

    importlib.import_module("harvey_labs.renderers.gemma4_renderer")

  log_dir = log_root() / name
  shutil.rmtree(log_dir, ignore_errors=True)
  log_dir.mkdir(parents=True, exist_ok=True)
  renderer = "gemma4" if "gemma" in model.lower() else ("qwen3" if "Qwen3" in model and "Instruct" not in model else "qwen3_instruct")
  gpb, gsize, max_toks = int(os.getenv("GROUPS_PER_BATCH", "16")), int(os.getenv("GROUP_SIZE", "8")), int(os.getenv("MAX_TOKENS", "256"))
  eval_every = int(os.getenv("EVAL_EVERY", str(max(n_steps, 1))))
  eval_samples, eval_temp = int(os.getenv("EVAL_SAMPLES", "64")), float(os.getenv("EVAL_TEMPERATURE", "0.0"))
  lr = float(os.getenv("LR") or ("4e-4" if mode == "lora" else "2e-5"))

  # RLTestSetEvaluator hardcodes temperature=1.0; override to decode greedily on held-out GSM8K.
  class GreedyEvaluator(RLTestSetEvaluator):
    async def __call__(self, sampling_client: Any, *, rollout_summary_export: Any = None, store: Any = None) -> dict[str, float]:
      policy = TinkerTokenCompleter(sampling_client, max_tokens=self.max_tokens, temperature=eval_temp)
      return await self.eval_token_completer(policy, rollout_summary_export=rollout_summary_export, store=store)

  async def run() -> None:
    train_ds, eval_ds = await Gsm8kDatasetBuilder(batch_size=gpb, model_name_for_tokenizer=model, renderer_name=renderer, group_size=gsize, seed=0)()
    evaluators: list[Any] = []
    if eval_ds is not None and eval_every > 0:
      if eval_samples > 0:
        eval_ds.ds = eval_ds.ds.select(range(min(eval_samples, len(eval_ds.ds))))
      evaluators = [lambda ds=eval_ds: GreedyEvaluator(ds, max_tokens=max_toks, name="test", num_groups_to_log=0)]

    async def train_only() -> tuple[Any, None]:
      return train_ds, None

    await rl_train.main(
      rl_train.Config(
        recipe_name="math_rl",
        learning_rate=lr,
        dataset_builder=train_only,  # type: ignore[arg-type]
        model_name=model,
        renderer_name=renderer,
        lora_rank=32,
        max_tokens=max_toks,
        temperature=1.0,
        log_path=str(log_dir),
        base_url=base_url(),
        eval_every=eval_every,
        evaluator_builders=evaluators,
        save_every=0,
        max_steps=n_steps,
        num_substeps=1,
        num_groups_to_log=0,
        loss_fn="importance_sampling",
        kl_penalty_coef=0.0,
        kl_discount_factor=0.0,
      )
    )

  # Capture model_id from SDK logs so finally always frees workers even if training fails mid-run.
  captured: set[str] = set()

  class ModelIdTracker(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
      captured.update(MODEL_ID_RE.findall(record.getMessage()))

  tracker = ModelIdTracker()
  sdk_logger = logging.getLogger("tinker")
  sdk_logger.addHandler(tracker)
  prev_key = os.environ.get("TINKER_API_KEY")
  os.environ.setdefault("TINKER_API_KEY", "tml-dummy-key")
  try:
    with scoped_tags(build_tags(mode=mode, recipe="rl", **metadata)):
      asyncio.run(run())
  finally:
    sdk_logger.removeHandler(tracker)
    if prev_key is None:
      os.environ.pop("TINKER_API_KEY", None)
    if (log_file := log_dir / "logs.log").exists():
      captured.update(MODEL_ID_RE.findall(log_file.read_text(errors="replace")))
    if (ckpt := log_dir / "checkpoints.jsonl").exists():
      captured.update(re.findall(r"tinker://([a-z0-9-]+(?::train:\d+)?)/", ckpt.read_text()))
    for mid in sorted(captured):
      delete_model(mid)

  return [json.loads(line) for line in (log_dir / "metrics.jsonl").read_text().splitlines() if line.strip()]


def check_gsm8k(mode: str) -> None:
  label = f"gsm8k_{mode} ({model_name()})"
  rows = run_gsm8k(f"gsm8k_{mode}", mode=mode)
  train = [r for r in rows if "optim/kl_sample_train_v1" in r]
  assert len(train) >= steps(), f"{label}: expected >= {steps()} train steps, got {len(train)}"

  t_dtype = os.getenv("TRAINER_DTYPE") or "bfloat16"
  s_raw = os.getenv("SAMPLER_DTYPE") or "bfloat16"
  s_dtype = "fp8" if s_raw.startswith("fp8") else s_raw
  bounds = PRECISION_BOUNDS.get((t_dtype, s_dtype))
  assert bounds is not None, f"{label}: unsupported dtype pair ({t_dtype}, {s_dtype}); expected one of {sorted(PRECISION_BOUNDS)}"
  max_kl_v1, max_kl_v2, max_diff = bounds

  v1 = [float(r["optim/kl_sample_train_v1"]) for r in train]
  v2 = [float(r["optim/kl_sample_train_v2"]) for r in train]
  ent = [float(r["optim/entropy"]) for r in train]
  gn_all = [float(r["grad_norm:mean"]) for r in train]
  gn = [float(r["grad_norm:mean"]) for r in train if float(r.get("env/all/by_group/frac_mixed", 1.0)) > 0.0]
  mad = [float(r.get("optim/sample_train_max_abs_diff", 0.0)) for r in train]
  for col, vals in (("kl_v1", v1), ("kl_v2", v2), ("entropy", ent), ("grad_norm", gn_all), ("max_abs_diff", mad)):
    assert all(math.isfinite(x) for x in vals), f"{label}: non-finite {col}: {vals!r}"

  assert max(abs(x) for x in v1) < max_kl_v1, f"{label}: |kl_v1| {max(abs(x) for x in v1):.5f} >= {max_kl_v1}"
  assert max(v2) < max_kl_v2, f"{label}: kl_v2 {max(v2):.5f} >= {max_kl_v2}"
  ceil = max(v2[0] * 3.0, 0.004)
  assert max(v2) <= ceil, f"{label}: kl_v2 drifted from step 0 ({max(v2):.5f} > {ceil:.5f})"
  assert max(mad) < max_diff, f"{label}: max_abs_diff {max(mad):.3f} >= {max_diff}"
  if gn:
    assert min(gn) > 1e-4, f"{label}: zero/frozen grad_norm {min(gn):.5f}"
  assert min(ent) >= 0.05 and max(ent) <= 2.5, f"{label}: entropy [{min(ent):.3f}, {max(ent):.3f}] outside [0.05, 2.5]"

  eval_every = int(os.getenv("EVAL_EVERY", str(max(steps(), 1))))
  evals = [r for r in rows if "test/env/all/correct" in r]
  ev_s = ""
  if eval_every > 0:
    assert len(evals) >= 2, f"{label}: expected >= 2 held-out eval rows, got {len(evals)}"
    c0, c1 = float(evals[0]["test/env/all/correct"]), float(evals[-1]["test/env/all/correct"])
    f0, f1 = float(evals[0]["test/env/all/format"]), float(evals[-1]["test/env/all/format"])
    assert all(math.isfinite(x) for x in (c0, c1, f0, f1)), f"{label}: non-finite eval metrics"
    assert (c1 - c0) >= 0.03 or (f1 - f0) >= 0.10, f"{label}: held-out eval did not improve (corr {c0:.3f}->{c1:.3f}, fmt {f0:.3f}->{f1:.3f})"
    ev_s = f" eval_corr={c0:.3f}->{c1:.3f}({c1 - c0:+.3f}) eval_fmt={f0:.3f}->{f1:.3f}({f1 - f0:+.3f})"

  sync_s = [float(r["time/save_checkpoint"]) for r in (train[1:] or train) if "time/save_checkpoint" in r]
  full_sync = mode == "full" and (accel() == "tpu" or (os.getenv("WEIGHT_SYNC") or os.getenv("OPEN_RL_WEIGHT_SYNC_STRATEGY")) == "full")
  max_sync_s = 30.0 if full_sync else 5.0
  assert not sync_s or max(sync_s) <= max_sync_s, f"{label}: slow warm weight sync {max(sync_s):.2f}s > {max_sync_s:.1f}s"

  warm_s = [float(r["time/total"]) for r in train[1:] if "time/total" in r and "test/env/all/correct" not in r]
  if accel() == "tpu" and len(train) >= 3 and warm_s:
    med = statistics.median(warm_s)
    assert max(warm_s) <= max(med * 1.8, med + 15.0), f"{label}: TPU warm-step spike {max(warm_s):.2f}s vs median {med:.2f}s"

  warm_str = f"{statistics.median(warm_s):.1f}s" if warm_s else "-"
  sync_str = f"{max(sync_s):.2f}s" if sync_s else "-"
  print(f"[e2e PASS] {label} ({t_dtype}->{s_dtype}) kl_v1={max(abs(x) for x in v1):.5f} kl_v2={max(v2):.5f}{ev_s} warm={warm_str} sync={sync_str}")


@pytest.mark.lora
def test_gsm8k_lora() -> None:
  check_gsm8k("lora")


@pytest.mark.fft
def test_gsm8k_full() -> None:
  check_gsm8k("full")
