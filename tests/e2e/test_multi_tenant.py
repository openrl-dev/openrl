"""E2E multi-tenant concurrency and model-family isolation checks."""

from __future__ import annotations

import concurrent.futures
import multiprocessing
import os

import pytest

from tests.e2e.helpers import model_name, open_model, steps
from tests.e2e.test_gsm8k import run_gsm8k
from tests.e2e.test_rl import run_rl_steps

pytestmark = pytest.mark.e2e


def gsm8k_step_count(name: str, mode: str) -> int:
  return sum("optim/kl_sample_train_v1" in r for r in run_gsm8k(name, mode=mode))


@pytest.mark.multi_tenant
def test_multi_family_lora() -> None:
  m1, m2 = model_name(), os.getenv("SECOND_MODEL", "google/gemma-4-e2b")
  assert m1 != m2

  def run_one(m: str) -> list[float]:
    with open_model(m, mode="lora", recipe="rl") as (tr, tok):
      return run_rl_steps(tr, tok, "importance_sampling", steps())

  with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    a, b = list(pool.map(run_one, [m1, m2]))
  assert max(a) > 0.0 and max(b) > 0.0


def run_concurrent_gsm8k(mode: str) -> None:
  ctx = multiprocessing.get_context("spawn")
  with concurrent.futures.ProcessPoolExecutor(max_workers=2, mp_context=ctx) as pool:
    for f in [pool.submit(gsm8k_step_count, f"{mode}_x2_{j}", mode) for j in ("a", "b")]:
      assert f.result() >= steps()


@pytest.mark.multi_tenant
@pytest.mark.slow
def test_gsm8k_concurrent_lora_x2() -> None:
  run_concurrent_gsm8k("lora")


@pytest.mark.multi_tenant
@pytest.mark.slow
def test_gsm8k_concurrent_fft_x2() -> None:
  run_concurrent_gsm8k("full")
