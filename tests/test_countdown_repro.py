"""Unit tests for the Countdown score-centering reproduction script."""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import random
import sys
import unittest
from pathlib import Path

from server.accelerators import check_supported
from server.api_server import resolve_settings
from training.losses import parse_loss_config
from training.types import check_master_dtype, check_sampler_dtype

_SCRIPT_PATH = Path(__file__).resolve().parents[1] / "examples" / "score_centering" / "countdown_repro.py"
_SPEC = importlib.util.spec_from_file_location("countdown_repro", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
countdown_repro = importlib.util.module_from_spec(_SPEC)
sys.modules[_SPEC.name] = countdown_repro
_SPEC.loader.exec_module(countdown_repro)


class TestCountdownReproConfig(unittest.TestCase):
  def test_hardware_and_precision_matrix_validates_against_server(self) -> None:
    for trainer_accel in ("gpu", "tpu"):
      for sampler_accel in ("gpu", "tpu"):
        for sampler_dtype in ("bfloat16", "fp8"):
          for master_dtype in ("float32", "bfloat16"):
            cfg = countdown_repro.parse_config(
              [
                "--trainer-accel",
                trainer_accel,
                "--sampler-accel",
                sampler_accel,
                "--sampler-dtype",
                sampler_dtype,
                "--master-dtype",
                master_dtype,
              ]
            )
            meta = countdown_repro.build_user_metadata(cfg)
            settings = resolve_settings(meta)
            self.assertEqual(settings.fine_tuning_type, "full")
            self.assertEqual(settings.trainer_accel_prefs, trainer_accel)
            self.assertEqual(settings.sampler_accel_prefs, sampler_accel)
            self.assertEqual(settings.sampler_dtype, sampler_dtype)
            self.assertEqual(settings.master_dtype, master_dtype)
            check_master_dtype("full", settings.master_dtype)
            check_sampler_dtype("full", settings.sampler_dtype, settings.sampler_accel_prefs)
            check_supported(
              "full",
              settings.trainer_backend,
              settings.trainer_accel_prefs,
              settings.sampler_accel_prefs,
              settings.exclusive,
              settings.trainer_device_count,
              settings.sampler_device_count,
            )

  def test_methods_validate_against_loss_parser(self) -> None:
    expected = {
      "is": (None, None, False),
      "mis": (0.5, 5.0, False),
      "sc_mis": (0.5, 5.0, True),
    }
    for method, (rho_min, rho_max, sc) in expected.items():
      cfg = countdown_repro.parse_config(["--method", method])
      loss_fn, loss_fn_config = countdown_repro.build_loss_spec(cfg)
      parsed = parse_loss_config(loss_fn, loss_fn_config)
      self.assertEqual(loss_fn, "importance_sampling")
      self.assertEqual(parsed.mis_rho_min, rho_min)
      self.assertEqual(parsed.mis_rho_max, rho_max)
      self.assertEqual(parsed.score_centering, sc)

  def test_rejects_gpu_only_fp8_mode_on_tpu_sampler(self) -> None:
    with self.assertRaisesRegex(ValueError, "GPU-only"):
      countdown_repro.parse_config(["--sampler-accel", "tpu", "--sampler-dtype", "fp8_per_block"])

  def test_dry_run_prints_resolved_json(self) -> None:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
      countdown_repro.main(["--method", "sc_mis", "--trainer-accel", "gpu", "--sampler-accel", "tpu", "--sampler-dtype", "fp8", "--dry-run"])
    payload = json.loads(buf.getvalue())
    self.assertEqual(payload["loss_fn"], "importance_sampling")
    self.assertEqual(payload["loss_fn_config"], {"mis_rho_min": 0.5, "mis_rho_max": 5.0, "score_centering": 1.0})
    self.assertTrue(payload["record_stability_info"])
    self.assertEqual(payload["topk_sample_logprobs"], 32)
    self.assertEqual(payload["user_metadata"]["openrl.exclusive"], "true")

  def test_countdown_scoring_and_generation(self) -> None:
    rng = random.Random(42)
    nums, target = countdown_repro.generate_countdown_problem(rng)
    self.assertEqual(len(nums), 4)
    self.assertGreaterEqual(target, 10)

    self.assertEqual(countdown_repro.score_countdown("Reasoning... <answer>(7 + 5) * 3 + 2</answer>", [2, 3, 5, 7], 38), 1.0)
    self.assertEqual(countdown_repro.score_countdown("<answer>7 + 7 + 7 + 7</answer>", [2, 3, 5, 7], 28), 0.1)
    self.assertEqual(countdown_repro.score_countdown("<answer>1 / 0</answer>", [1, 0, 2, 3], 1), 0.1)
    self.assertEqual(countdown_repro.score_countdown("no tags here", [2, 3, 5, 7], 38), 0.0)


if __name__ == "__main__":
  unittest.main()
