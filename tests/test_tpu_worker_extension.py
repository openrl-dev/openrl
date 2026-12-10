"""The weight-transfer methods mixed into the TPU platform's worker."""

import contextlib
import importlib.util
import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

if importlib.util.find_spec("vllm") is None:
  raise unittest.SkipTest("vllm is not installed")

from server.tpu_weights import FLIPPED_ATTR, SCALE_ATTR
from server.tpu_worker_extension import TPUWeightTransferExtension


class FakeTPUWorker(TPUWeightTransferExtension):
  """The TPU worker attributes the extension reads."""

  def __init__(self, weight_transfer_config, flipped: bool = True, fp8: bool = False):
    linear = torch.nn.Linear(2, 2)
    if fp8:
      linear.weight = torch.nn.Parameter(torch.zeros((2, 2), dtype=torch.float8_e4m3fn), requires_grad=False)
      setattr(linear, SCALE_ATTR, torch.ones(2, dtype=torch.float32))
    self.model = torch.nn.Sequential(linear, torch.nn.LayerNorm(2))
    if flipped:
      setattr(self.model[0], FLIPPED_ATTR, True)
    self.model_runner = MagicMock()
    self.model_runner.get_model.return_value = self.model
    self.vllm_config = SimpleNamespace(weight_transfer_config=weight_transfer_config)


class TPUWeightTransferExtensionTest(unittest.TestCase):
  def setUp(self) -> None:
    self.create_engine = self.enterContext(patch("server.tpu_worker_extension.WeightTransferEngineFactory.create_engine"))
    self.enterContext(patch("server.tpu_worker_extension.set_current_vllm_config", side_effect=lambda config: contextlib.nullcontext()))

  def test_one_engine_on_the_models_device_serves_every_call(self) -> None:
    config = object()
    worker = FakeTPUWorker(config)
    worker.start_weight_update()
    worker.update_weights({"target_weights_path": "/ckpt"})
    worker.finish_weight_update()
    self.create_engine.assert_called_once_with(config, worker.vllm_config, torch.device("cpu"), worker.model)
    engine = self.create_engine.return_value
    engine.start_weight_update.assert_called_once_with()
    engine.update_weights.assert_called_once_with({"target_weights_path": "/ckpt"})
    engine.finish_weight_update.assert_called_once_with()

  def test_each_worker_has_its_own_engine(self) -> None:
    for worker in (FakeTPUWorker(object()), FakeTPUWorker(object())):
      worker.start_weight_update()
    self.assertEqual(self.create_engine.call_count, 2)

  def test_without_a_weight_transfer_config_it_fails(self) -> None:
    with self.assertRaisesRegex(RuntimeError, "Weight transfer not configured"):
      FakeTPUWorker(None).start_weight_update()

  def test_a_model_without_the_flipped_flag_fails_before_any_update(self) -> None:
    with self.assertRaisesRegex(RuntimeError, FLIPPED_ATTR):
      FakeTPUWorker(object(), flipped=False).start_weight_update()
    self.create_engine.assert_not_called()

  def test_fp8_sampler_dtype_fails_if_no_layers_quantized(self) -> None:
    with patch.dict(os.environ, {"OPEN_RL_SAMPLER_DTYPE": "fp8"}, clear=False), self.assertRaisesRegex(RuntimeError, "quantized no layer to FP8"):
      FakeTPUWorker(object(), fp8=False).start_weight_update()
    self.create_engine.assert_not_called()

  def test_fp8_sampler_dtype_succeeds_with_fp8_layers(self) -> None:
    with patch.dict(os.environ, {"OPEN_RL_SAMPLER_DTYPE": "fp8"}, clear=False):
      worker = FakeTPUWorker(object(), fp8=True)
      worker.start_weight_update()
      worker.finish_weight_update()
    self.create_engine.assert_called_once()

  def test_bfloat16_sampler_dtype_fails_if_fp8_layers_present(self) -> None:
    with patch.dict(os.environ, {"OPEN_RL_SAMPLER_DTYPE": "bfloat16"}, clear=False), self.assertRaisesRegex(RuntimeError, "holds 1 FP8 layers"):
      FakeTPUWorker(object(), fp8=True).start_weight_update()
    self.create_engine.assert_not_called()

  def test_lifecycle_guards_reject_out_of_order_calls_and_reset_on_error(self) -> None:
    worker = FakeTPUWorker(object())
    with self.assertRaisesRegex(RuntimeError, "without a matching start_weight_update"):
      worker.update_weights({"target_weights_path": "/ckpt"})
    with self.assertRaisesRegex(RuntimeError, "without a matching start_weight_update"):
      worker.finish_weight_update()

    worker.start_weight_update()
    with self.assertRaisesRegex(RuntimeError, "already active"):
      worker.start_weight_update()

    engine = self.create_engine.return_value
    engine.update_weights.side_effect = RuntimeError("reload boom")
    with self.assertRaisesRegex(RuntimeError, "reload boom"):
      worker.update_weights({"target_weights_path": "/ckpt"})

    # Failed update_weights clears the active flag so the next retry can start cleanly.
    engine.update_weights.side_effect = None
    worker.start_weight_update()
    worker.update_weights({"target_weights_path": "/ckpt"})
    engine.finish_weight_update.side_effect = RuntimeError("finish boom")
    with self.assertRaisesRegex(RuntimeError, "finish boom"):
      worker.finish_weight_update()

    # Failed finish_weight_update also clears the active flag so future reloads are not wedged.
    engine.finish_weight_update.side_effect = None
    worker.start_weight_update()
    worker.update_weights({"target_weights_path": "/ckpt"})
    worker.finish_weight_update()


if __name__ == "__main__":
  unittest.main()
