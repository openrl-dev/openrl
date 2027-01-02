"""File validation and integration with the installed vLLM weight loader."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from safetensors.torch import save_file

if importlib.util.find_spec("vllm") is None:
  raise unittest.SkipTest("vllm is not installed")

from server.delta_weight_transfer_engine import (
  DeltaSnapshotWeightTransferEngine,
  _has_fp8_weights,
  check_weight_dtype,
  install_fp8_lm_head_hook,
  read_sparse_patches,
  read_weight_metadata,
)


def write_delta(path, names=None, shapes=None, tensors=None, **metadata):
  path = Path(path)
  path.mkdir(exist_ok=True)
  info = {
    "format": "sparse_delta",
    "format_version": 2,
    "layer_names": names if names is not None else ["q_proj.weight"],
    "layer_shapes": shapes if shapes is not None else [[4, 2]],
  }
  info.update(metadata)
  (path / "metadata.json").write_text(json.dumps(info))
  save_file(
    tensors if tensors is not None else {"0.indices": torch.tensor([1, 6], dtype=torch.int32), "0.values": torch.tensor([7.0, 9.0])},
    path / "delta.safetensors",
  )
  return info


class PatchFileTest(unittest.TestCase):
  def test_mixed_dtypes_preserved(self):
    with tempfile.TemporaryDirectory() as directory:
      path = Path(directory)
      metadata = write_delta(
        path,
        names=["norm", "projection"],
        shapes=[[2], [2]],
        tensors={
          "0.indices": torch.tensor([0], dtype=torch.int32),
          "0.values": torch.tensor([3.0], dtype=torch.float32),
          "1.indices": torch.tensor([1], dtype=torch.int32),
          "1.values": torch.tensor([4.0], dtype=torch.bfloat16),
        },
      )
      patches = read_sparse_patches(path, metadata)
      self.assertEqual([p.values.dtype for p in patches], [torch.float32, torch.bfloat16])
      self.assertEqual(patches[1].indices.dtype, torch.int32)

  def test_rejects_legacy_and_malformed_payloads(self):
    for change in ({"format_version": 1}, {"layer_shapes": []}, {"layer_shapes": [[-1, 2]]}, {"layer_names": [""]}):
      with self.subTest(change=change), tempfile.TemporaryDirectory() as directory:
        path = Path(directory)
        metadata = write_delta(path)
        metadata.update(change)
        with self.assertRaises(ValueError):
          read_sparse_patches(path, metadata)

  def test_missing_values_is_not_silent_noop(self):
    with tempfile.TemporaryDirectory() as directory:
      path = Path(directory)
      metadata = write_delta(path, tensors={"0.indices": torch.tensor([1], dtype=torch.int32)})
      with self.assertRaises(ValueError):
        read_sparse_patches(path, metadata)

  def test_empty_patch_file(self):
    with tempfile.TemporaryDirectory() as directory:
      path = Path(directory)
      write_delta(path, names=[], shapes=[], tensors={})
      self.assertEqual(read_sparse_patches(path, read_weight_metadata(path)), [])


class PackedModel(torch.nn.Module):
  """Native loader with packing and rank slicing, exercised by upstream helper."""

  def __init__(self, rank=0, world_size=1):
    super().__init__()
    self.rank = rank
    self.rows = 4 // world_size
    self.qkv = torch.nn.Parameter(torch.zeros(3 * self.rows, 2))
    self.bias = torch.nn.Parameter(torch.zeros(3 * self.rows))
    self.fail_after_write = False

  def load_weights(self, weights):
    loaded = set()
    for name, value in weights:
      projection, kind = name.split(".")
      offset = {"q_proj": 0, "k_proj": 1, "v_proj": 2}[projection] * self.rows
      destination = self.bias if kind == "bias" else self.qkv
      destination.data[offset : offset + self.rows].copy_(value[self.rank * self.rows : (self.rank + 1) * self.rows])
      loaded.add(name)
      if self.fail_after_write:
        raise RuntimeError("injected loader failure")
    return loaded


class FlippedModel(PackedModel):
  """PackedModel as the TPU platform leaves it: marked as holding transposed weights."""

  def __init__(self, extra_layers: int = 0):
    super().__init__()
    self._tpu_weight_flipped = True
    self.flag_during_load = None
    self.extra = torch.nn.ModuleList(torch.nn.Linear(2, 2) for _ in range(extra_layers))
    for layer in self.extra:
      layer._tpu_weight_flipped = True

  def load_weights(self, weights):
    self.flag_during_load = self._tpu_weight_flipped
    return super().load_weights(weights)


class WeightTransferEngineTest(unittest.TestCase):
  def make_engine(self, weights_model, **model_config_kwargs):
    config = SimpleNamespace(parallel_config=SimpleNamespace(), model_config=SimpleNamespace(**model_config_kwargs))
    return DeltaSnapshotWeightTransferEngine(None, config, torch.device("cpu"), weights_model)

  def apply(self, engine, directory):
    engine.start_weight_update()
    with patch("torch.accelerator.synchronize"):
      engine.update_weights({"target_weights_path": directory})
    engine.finish_weight_update()

  def test_native_packing_and_tp_shards_match_dense_loader(self):
    for world_size in (1, 2):
      for rank in range(world_size):
        with self.subTest(world_size=world_size, rank=rank), tempfile.TemporaryDirectory() as directory:
          model = PackedModel(rank, world_size)
          expected = PackedModel(rank, world_size)
          names = ["q_proj.weight", "k_proj.bias", "v_proj.weight"]
          shapes = [[4, 2], [4], [4, 2]]
          tensors = {}
          dense = []
          for i, (name, shape) in enumerate(zip(names, shapes, strict=True)):
            indices = torch.tensor([0, 3], dtype=torch.int32)
            values = torch.tensor([float(i + 1), float(i + 4)])
            tensors[f"{i}.indices"] = indices
            tensors[f"{i}.values"] = values
            value = torch.zeros(shape)
            value.view(-1)[indices.long()] = values
            dense.append((name, value))
          write_delta(directory, names, shapes, tensors)
          engine = self.make_engine(model)
          pointers = (model.qkv.data_ptr(), model.bias.data_ptr())
          self.apply(engine, directory)
          expected.load_weights(dense)
          self.assertTrue(torch.equal(model.qkv, expected.qkv))
          self.assertTrue(torch.equal(model.bias, expected.bias))
          self.assertEqual(pointers, (model.qkv.data_ptr(), model.bias.data_ptr()))

  def test_invalid_indices_and_nan_fail_before_any_writes(self):
    for indices, values in [([-1], [1.0]), ([8], [1.0]), ([1, 1], [1.0, 2.0]), ([1], [float("nan")])]:
      with self.subTest(indices=indices, values=values), tempfile.TemporaryDirectory() as directory:
        model = PackedModel()
        write_delta(directory, tensors={"0.indices": torch.tensor(indices, dtype=torch.int32), "0.values": torch.tensor(values)})
        engine = self.make_engine(model)
        with self.assertRaises(ValueError):
          self.apply(engine, directory)
        self.assertEqual(torch.count_nonzero(model.qkv), 0)

  def test_loader_failure_propagates(self):
    with tempfile.TemporaryDirectory() as directory:
      model = PackedModel()
      model.fail_after_write = True
      engine = self.make_engine(model)
      write_delta(directory)
      with self.assertRaisesRegex(RuntimeError, "injected loader failure"):
        self.apply(engine, directory)

  def test_repeated_and_empty_updates_preserve_unchanged_values(self):
    with tempfile.TemporaryDirectory() as directory:
      model = PackedModel()
      engine = self.make_engine(model)
      write_delta(directory)
      self.apply(engine, directory)
      baseline = model.qkv.detach().clone()
      self.apply(engine, directory)
      write_delta(directory, names=[], shapes=[], tensors={})
      self.apply(engine, directory)
      self.assertTrue(torch.equal(model.qkv, baseline))

  def test_dense_checkpoint_uses_reload_lifecycle(self):
    with tempfile.TemporaryDirectory() as directory:
      save_file({"q_proj.weight": torch.ones(4, 2)}, Path(directory) / "model.safetensors")
      engine = self.make_engine(PackedModel())
      with (
        patch("server.delta_weight_transfer_engine.initialize_layerwise_reload") as start,
        patch("server.delta_weight_transfer_engine.finalize_layerwise_reload") as finish,
      ):
        self.apply(engine, directory)
        start.assert_called_once_with(engine.model)
        finish.assert_called_once_with(engine.model, engine.model_config)
      self.assertTrue(torch.equal(engine.model.qkv[:4], torch.ones(4, 2)))

  def reload_flipped(self, directory, transpose_again: bool) -> FlippedModel:
    save_file({"q_proj.weight": torch.ones(4, 2)}, Path(directory) / "model.safetensors")
    model = FlippedModel()

    def finalize(model, model_config):
      # The TPU platform's post-processing transposes the layer and sets the flag again.
      model._tpu_weight_flipped = transpose_again

    with (
      patch("server.delta_weight_transfer_engine.initialize_layerwise_reload"),
      patch("server.delta_weight_transfer_engine.finalize_layerwise_reload", side_effect=finalize),
    ):
      self.apply(self.make_engine(model), directory)
    return model

  def test_dense_reload_clears_the_tpu_flag_first(self):
    with tempfile.TemporaryDirectory() as directory:
      model = self.reload_flipped(directory, transpose_again=True)
      self.assertFalse(model.flag_during_load)
      self.assertTrue(model._tpu_weight_flipped)
      self.assertTrue(torch.equal(model.qkv[:4], torch.ones(4, 2)))

  def test_dense_reload_fails_when_a_tpu_layer_is_left_untransposed(self):
    with tempfile.TemporaryDirectory() as directory, self.assertRaisesRegex(RuntimeError, "1 of 1 TPU linear layers were not reloaded"):
      self.reload_flipped(directory, transpose_again=False)

  def test_sparse_deltas_are_refused_on_tpu_weights(self):
    with tempfile.TemporaryDirectory() as directory:
      model = FlippedModel()
      write_delta(directory)
      with self.assertRaisesRegex(ValueError, "weight_sync_strategy=full"):
        self.apply(self.make_engine(model), directory)
      self.assertEqual(torch.count_nonzero(model.qkv), 0)

  def test_dense_reload_retry_still_verifies_layers_cleared_by_failed_attempt(self):
    with tempfile.TemporaryDirectory() as directory:
      save_file({"q_proj.weight": torch.ones(4, 2)}, Path(directory) / "model.safetensors")
      model = FlippedModel(extra_layers=1)
      engine = self.make_engine(model)

      # First attempt fails after clearing flags: only the root layer gets re-flipped, extra[0] stays clear.
      def partial_finalize(m, model_config):
        m._tpu_weight_flipped = True

      with (
        patch("server.delta_weight_transfer_engine.initialize_layerwise_reload"),
        patch("server.delta_weight_transfer_engine.finalize_layerwise_reload", side_effect=partial_finalize),
      ):
        with self.assertRaisesRegex(RuntimeError, "1 of 2 TPU linear layers were not reloaded"):
          self.apply(engine, directory)
        self.assertFalse(model.extra[0]._tpu_weight_flipped)
        # Retry on the same replica: extra[0] is still unflipped, so the retry must still fail.
        with self.assertRaisesRegex(RuntimeError, "1 of 2 TPU linear layers were not reloaded"):
          self.apply(engine, directory)

      # Once the retry re-flips all original TPU layers, it succeeds.
      def full_finalize(m, model_config):
        m._tpu_weight_flipped = True
        m.extra[0]._tpu_weight_flipped = True

      with (
        patch("server.delta_weight_transfer_engine.initialize_layerwise_reload"),
        patch("server.delta_weight_transfer_engine.finalize_layerwise_reload", side_effect=full_finalize),
      ):
        self.apply(engine, directory)
      self.assertTrue(model._tpu_weight_flipped)
      self.assertTrue(model.extra[0]._tpu_weight_flipped)

  def test_sparse_deltas_stay_refused_after_failed_full_reload_clears_flags(self):
    with tempfile.TemporaryDirectory() as full_dir, tempfile.TemporaryDirectory() as delta_dir:
      save_file({"q_proj.weight": torch.ones(4, 2)}, Path(full_dir) / "model.safetensors")
      write_delta(delta_dir)
      model = FlippedModel()
      model.fail_after_write = True
      engine = self.make_engine(model)

      with (
        patch("server.delta_weight_transfer_engine.initialize_layerwise_reload"),
        patch("server.delta_weight_transfer_engine.finalize_layerwise_reload"),
        self.assertRaisesRegex(RuntimeError, "injected loader failure"),
      ):
        self.apply(engine, full_dir)
      self.assertFalse(model._tpu_weight_flipped)

      model.qkv.data.zero_()
      model.fail_after_write = False
      with self.assertRaisesRegex(ValueError, "weight_sync_strategy=full"):
        self.apply(engine, delta_dir)
      self.assertEqual(torch.count_nonzero(model.qkv), 0)

  def test_check_weight_dtype_validates_metadata(self):
    check_weight_dtype({}, torch.bfloat16)
    check_weight_dtype({"dtype": "bfloat16"}, torch.bfloat16)
    check_weight_dtype({"dtype": "float32"}, torch.bfloat16)
    with self.assertRaisesRegex(ValueError, "Unsupported checkpoint dtype"):
      check_weight_dtype({"dtype": "int8"}, torch.bfloat16)

  def test_sparse_deltas_patch_fp8_model_via_cpu_shadow(self):
    class Fp8Model(PackedModel):
      def __init__(self):
        super().__init__()
        self.fp8_param = torch.nn.Parameter(torch.zeros(4, 2, dtype=torch.float8_e4m3fn), requires_grad=False)

    with tempfile.TemporaryDirectory() as base_dir, tempfile.TemporaryDirectory() as delta_dir:
      save_file({"q_proj.weight": torch.zeros(4, 2, dtype=torch.bfloat16)}, Path(base_dir) / "model.safetensors")
      model = Fp8Model()
      self.assertTrue(_has_fp8_weights(model))
      write_delta(delta_dir, base_model=base_dir, dtype="bfloat16")
      engine = self.make_engine(model)
      with (
        patch("server.delta_weight_transfer_engine.initialize_layerwise_reload") as start,
        patch("server.delta_weight_transfer_engine.finalize_layerwise_reload") as finish,
        patch("server.delta_weight_transfer_engine.refresh_fp8_lm_head_caches") as refresh,
      ):
        self.apply(engine, delta_dir)
        start.assert_called_once_with(model)
        finish.assert_called_once_with(model, engine.model_config)
        refresh.assert_called_once_with(model)
      expected = torch.zeros(4, 2, dtype=torch.bfloat16)
      expected.view(-1)[torch.tensor([1, 6])] = torch.tensor([7.0, 9.0], dtype=torch.bfloat16)
      self.assertTrue(torch.equal(model.qkv[:4], expected.to(model.qkv.dtype)))

      # Empty sparse delta should skip layerwise reload.
      write_delta(delta_dir, names=[], shapes=[], tensors={}, base_model=base_dir)
      with patch("server.delta_weight_transfer_engine.initialize_layerwise_reload") as start:
        self.apply(engine, delta_dir)
        start.assert_not_called()

  def test_sparse_deltas_patch_marlin_repacked_fp8_model_via_cpu_shadow(self):
    class MarlinPackedFp8Model(PackedModel):
      def __init__(self):
        super().__init__()
        # On non-Hopper GPUs (e.g. L4), Marlin repacks FP8 weights into int32.
        self.marlin_weight = torch.nn.Parameter(torch.zeros(4, 1, dtype=torch.int32), requires_grad=False)

    with tempfile.TemporaryDirectory() as base_dir, tempfile.TemporaryDirectory() as delta_dir:
      save_file({"q_proj.weight": torch.zeros(4, 2, dtype=torch.bfloat16)}, Path(base_dir) / "model.safetensors")
      model = MarlinPackedFp8Model()
      self.assertFalse(_has_fp8_weights(model))
      self.assertTrue(_has_fp8_weights(model, SimpleNamespace(quantization="fp8_per_block")))
      write_delta(delta_dir, base_model=base_dir, dtype="bfloat16")
      engine = self.make_engine(model, quantization="fp8_per_block")
      with (
        patch("server.delta_weight_transfer_engine.initialize_layerwise_reload") as start,
        patch("server.delta_weight_transfer_engine.finalize_layerwise_reload") as finish,
        patch("server.delta_weight_transfer_engine.refresh_fp8_lm_head_caches") as refresh,
        patch("server.delta_weight_transfer_engine.load_checkpoint_weight_patches") as direct_patch,
      ):
        self.apply(engine, delta_dir)
        start.assert_called_once_with(model)
        finish.assert_called_once_with(model, engine.model_config)
        refresh.assert_called_once_with(model)
        direct_patch.assert_not_called()
      expected = torch.zeros(4, 2, dtype=torch.bfloat16)
      expected.view(-1)[torch.tensor([1, 6])] = torch.tensor([7.0, 9.0], dtype=torch.bfloat16)
      self.assertTrue(torch.equal(model.qkv[:4], expected.to(model.qkv.dtype)))

  def test_full_then_sparse_preserves_full_checkpoint_baseline_for_quantized_shadow(self):
    import os

    class MarlinPackedFp8Model(PackedModel):
      def __init__(self):
        super().__init__()
        self.marlin_weight = torch.nn.Parameter(torch.zeros(4, 1, dtype=torch.int32), requires_grad=False)

    with tempfile.TemporaryDirectory() as base_dir, tempfile.TemporaryDirectory() as full_dir, tempfile.TemporaryDirectory() as delta_dir:
      # Original base weights are all zeros; full checkpoint F sets them to 5s/6s.
      save_file({"q_proj.weight": torch.zeros(4, 2, dtype=torch.bfloat16)}, Path(base_dir) / "model.safetensors")
      full_weights = torch.full((4, 2), 5.0, dtype=torch.bfloat16)
      full_weights[0, 1] = 6.0
      save_file({"q_proj.weight": full_weights}, Path(full_dir) / "model.safetensors")
      write_delta(
        delta_dir,
        base_model=base_dir,
        dtype="bfloat16",
        tensors={"0.indices": torch.tensor([0], dtype=torch.int32), "0.values": torch.tensor([7.0], dtype=torch.bfloat16)},
      )

      model = MarlinPackedFp8Model()
      engine = self.make_engine(model, model=base_dir, quantization="fp8_per_block")
      with (
        patch.dict(os.environ, {"OPEN_RL_WEIGHT_SYNC_STRATEGY": "delta"}),
        patch("server.delta_weight_transfer_engine.initialize_layerwise_reload"),
        patch("server.delta_weight_transfer_engine.finalize_layerwise_reload"),
        patch("server.delta_weight_transfer_engine.refresh_fp8_lm_head_caches"),
      ):
        self.apply(engine, full_dir)
        self.assertIsNotNone(engine._cpu_shadow)
        self.apply(engine, delta_dir)

      expected = full_weights.clone()
      expected.view(-1)[0] = 7.0
      self.assertTrue(torch.equal(model.qkv[:4], expected.to(model.qkv.dtype)))

      # Under weight_sync_strategy=full, full reloads must not allocate a CPU shadow.
      full_only_engine = self.make_engine(MarlinPackedFp8Model(), model=base_dir, quantization="fp8_per_block")
      with (
        patch.dict(os.environ, {"OPEN_RL_WEIGHT_SYNC_STRATEGY": "full"}),
        patch("server.delta_weight_transfer_engine.initialize_layerwise_reload"),
        patch("server.delta_weight_transfer_engine.finalize_layerwise_reload"),
        patch("server.delta_weight_transfer_engine.refresh_fp8_lm_head_caches"),
      ):
        self.apply(full_only_engine, full_dir)
        self.assertIsNone(full_only_engine._cpu_shadow)

  def test_sparse_deltas_refuse_tpu_fp8_before_cpu_shadow_path(self):
    class TpuFp8Model(FlippedModel):
      def __init__(self):
        super().__init__()
        self.fp8_param = torch.nn.Parameter(torch.zeros(4, 2, dtype=torch.float8_e4m3fn), requires_grad=False)

    with tempfile.TemporaryDirectory() as delta_dir:
      model = TpuFp8Model()
      self.assertTrue(_has_fp8_weights(model))
      write_delta(delta_dir)
      engine = self.make_engine(model)
      with (
        patch.object(engine, "_apply_sparse_patches_via_shadow") as shadow_apply,
        self.assertRaisesRegex(ValueError, "weight_sync_strategy=full"),
      ):
        self.apply(engine, delta_dir)
      shadow_apply.assert_not_called()

  def test_fp8_lm_head_hook_is_opt_in_and_skipped_on_tpu_or_without_cuda(self):
    import os

    with patch.dict(os.environ, {}, clear=True):
      install_fp8_lm_head_hook()

    with (
      patch.dict(os.environ, {"OPEN_RL_FP8_LM_HEAD": "1"}, clear=True),
      patch("server.delta_weight_transfer_engine.on_tpu_platform", return_value=True),
      patch("torch.cuda.is_available", return_value=True),
    ):
      install_fp8_lm_head_hook()

    with (
      patch.dict(os.environ, {"OPEN_RL_FP8_LM_HEAD": "1"}, clear=True),
      patch("server.delta_weight_transfer_engine.on_tpu_platform", return_value=False),
      patch("torch.cuda.is_available", return_value=False),
    ):
      install_fp8_lm_head_hook()
