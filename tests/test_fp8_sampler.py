"""Unit tests for GPU FP8 sampler precision modes, env plumbing, and API validation."""

import json
import os
import unittest
from unittest.mock import patch

from server import api_server
from server.model_metadata import TrainingModelMetadata
from server.session_registry import SessionRegistry
from server.store import InMemoryStateStore
from server.vllm_options import ENGINE_ENV, engine_args, sampler_precision_engine_kwargs, serve_args
from server.worker_manager import worker_env
from training.types import FP8_SAMPLER_DTYPES, SAMPLER_DTYPES, check_sampler_dtype


class SamplerDtypeValidationTest(unittest.TestCase):
  def test_supported_sampler_dtypes(self) -> None:
    self.assertEqual(SAMPLER_DTYPES, ("float32", "bfloat16", "fp8", "fp8_per_block", "fp8_per_tensor"))
    self.assertEqual(FP8_SAMPLER_DTYPES, ("fp8", "fp8_per_block", "fp8_per_tensor"))
    for dtype in SAMPLER_DTYPES:
      check_sampler_dtype("full", dtype)
    check_sampler_dtype("lora", "bfloat16")

  def test_lora_rejects_non_bfloat16(self) -> None:
    for dtype in ("float32", "fp8", "fp8_per_block", "fp8_per_tensor"):
      with self.subTest(dtype=dtype), self.assertRaisesRegex(ValueError, "LoRA kernels"):
        check_sampler_dtype("lora", dtype)

  def test_legacy_and_unknown_names_rejected(self) -> None:
    for dtype in ("fp8_naive", "fp8_rlsafe", "bf16_fp8_mix", "fp8_tpu", "int8"):
      with self.subTest(dtype=dtype), self.assertRaises(ValueError):
        check_sampler_dtype("full", dtype)


class SamplerPrecisionEngineKwargsTest(unittest.TestCase):
  def test_unset_returns_empty(self) -> None:
    with patch.dict(os.environ, {}, clear=True):
      self.assertEqual(sampler_precision_engine_kwargs(is_lora=False), ({}, {}))
      self.assertEqual(sampler_precision_engine_kwargs(is_lora=True), ({}, {}))

  def test_bfloat16_and_float32(self) -> None:
    with patch.dict(os.environ, {"OPEN_RL_SAMPLER_DTYPE": "bfloat16"}, clear=True), patch("server.vllm_options.on_tpu_platform", return_value=False):
      self.assertEqual(sampler_precision_engine_kwargs(is_lora=False), ({"dtype": "bfloat16"}, {"head_dtype": "float32"}))
      self.assertEqual(sampler_precision_engine_kwargs(is_lora=True), ({"dtype": "bfloat16"}, {"head_dtype": "float32"}))
    with (
      patch.dict(os.environ, {"OPEN_RL_SAMPLER_DTYPE": "bfloat16", "OPEN_RL_FP8_LM_HEAD": "1"}, clear=True),
      patch("server.vllm_options.on_tpu_platform", return_value=False),
    ):
      self.assertEqual(sampler_precision_engine_kwargs(is_lora=False), ({"dtype": "bfloat16"}, {}))
    with patch.dict(os.environ, {"OPEN_RL_SAMPLER_DTYPE": "bfloat16"}, clear=True), patch("server.vllm_options.on_tpu_platform", return_value=True):
      self.assertEqual(sampler_precision_engine_kwargs(is_lora=False), ({"dtype": "bfloat16"}, {}))
    with patch.dict(os.environ, {"OPEN_RL_SAMPLER_DTYPE": "float32"}, clear=True):
      self.assertEqual(sampler_precision_engine_kwargs(is_lora=False), ({"dtype": "float32"}, {}))

  def test_fp8_and_fp8_per_block_map_to_blockwise_with_fp32_head(self) -> None:
    for mode in ("fp8", "fp8_per_block"):
      with self.subTest(mode=mode), patch.dict(os.environ, {"OPEN_RL_SAMPLER_DTYPE": mode}, clear=True):
        args = engine_args(is_lora=False)
        self.assertEqual(args["dtype"], "bfloat16")
        self.assertEqual(args["quantization"], "fp8_per_block")
        self.assertEqual(args["kv_cache_dtype"], "auto")
        self.assertEqual(args["hf_overrides"], {"head_dtype": "float32"})
        cli = serve_args("Qwen/Qwen3-1.7B-Base", is_lora=False)
        self.assertIn("--quantization", cli)
        self.assertEqual(cli[cli.index("--quantization") + 1], "fp8_per_block")
        self.assertIn("--kv-cache-dtype", cli)
        self.assertEqual(cli[cli.index("--kv-cache-dtype") + 1], "auto")
        self.assertIn("--hf-overrides", cli)
        self.assertEqual(json.loads(cli[cli.index("--hf-overrides") + 1]), {"head_dtype": "float32"})
      with self.subTest(mode=mode, fp8_head=True), patch.dict(os.environ, {"OPEN_RL_SAMPLER_DTYPE": mode, "OPEN_RL_FP8_LM_HEAD": "1"}, clear=True):
        args = engine_args(is_lora=False)
        self.assertNotIn("hf_overrides", args)

  def test_fp8_per_tensor_maps_to_per_tensor_with_fp8_kv_cache(self) -> None:
    with patch.dict(os.environ, {"OPEN_RL_SAMPLER_DTYPE": "fp8_per_tensor"}, clear=True):
      args = engine_args(is_lora=False)
      self.assertEqual(args["dtype"], "bfloat16")
      self.assertEqual(args["quantization"], "fp8_per_tensor")
      self.assertEqual(args["kv_cache_dtype"], "fp8")
      self.assertNotIn("hf_overrides", args)

  def test_hf_overrides_merges_architecture_override_and_head_dtype(self) -> None:
    env = {"OPEN_RL_SAMPLER_DTYPE": "fp8", "VLLM_ARCHITECTURE_OVERRIDE": "Gemma4ForCausalLM"}
    with patch.dict(os.environ, env, clear=True):
      args = engine_args(is_lora=False)
      self.assertEqual(args["hf_overrides"], {"architectures": ["Gemma4ForCausalLM"], "head_dtype": "float32"})

  def test_lora_rejects_fp8_and_float32(self) -> None:
    for mode in ("float32", "fp8", "fp8_per_block", "fp8_per_tensor"):
      with self.subTest(mode=mode), patch.dict(os.environ, {"OPEN_RL_SAMPLER_DTYPE": mode}, clear=True), self.assertRaisesRegex(ValueError, "LoRA"):
        sampler_precision_engine_kwargs(is_lora=True)

  def test_invalid_sampler_dtype_rejected(self) -> None:
    for mode in ("fp8_naive", "fp8_rlsafe", "bf16_fp8_mix", "fp8_tpu"):
      with self.subTest(mode=mode), patch.dict(os.environ, {"OPEN_RL_SAMPLER_DTYPE": mode}, clear=True), self.assertRaises(ValueError):
        sampler_precision_engine_kwargs(is_lora=False)

  def test_env_vars_not_in_engine_env(self) -> None:
    self.assertNotIn("OPEN_RL_SAMPLER_DTYPE", ENGINE_ENV)
    self.assertNotIn("OPEN_RL_FP8_LM_HEAD", ENGINE_ENV)


class WorkerEnvPlumbingTest(unittest.TestCase):
  def test_sampler_dtype_plumbed_only_to_sampler_and_lm_head_is_opt_in(self) -> None:
    meta = TrainingModelMetadata(base_model="Qwen/Qwen3-1.7B-Base", fine_tuning_type="full", sampler_dtype="fp8_per_tensor")
    with patch.dict(os.environ, {}, clear=True):
      sampler_env = worker_env(meta, meta.base_model, "m1", is_lora=False, role="sampler")
      trainer_env = worker_env(meta, meta.base_model, "m1", is_lora=False, role="trainer")
    self.assertEqual(sampler_env["OPEN_RL_SAMPLER_DTYPE"], "fp8_per_tensor")
    self.assertNotIn("OPEN_RL_FP8_LM_HEAD", sampler_env)
    self.assertNotIn("OPEN_RL_SAMPLER_DTYPE", trainer_env)

  def test_fp8_lm_head_opt_in_propagates_to_gpu_samplers_only(self) -> None:
    gpu_meta = TrainingModelMetadata(
      base_model="Qwen/Qwen3-1.7B-Base", fine_tuning_type="full", sampler_accel_prefs="gpu", sampler_dtype="fp8_per_tensor"
    )
    tpu_meta = TrainingModelMetadata(base_model="Qwen/Qwen3-1.7B-Base", fine_tuning_type="full", sampler_accel_prefs="tpu", sampler_dtype="fp8")
    with patch.dict(os.environ, {"OPEN_RL_FP8_LM_HEAD": "1"}, clear=True):
      gpu_sampler_env = worker_env(gpu_meta, gpu_meta.base_model, "m1", is_lora=False, role="sampler")
      tpu_sampler_env = worker_env(tpu_meta, tpu_meta.base_model, "m1", is_lora=False, role="sampler")
      trainer_env = worker_env(gpu_meta, gpu_meta.base_model, "m1", is_lora=False, role="trainer")
    self.assertEqual(gpu_sampler_env["OPEN_RL_FP8_LM_HEAD"], "1")
    self.assertNotIn("OPEN_RL_FP8_LM_HEAD", tpu_sampler_env)
    self.assertNotIn("OPEN_RL_FP8_LM_HEAD", trainer_env)

  def test_unset_sampler_dtype_omits_env_var(self) -> None:
    meta = TrainingModelMetadata(base_model="Qwen/Qwen3-1.7B-Base", fine_tuning_type="full")
    with patch.dict(os.environ, {}, clear=True):
      sampler_env = worker_env(meta, meta.base_model, "m1", is_lora=False, role="sampler")
    self.assertNotIn("OPEN_RL_SAMPLER_DTYPE", sampler_env)
    self.assertNotIn("OPEN_RL_FP8_LM_HEAD", sampler_env)


class ApiMetadataAndEnvIntegrationTest(unittest.IsolatedAsyncioTestCase):
  async def test_fp8_fft_model_preserves_delta_sync_and_sets_sampler_env(self) -> None:
    state = InMemoryStateStore()
    with (
      patch.dict(os.environ, {"OPEN_RL_ENABLE_FFT": "true"}, clear=True),
      patch.object(api_server, "state", state),
      patch.object(api_server, "session_registry", SessionRegistry(state)),
      patch.object(api_server, "worker_manager", object()),
      patch("server.worker_manager.get_state_store", return_value=state),
    ):
      model_id, meta = await api_server._extract_and_persist_model_metadata(
        api_server.CreateModelRequest(
          base_model="Qwen/Qwen3-1.7B-Base",
          user_metadata={
            "openrl.fine_tuning_type": "full",
            "openrl.sampler_dtype": "fp8",
          },
        )
      )
      self.assertEqual(meta.sampler_dtype, "fp8")
      # CPU-shadow sparse-delta weight sync allows FP8 samplers to keep default delta sync.
      self.assertEqual(meta.weight_sync_config.strategy, "delta")

      env = worker_env(meta, meta.base_model, model_id, is_lora=False, role="sampler")
      self.assertEqual(env["OPEN_RL_SAMPLER_DTYPE"], "fp8")
      self.assertNotIn("OPEN_RL_FP8_LM_HEAD", env)


if __name__ == "__main__":
  unittest.main()
