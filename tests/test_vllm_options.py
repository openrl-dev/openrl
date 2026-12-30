import os
import unittest
from unittest.mock import patch

from server.model_metadata import TrainingModelMetadata
from server.vllm_options import (
  ENGINE_ENV,
  SAMPLER_PORT,
  TPU_FP8_QUANTIZATION,
  cudagraph_capture_sizes,
  engine_args,
  gpu_memory_utilization,
  sampler_precision_engine_kwargs,
  serve_args,
  split_stop,
)
from server.worker_manager import worker_env
from training.types import check_sampler_dtype


class SplitStopTest(unittest.TestCase):
  def test_none(self):
    self.assertEqual(split_stop(None), (None, None))

  def test_bare_string(self):
    self.assertEqual(split_stop("\n\nUser:"), (["\n\nUser:"], None))

  def test_token_ids(self):
    self.assertEqual(split_stop([151645, 151643]), (None, [151645, 151643]))

  def test_strings(self):
    self.assertEqual(split_stop(["</s>", "\n\n"]), (["</s>", "\n\n"], None))

  def test_mixed(self):
    self.assertEqual(split_stop(["</s>", 151645]), (["</s>"], [151645]))

  def test_empty_sequence(self):
    self.assertEqual(split_stop([]), (None, None))

  def test_bool_is_not_a_token_id(self):
    self.assertEqual(split_stop([True]), (None, None))


if __name__ == "__main__":
  unittest.main()


class GpuMemoryUtilizationTest(unittest.TestCase):
  def test_explicit_fraction_wins(self) -> None:
    with patch.dict(os.environ, {"VLLM_GPU_MEMORY_UTILIZATION": "0.5", "OPEN_RL_ACCELERATOR_MEMORY": str(70 * 1024**3)}):
      self.assertEqual(gpu_memory_utilization(), 0.5)

  def test_placement_claim_does_not_cap_the_device(self) -> None:
    # The claim only decides where the worker lands; once placed it owns the
    # device while it holds it, so a 7 GiB claim still gets the 0.90 default.
    with patch.dict(os.environ, {"OPEN_RL_ACCELERATOR_MEMORY": str(7 * 1024**3)}, clear=True):
      self.assertEqual(gpu_memory_utilization(), 0.90)

  def test_without_a_budget_the_default_holds(self) -> None:
    with patch.dict(os.environ, {}, clear=True):
      self.assertEqual(gpu_memory_utilization(), 0.90)


class CudagraphCaptureSizesTest(unittest.TestCase):
  def test_powers_of_two_up_to_max_num_seqs(self) -> None:
    self.assertEqual(cudagraph_capture_sizes(256), [1, 2, 4, 8, 16, 32, 64, 128, 256])
    self.assertEqual(cudagraph_capture_sizes(96), [1, 2, 4, 8, 16, 32, 64])


class ServeArgsTest(unittest.TestCase):
  def test_a_lora_replica_turns_prefix_caching_off_the_way_vllm_serve_accepts(self) -> None:
    # A bare False after the flag made vllm serve exit, so every routed LoRA replica crash-looped.
    args = serve_args("org/m", is_lora=True)
    self.assertIn("--no-enable-prefix-caching", args)
    self.assertFalse({"True", "False"} & set(args))

  def test_default_sampler_port_is_in_openrl_range(self) -> None:
    self.assertEqual(SAMPLER_PORT, 23501)
    args = serve_args("org/m", is_lora=False)
    self.assertEqual(args[:3], ["org/m", "--port", "23501"])

  def test_fp8_precision_merges_with_architecture_override(self) -> None:
    env = {"OPEN_RL_SAMPLER_DTYPE": "fp8", "VLLM_ARCHITECTURE_OVERRIDE": "Gemma4ForCausalLM"}
    with patch.dict(os.environ, env, clear=True), patch("server.vllm_options.on_tpu_platform", return_value=False):
      kwargs, overrides = sampler_precision_engine_kwargs(is_lora=False)
      self.assertEqual(kwargs, {"dtype": "bfloat16", "quantization": "fp8_per_block", "kv_cache_dtype": "auto"})
      self.assertEqual(overrides, {"head_dtype": "float32"})
      args = engine_args(is_lora=False)
      self.assertEqual(args["hf_overrides"], {"architectures": ["Gemma4ForCausalLM"], "head_dtype": "float32"})

  def test_unset_sampler_dtype_defaults_to_bf16_with_fp32_head_on_bf16_gpu(self) -> None:
    with (
      patch.dict(os.environ, {}, clear=True),
      patch("server.vllm_options.on_tpu_platform", return_value=False),
      patch("torch.cuda.is_available", return_value=True),
      patch("torch.cuda.is_bf16_supported", return_value=True),
    ):
      args = engine_args(is_lora=False)
      self.assertEqual(args["dtype"], "bfloat16")
      self.assertEqual(args["hf_overrides"], {"head_dtype": "float32"})
    with (
      patch.dict(os.environ, {}, clear=True),
      patch("server.vllm_options.on_tpu_platform", return_value=False),
      patch("torch.cuda.is_available", return_value=True),
      patch("torch.cuda.is_bf16_supported", return_value=False),
    ):
      self.assertEqual(engine_args(is_lora=False)["dtype"], "float32")
      self.assertNotIn("dtype", engine_args(is_lora=True))
    with (
      patch.dict(os.environ, {}, clear=True),
      patch("server.vllm_options.on_tpu_platform", return_value=True),
    ):
      tpu_args = engine_args(is_lora=False)
      self.assertEqual(tpu_args["dtype"], "bfloat16")
      self.assertNotIn("hf_overrides", tpu_args)


class TpuFp8SamplerOptionsTest(unittest.TestCase):
  def test_tpu_fp8_engine_args_and_serve_flags(self) -> None:
    with patch.dict(os.environ, {"OPEN_RL_SAMPLER_DTYPE": "fp8"}, clear=True), patch("server.vllm_options.on_tpu_platform", return_value=True):
      self.assertEqual(
        sampler_precision_engine_kwargs(is_lora=False),
        ({"dtype": "bfloat16", "quantization": TPU_FP8_QUANTIZATION, "kv_cache_dtype": "auto"}, {}),
      )
      args = engine_args(is_lora=False)
      self.assertEqual(args["dtype"], "bfloat16")
      self.assertEqual(args["quantization"], "fp8")
      self.assertEqual(args["kv_cache_dtype"], "auto")
      self.assertNotIn("hf_overrides", args)
      cli = serve_args("Qwen/Qwen3-1.7B-Base", is_lora=False)
      self.assertEqual(cli[cli.index("--quantization") + 1], "fp8")
      self.assertEqual(cli[cli.index("--kv-cache-dtype") + 1], "auto")
      self.assertNotIn("--hf-overrides", cli)

  def test_tpu_rejects_gpu_only_fp8_modes(self) -> None:
    for mode in ("fp8_per_block", "fp8_per_tensor"):
      with (
        patch.dict(os.environ, {"OPEN_RL_SAMPLER_DTYPE": mode}, clear=True),
        patch("server.vllm_options.on_tpu_platform", return_value=True),
        self.assertRaisesRegex(ValueError, "OPEN_RL_SAMPLER_DTYPE=fp8"),
      ):
        sampler_precision_engine_kwargs(is_lora=False)

  def test_lora_rejects_fp8(self) -> None:
    with (
      patch.dict(os.environ, {"OPEN_RL_SAMPLER_DTYPE": "fp8"}, clear=True),
      patch("server.vllm_options.on_tpu_platform", return_value=True),
      self.assertRaisesRegex(ValueError, "LoRA sampler runs in bfloat16 only"),
    ):
      sampler_precision_engine_kwargs(is_lora=True)

  def test_invalid_sampler_dtype_raises(self) -> None:
    with patch.dict(os.environ, {"OPEN_RL_SAMPLER_DTYPE": "int4"}, clear=True), self.assertRaisesRegex(ValueError, "OPEN_RL_SAMPLER_DTYPE must be"):
      sampler_precision_engine_kwargs(is_lora=False)

  def test_check_sampler_dtype_tpu_validation(self) -> None:
    check_sampler_dtype("full", "fp8", "tpu")
    check_sampler_dtype("full", "bfloat16", "tpu")
    for mode in ("fp8_per_block", "fp8_per_tensor"):
      with self.assertRaisesRegex(ValueError, "openrl.sampler_dtype=fp8"):
        check_sampler_dtype("full", mode, "tpu")
    with self.assertRaisesRegex(ValueError, "fine_tuning_type=lora"):
      check_sampler_dtype("lora", "fp8", "tpu")

  def test_worker_env_forwards_sampler_dtype(self) -> None:
    meta = TrainingModelMetadata(
      base_model="Qwen/Qwen3-1.7B-Base",
      fine_tuning_type="full",
      sampler_accel_prefs="tpu",
      sampler_dtype="fp8",
    )
    with patch.dict(os.environ, {"OPEN_RL_FP8_LM_HEAD": "1"}, clear=True):
      env = worker_env(meta, meta.base_model, "m1", is_lora=False, role="sampler")
      trainer_env = worker_env(meta, meta.base_model, "m1", is_lora=False, role="trainer")
    self.assertEqual(env["OPEN_RL_SAMPLER_DTYPE"], "fp8")
    self.assertNotIn("OPEN_RL_FP8_LM_HEAD", env)
    self.assertNotIn("OPEN_RL_SAMPLER_DTYPE", trainer_env)
    self.assertNotIn("OPEN_RL_SAMPLER_DTYPE", ENGINE_ENV)
    self.assertNotIn("OPEN_RL_FP8_LM_HEAD", ENGINE_ENV)
