"""fp32 master weights for Full Fine-Tuning (FFT): openrl.master_dtype is
validated, recorded, forwarded to the trainer, sized for in the estimator, and
applied via MasterWeightAdamW over bf16 parameters."""

import json
import os
import unittest
from unittest.mock import patch

import torch
from fastapi.testclient import TestClient

from server import api_server
from server.estimator import MASTER_WEIGHT_EXTRA_BYTES_PER_PARAM, footprint, parameter_count
from server.model_metadata import TrainingModelMetadata
from server.scheduler_worker_manager import describe_worker
from server.session_registry import SessionRegistry
from server.store import InMemoryStateStore, InMemoryStore
from server.worker_manager import worker_env
from tests.test_session_lifecycle import RuntimeManager
from training import fft_trainer_worker
from training.fft_trainer_worker import FFTTrainingWorker
from training.master_weights import MasterWeightAdamW
from training.types import check_master_dtype


class MasterWeightAdamWTest(unittest.TestCase):
  HYPER = {"lr": 1e-2, "betas": (0.9, 0.95), "eps": 1e-8, "weight_decay": 0.1}

  def params(self, dtype: torch.dtype) -> list[torch.nn.Parameter]:
    torch.manual_seed(0)
    return [torch.nn.Parameter(torch.randn(8, 4).to(dtype)), torch.nn.Parameter(torch.randn(5).to(dtype))]

  def run_steps(self, optimizer: torch.optim.Optimizer, params: list[torch.nn.Parameter], steps: int) -> None:
    generator = torch.Generator().manual_seed(1)
    for _ in range(steps):
      for param in params:
        param.grad = torch.randn(param.shape, generator=generator).to(param.dtype)
      optimizer.step()
      optimizer.zero_grad()

  def test_matches_torch_adamw_on_fp32_parameters(self) -> None:
    ours, reference = self.params(torch.float32), self.params(torch.float32)
    self.run_steps(MasterWeightAdamW(ours, **self.HYPER), ours, 10)
    self.run_steps(torch.optim.AdamW(reference, **self.HYPER), reference, 10)
    for mine, theirs in zip(ours, reference, strict=True):
      torch.testing.assert_close(mine, theirs, rtol=1e-6, atol=1e-7)

  def test_bf16_parameters_follow_the_fp32_masters(self) -> None:
    # A constant gradient makes each Adam step move a weight by about lr. At
    # lr=1e-4 one step is below half a bf16 ulp for any weight above ~0.05, so
    # pure bf16 AdamW leaves most weights where they started; 200 steps add up
    # to ~2e-2 in the fp32 masters, which moves nearly all of them.
    def moved_fraction(optimizer_class, params: list[torch.nn.Parameter]) -> tuple[float, torch.optim.Optimizer]:
      start = [param.detach().clone() for param in params]
      optimizer = optimizer_class(params, lr=1e-4, weight_decay=0.0)
      for _ in range(200):
        for param in params:
          param.grad = torch.ones_like(param)
        optimizer.step()
      moved = sum(int((param.detach() != before).sum()) for param, before in zip(params, start, strict=True))
      return moved / sum(before.numel() for before in start), optimizer

    params = self.params(torch.bfloat16)
    with_masters, optimizer = moved_fraction(MasterWeightAdamW, params)
    pure_bf16, _ = moved_fraction(torch.optim.AdamW, self.params(torch.bfloat16))
    self.assertGreater(with_masters, 0.9)
    self.assertLess(pure_bf16, 0.5)
    for param in params:
      state = optimizer.state[param]
      self.assertEqual(param.dtype, torch.bfloat16)
      self.assertEqual({state[key].dtype for key in ("master", "exp_avg", "exp_avg_sq")}, {torch.float32})
      torch.testing.assert_close(param.detach(), state["master"].to(torch.bfloat16), rtol=0, atol=0)

  def test_state_dict_round_trip_keeps_the_masters(self) -> None:
    params = self.params(torch.bfloat16)
    optimizer = MasterWeightAdamW(params, lr=1e-3)
    self.run_steps(optimizer, params, 3)
    restored = MasterWeightAdamW(params, lr=1e-3)
    restored.load_state_dict(optimizer.state_dict())
    for param in params:
      torch.testing.assert_close(restored.state[param]["master"], optimizer.state[param]["master"], rtol=0, atol=0)
      self.assertEqual(restored.state[param]["master"].dtype, torch.float32)
      self.assertEqual(restored.state[param]["exp_avg"].dtype, torch.float32)
      self.assertEqual(restored.state[param]["exp_avg_sq"].dtype, torch.float32)

  def test_rejects_invalid_hyperparameters(self) -> None:
    params = self.params(torch.bfloat16)
    with self.assertRaises(ValueError):
      MasterWeightAdamW(params, lr=-1e-3)
    with self.assertRaises(ValueError):
      MasterWeightAdamW(params, betas=(1.0, 0.999))


class FFTOptimizerChoiceTest(unittest.TestCase):
  def worker(self, param_dtype: torch.dtype, master_env: str | None) -> FFTTrainingWorker:
    env = {"OPEN_RL_MASTER_DTYPE": master_env} if master_env is not None else {}
    with patch.dict(os.environ, env, clear=False):
      if master_env is None:
        os.environ.pop("OPEN_RL_MASTER_DTYPE", None)
      worker = FFTTrainingWorker()
    worker.trainable_params = [torch.nn.Parameter(torch.zeros(2, dtype=param_dtype))]
    return worker

  def test_fp32_masters_under_bf16_compute_use_the_wrapper(self) -> None:
    self.assertIsInstance(self.worker(torch.bfloat16, "float32").new_optimizer(lr=1e-4), MasterWeightAdamW)

  def test_unset_or_matching_dtypes_use_plain_adamw(self) -> None:
    for param_dtype, master_env in (
      (torch.bfloat16, None),
      (torch.bfloat16, "bfloat16"),
      (torch.float32, None),
      (torch.float32, "float32"),
    ):
      with self.subTest(param_dtype=param_dtype, master_env=master_env):
        optimizer = self.worker(param_dtype, master_env).new_optimizer(lr=1e-4)
        self.assertIs(type(optimizer), torch.optim.AdamW)

  def test_invalid_env_master_dtype_raises(self) -> None:
    with patch.dict(os.environ, {"OPEN_RL_MASTER_DTYPE": "float16"}), self.assertRaisesRegex(ValueError, "OPEN_RL_MASTER_DTYPE"):
      FFTTrainingWorker()

  def test_the_delta_carries_the_bf16_values_of_the_masters(self) -> None:
    from transformers import LlamaConfig, LlamaForCausalLM

    from training.types import Datum, TensorData

    with patch.dict(os.environ, {"OPEN_RL_MASTER_DTYPE": "float32"}):
      worker = FFTTrainingWorker()
    worker.device = torch.device("cpu")
    worker.cpu_offload = False
    worker.weight_sync_cfg.strategy = "delta"
    torch.manual_seed(0)
    config = LlamaConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2)
    worker.model = LlamaForCausalLM(config).to(torch.bfloat16)
    with patch.object(fft_trainer_worker, "ENABLE_GRADIENT_CHECKPOINTING", False):
      worker.prepare_model_for_training()

    targets = {"target_tokens": TensorData(data=[5, 8, 13, 21]), "weights": TensorData(data=[1.0] * 4)}
    data = [Datum(model_input=[3, 5, 8, 13], loss_fn_inputs=targets)]
    for _ in range(3):
      worker.forward_backward(data, "cross_entropy")
      worker.optim_step({"learning_rate": 1e-3})

    self.assertIsInstance(worker.optimizer, MasterWeightAdamW)
    params = dict(worker.model.named_parameters())
    self.assertEqual({param.dtype for param in params.values()}, {torch.bfloat16})
    delta = worker._latest_delta_tensors
    self.assertTrue(delta["names"])
    for name, indices, values in zip(delta["names"], delta["indices_list"], delta["values_list"], strict=True):
      param = params[name]
      # What the sampler gets is the bf16 parameter, i.e. the master rounded.
      self.assertEqual(values.dtype, torch.bfloat16)
      torch.testing.assert_close(values, param.detach().view(-1)[indices.long()], rtol=0, atol=0)
      master = worker.optimizer.state[param]["master"]
      torch.testing.assert_close(param.detach(), master.to(torch.bfloat16), rtol=0, atol=0)


class MasterDtypeRulesTest(unittest.TestCase):
  def test_allowed(self) -> None:
    for kind, master in (
      ("full", "float32"),
      ("full", "bfloat16"),
      ("lora", "float32"),
    ):
      with self.subTest(kind=kind, master=master):
        check_master_dtype(kind, master)

  def test_refused(self) -> None:
    with self.assertRaisesRegex(ValueError, "LoRA adapters train in float32"):
      check_master_dtype("lora", "bfloat16")
    with self.assertRaisesRegex(ValueError, "openrl.master_dtype"):
      check_master_dtype("full", "float16")


class ApiMasterDtypeTest(unittest.TestCase):
  def setUp(self) -> None:
    state = InMemoryStateStore()
    self.enterContext(patch.object(api_server, "store", InMemoryStore()))
    self.enterContext(patch.object(api_server, "state", state))
    self.enterContext(patch.object(api_server, "session_registry", SessionRegistry(state)))
    self.enterContext(patch("server.worker_manager.get_state_store", return_value=state))
    self.enterContext(patch.object(api_server, "worker_manager", RuntimeManager()))
    self.enterContext(patch.dict(os.environ, {"OPEN_RL_ENABLE_FFT": "true"}))
    self.client = TestClient(api_server.app)

  def post(self, path: str, body: dict):
    return self.client.post(f"/api/v1/{path}", json=body)

  def create(self, session_id: str | None = None, **user_metadata):
    body: dict = {"base_model": "Qwen/Qwen3-4B", "user_metadata": user_metadata}
    if session_id is not None:
      body["session_id"] = session_id
    return self.post("create_model", body)

  def metadata(self, model_id: str) -> dict:
    return json.loads(api_server.state.get_value_sync(f"open_rl:model_meta:{model_id}"))

  def test_default_is_unset(self) -> None:
    response = self.create(**{"openrl.fine_tuning_type": "full"})
    self.assertEqual(response.status_code, 200, response.text)
    self.assertIsNone(self.metadata(response.json()["request_id"])["master_dtype"])

  def test_opt_in_fp32_master_weights_via_user_metadata(self) -> None:
    response = self.create(**{"openrl.fine_tuning_type": "full", "openrl.master_dtype": "float32"})
    self.assertEqual(response.status_code, 200, response.text)
    self.assertEqual(self.metadata(response.json()["request_id"])["master_dtype"], "float32")

  def test_opt_in_fp32_master_weights_via_session_tags(self) -> None:
    session = self.post("create_session", {"tags": ["openrl.fine_tuning_type=full", "openrl.master_dtype=float32"]})
    self.assertEqual(session.status_code, 200, session.text)
    response = self.create(session_id=session.json()["session_id"])
    self.assertEqual(response.status_code, 200, response.text)
    self.assertEqual(self.metadata(response.json()["request_id"])["master_dtype"], "float32")

  def test_unsupported_master_dtypes_are_a_400(self) -> None:
    for user_metadata in (
      {"openrl.fine_tuning_type": "lora", "openrl.master_dtype": "bfloat16"},
      {"openrl.fine_tuning_type": "full", "openrl.master_dtype": "float16"},
    ):
      with self.subTest(user_metadata=user_metadata):
        response = self.create(**user_metadata)
        self.assertEqual(response.status_code, 400)


class WorkerEnvAndSizingTest(unittest.TestCase):
  def test_the_trainer_gets_the_master_dtype(self) -> None:
    meta = TrainingModelMetadata(base_model="Qwen/Qwen3-0.6B", fine_tuning_type="full", master_dtype="float32")
    self.assertEqual(worker_env(meta, meta.base_model, "r", False, "trainer")["OPEN_RL_MASTER_DTYPE"], "float32")
    self.assertNotIn("OPEN_RL_MASTER_DTYPE", worker_env(meta, meta.base_model, "r", False, "sampler"))

  def test_unset_master_dtype_omits_env_var(self) -> None:
    meta = TrainingModelMetadata(base_model="Qwen/Qwen3-0.6B", fine_tuning_type="full")
    self.assertNotIn("OPEN_RL_MASTER_DTYPE", worker_env(meta, meta.base_model, "r", False, "trainer"))

  def test_fp32_masters_add_8_bytes_per_param_on_device_and_host(self) -> None:
    model = "Qwen/Qwen3-4B"
    params = parameter_count(model)
    assert params is not None
    with patch.dict(os.environ, {}, clear=False):
      os.environ.pop("OPEN_RL_FFT_TRAINER_HOST_MEMORY", None)
      with_masters = footprint(model, "full", "trainer", master_dtype="float32")
      default = footprint(model, "full", "trainer")
      pure_bf16 = footprint(model, "full", "trainer", master_dtype="bfloat16")
      self.assertEqual(default, pure_bf16)
      self.assertEqual(with_masters.accelerator_bytes - default.accelerator_bytes, params * MASTER_WEIGHT_EXTRA_BYTES_PER_PARAM)
      self.assertEqual(with_masters.host_request_bytes - default.host_request_bytes, params * MASTER_WEIGHT_EXTRA_BYTES_PER_PARAM)
      # LoRA adapters are too small to count; the sampler holds no masters.
      self.assertEqual(footprint(model, "lora", "trainer", master_dtype="float32"), footprint(model, "lora", "trainer"))
      self.assertEqual(footprint(model, "full", "sampler", master_dtype="float32"), footprint(model, "full", "sampler"))

  def test_fft_trainer_host_memory_override(self) -> None:
    with patch.dict(os.environ, {"OPEN_RL_FFT_TRAINER_HOST_MEMORY": "180Gi"}):
      fp = footprint("Qwen/Qwen3-4B", "full", "trainer", master_dtype="float32")
      sampler_fp = footprint("Qwen/Qwen3-4B", "full", "sampler", master_dtype="float32")
    self.assertEqual(fp.resources["requests"]["memory"], "180Gi")
    self.assertEqual(fp.resources["limits"]["memory"], "180Gi")
    self.assertNotEqual(sampler_fp.resources["requests"]["memory"], "180Gi")

  def test_scheduler_describe_worker_sizes_for_fp32_masters(self) -> None:
    store = InMemoryStateStore()
    store.kv_store["open_rl:model_meta:fft-fp32"] = TrainingModelMetadata(
      base_model="Qwen/Qwen3-4B", fine_tuning_type="full", master_dtype="float32"
    ).model_dump_json()
    store.kv_store["open_rl:model_meta:fft-default"] = TrainingModelMetadata(base_model="Qwen/Qwen3-4B", fine_tuning_type="full").model_dump_json()
    with patch.dict(os.environ, {}, clear=False), patch("server.worker_manager.get_state_store", return_value=store):
      os.environ.pop("OPEN_RL_FFT_TRAINER_HOST_MEMORY", None)
      fp32_worker = describe_worker("fft-fp32", "trainer")
      default_worker = describe_worker("fft-default", "trainer")
    self.assertGreater(fp32_worker.footprint.accelerator_bytes, default_worker.footprint.accelerator_bytes)
    self.assertGreater(fp32_worker.footprint.host_request_bytes, default_worker.footprint.host_request_bytes)

  def test_load_state_dict_non_sequential_keys_and_plain_adamw_backfill(self) -> None:
    p0 = torch.nn.Parameter(torch.full((4,), 1.0, dtype=torch.bfloat16))
    p1 = torch.nn.Parameter(torch.full((4,), 2.0, dtype=torch.bfloat16))
    # Plain torch.optim.AdamW checkpoint with non-sequential param IDs (100, 200) and no "master" key.
    plain_sd = {
      "state": {
        100: {
          "step": torch.tensor(3.0),
          "exp_avg": torch.full((4,), 0.1, dtype=torch.bfloat16),
          "exp_avg_sq": torch.full((4,), 0.01, dtype=torch.bfloat16),
        },
        200: {
          "step": torch.tensor(3.0),
          "exp_avg": torch.full((4,), 0.2, dtype=torch.bfloat16),
          "exp_avg_sq": torch.full((4,), 0.04, dtype=torch.bfloat16),
        },
      },
      "param_groups": [{"lr": 1e-3, "betas": (0.9, 0.999), "eps": 1e-8, "weight_decay": 0.0, "params": [100, 200]}],
    }
    opt = MasterWeightAdamW([p0, p1], lr=1e-3, weight_decay=0.0)
    opt.load_state_dict(plain_sd)
    for p in (p0, p1):
      st = opt.state[p]
      self.assertEqual(st["master"].dtype, torch.float32)
      self.assertEqual(st["exp_avg"].dtype, torch.float32)
      self.assertEqual(st["exp_avg_sq"].dtype, torch.float32)
      self.assertEqual(st["step"].device.type, "cpu")
    p0.grad = torch.ones_like(p0)
    p1.grad = torch.ones_like(p1)
    opt.step()
    self.assertEqual(opt.state[p0]["step"].item(), 4.0)

  def test_mixed_dtype_model_with_fp32_first_param_uses_master_weight_adamw(self) -> None:
    worker = FFTTrainingWorker.__new__(FFTTrainingWorker)
    worker.master_dtype_name = "float32"
    worker.trainable_params = [
      torch.nn.Parameter(torch.ones(2, dtype=torch.float32)),
      torch.nn.Parameter(torch.ones(2, dtype=torch.bfloat16)),
    ]
    self.assertIsInstance(worker.new_optimizer(lr=1e-4), MasterWeightAdamW)

  def test_standing_worker_create_model_applies_fft_config_master_dtype(self) -> None:
    from training.types import FFTConfig

    worker = FFTTrainingWorker.__new__(FFTTrainingWorker)
    worker.master_dtype_name = "bfloat16"
    worker.cpu_offload = True
    with patch.object(worker, "load_base_model"), patch.object(worker, "prepare_model_for_training"):
      worker.create_model("Qwen/Qwen3-0.6B", "m1", FFTConfig(master_dtype="float32"))
    self.assertEqual(worker.master_dtype_name, "float32")

  def test_local_worker_manager_strips_ambient_master_dtype_when_unset(self) -> None:
    from server.worker_manager import LocalWorkerManager

    store = InMemoryStateStore()
    store.kv_store["open_rl:model_meta:fft-default"] = TrainingModelMetadata(base_model="Qwen/Qwen3-0.6B", fine_tuning_type="full").model_dump_json()
    captured_env: dict[str, str] = {}
    with (
      patch.dict(os.environ, {"REDIS_URL": "redis://localhost:6379", "OPEN_RL_MASTER_DTYPE": "float32"}),
      patch("server.worker_manager.get_state_store", return_value=store),
    ):
      mgr = LocalWorkerManager()
      with patch.object(mgr, "spawn", side_effect=lambda _r, _rt, _c, env: captured_env.update(env)):
        mgr.ensure("fft-default", "trainer")
    self.assertNotIn("OPEN_RL_MASTER_DTYPE", captured_env)

  def test_parse_gib_and_startup_validation(self) -> None:
    from server.estimator import check_fft_trainer_host_memory, parse_gib

    self.assertEqual(parse_gib("180Gi"), 180 * 1024**3)
    self.assertEqual(parse_gib("240"), 240 * 1024**3)
    for bad in ("", "   ", "0", "-10Gi", "nan", "inf", "180GiB", "180gi", "abc"):
      with self.subTest(bad=bad), self.assertRaises(ValueError):
        parse_gib(bad)
    with patch.dict(os.environ, {"OPEN_RL_FFT_TRAINER_HOST_MEMORY": "badGiB"}), self.assertRaises(RuntimeError):
      check_fft_trainer_host_memory()
    with patch.dict(os.environ, {"OPEN_RL_FFT_TRAINER_HOST_MEMORY": "180Gi"}):
      check_fft_trainer_host_memory()

  def test_openrl_status_exposes_master_dtype(self) -> None:
    from server.openrl_status import settings_of

    meta = TrainingModelMetadata(base_model="Qwen/Qwen3-0.6B", fine_tuning_type="full", master_dtype="float32")
    self.assertEqual(settings_of(meta)["openrl.master_dtype"], "float32")


if __name__ == "__main__":
  unittest.main()
