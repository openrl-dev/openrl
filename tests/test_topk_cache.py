"""Unit tests for the dedicated top-K stability store, Tinker 0.41.0 provenance spans, and edge cases."""

from __future__ import annotations

import asyncio
import os
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from server import proto_codec
from server.model_metadata import TrainingModelMetadata
from server.proto import tinker_public_pb2 as pb
from server.sampling_store import (
  SamplingStore,
  extract_topk_blobs_for_redis,
  pack_topk_blob,
  pack_topk_rows,
  unpack_topk_b64,
  unpack_topk_blob,
)
from server.scheduler_worker_manager import dispatcher_body
from server.stability_store import (
  STABILITY_TTL_SECONDS,
  InMemoryStabilityStore,
  RedisStabilityStore,
  stability_key,
  validate_sequence_id,
)
from server.training_requests_processor import TrainingRequestsProcessor
from server.worker_manager import worker_env
from training import commands
from training.trainer_worker import BaseTrainerWorker
from training.types import Datum, TensorData


class _FakeAsyncPipe:
  def __init__(self, target: dict) -> None:
    self._target = target
    self._ops: list[tuple] = []

  async def __aenter__(self):
    return self

  async def __aexit__(self, *args):
    return False

  def set(self, key: str, value: bytes, ex: int | None = None, nx: bool = False) -> None:
    self._ops.append(("set", key, value, ex, nx))

  async def execute(self):
    results = []
    for _, key, value, ex, nx in self._ops:
      if nx and key in self._target:
        results.append(False)
        continue
      self._target[key] = (value, ex, nx)
      results.append(True)
    return results


class _FakeAsyncRedis:
  def __init__(self) -> None:
    self.kv: dict[str, tuple[bytes, int | None, bool]] = {}
    self.lists: dict[str, list[str]] = {}

  def pipeline(self, transaction: bool = False):
    return _FakeAsyncPipe(self.kv)

  async def transaction(self, func, *watches, value_from_callable: bool = False):
    pipe = _FakeTxPipe(self)
    return await func(pipe)


class _FakeTxPipe:
  def __init__(self, parent: _FakeAsyncRedis) -> None:
    self._parent = parent

  async def xrange(self, stream, start, end):
    return [(start, {})]

  def multi(self):
    pass

  def rpush(self, key, val):
    self._parent.lists.setdefault(key, []).append(val)

  def expire(self, key, ttl):
    pass

  def xdel(self, stream, entry_id):
    pass


class _FakeSyncTopKRedis:
  def __init__(self, initial: dict[str, bytes]) -> None:
    self.store = dict(initial)
    self.mget_calls: list[list[str]] = []

  def mget(self, keys: list[str]) -> list[bytes | None]:
    self.mget_calls.append(list(keys))
    return [self.store.get(k) for k in keys]


def _make_memory_store(blobs: dict[str, bytes]) -> InMemoryStabilityStore:
  store = InMemoryStabilityStore()
  asyncio.run(store.put(blobs))
  return store


class TestDedicatedTopKCacheIsolation(unittest.TestCase):
  def test_sequence_id_validation(self) -> None:
    self.assertEqual(validate_sequence_id("req-123:0"), "req-123:0")
    for bad in ("", "   ", "req:*", "req\n0", "../secret", "a" * 300):
      with self.assertRaises(ValueError):
        validate_sequence_id(bad)

  def test_sampling_store_writes_only_to_dedicated_stability_store(self) -> None:
    control_redis = _FakeAsyncRedis()
    topk_redis = _FakeAsyncRedis()
    stability = RedisStabilityStore(async_client=topk_redis)
    store = SamplingStore(control_redis, stability_store=stability)

    packed = pack_topk_rows([[(1, -0.2), (2, -1.5)]], k=2)
    result = {"type": "sample", "sequences": [{"tokens": [1], "logprobs": [-0.2], "stop_reason": "stop", **packed}]}
    record = {"pool": "p1", "request_id": "req-1", "entry_id": "1-0", "job": "j1", "record_stability_info": True}

    with mock.patch("server.sampling_store.sample_answered"):
      saved = asyncio.run(store.set_result(record, result))
    self.assertTrue(saved)
    # Control-plane Redis must NOT hold top-K blobs; dedicated stability Redis MUST use SET NX EX.
    self.assertEqual(control_redis.kv, {})
    key = stability_key("req-1:0")
    self.assertIn(key, topk_redis.kv)
    blob, ttl, nx = topk_redis.kv[key]
    self.assertEqual(ttl, STABILITY_TTL_SECONDS)
    self.assertTrue(nx)

    # Second put for the same key preserves the original blob (NX semantics).
    asyncio.run(stability.put([("req-1:0", b"other")]))
    self.assertEqual(topk_redis.kv[key][0], blob)

  def test_sampling_store_refuses_when_topk_redis_unset(self) -> None:
    control_redis = _FakeAsyncRedis()
    store = SamplingStore(control_redis, stability_store=None)
    packed = pack_topk_rows([[(1, -0.2), (2, -1.5)]], k=2)
    result = {"type": "sample", "sequences": [{"tokens": [1], "logprobs": [-0.2], "stop_reason": "stop", **packed}]}
    record = {"pool": "p1", "request_id": "req-2", "entry_id": "1-0", "job": "j1", "record_stability_info": True}

    with mock.patch.dict(os.environ, {}, clear=False):
      os.environ.pop("OPEN_RL_TOPK_REDIS_URL", None)
      with self.assertRaisesRegex(RuntimeError, "OPEN_RL_TOPK_REDIS_URL"):
        asyncio.run(store.set_result(record, result))

  def test_worker_and_dispatcher_forward_topk_redis_url_only(self) -> None:
    env_vars = {
      "REDIS_URL": "redis://control:6379",
      "OPEN_RL_TOPK_REDIS_URL": "redis://topk-volatile:6379",
      "OPEN_RL_TOPK_CACHE_TTL_SECONDS": "1800",
      "OPEN_RL_TOPK_CACHE_DELETE_ON_CONSUME": "1",
      "OPEN_RL_TOPK_MGET_BATCH_SIZE": "32",
    }
    meta = TrainingModelMetadata(base_model="Qwen/Qwen3-8B", fine_tuning_type="lora")
    with mock.patch.dict(os.environ, env_vars, clear=False):
      w_env = worker_env(meta, "Qwen/Qwen3-8B", "rt-1", is_lora=True, role="trainer")
      self.assertEqual(w_env["OPEN_RL_TOPK_REDIS_URL"], "redis://topk-volatile:6379")
      self.assertNotIn("OPEN_RL_TOPK_CACHE_TTL_SECONDS", w_env)
      self.assertNotIn("OPEN_RL_TOPK_CACHE_DELETE_ON_CONSUME", w_env)
      self.assertNotIn("OPEN_RL_TOPK_MGET_BATCH_SIZE", w_env)

      disp = dispatcher_body("pool-1", "owner-1")
      disp_env = {entry["name"]: entry.get("value") for entry in disp["spec"]["template"]["spec"]["containers"][0]["env"]}
      self.assertEqual(disp_env["OPEN_RL_TOPK_REDIS_URL"], "redis://topk-volatile:6379")
      self.assertNotIn("OPEN_RL_TOPK_CACHE_TTL_SECONDS", disp_env)
      self.assertNotIn("OPEN_RL_TOPK_CACHE_DELETE_ON_CONSUME", disp_env)
      self.assertNotIn("OPEN_RL_TOPK_MGET_BATCH_SIZE", disp_env)

  def test_redis_stability_store_mget_batch_cap_and_retains_entries_until_ttl(self) -> None:
    blob = pack_topk_blob(*unpack_topk_b64(pack_topk_rows([[(1, -0.1), (2, -1.0)]], k=2)))
    initial = {stability_key(f"s:{i}"): blob for i in range(5)}
    fake_redis = _FakeSyncTopKRedis(initial)
    stability = RedisStabilityStore(sync_client=fake_redis, mget_batch_size=2)
    worker = BaseTrainerWorker(stability_store=stability)
    worker.device = torch.device("cpu")

    loaded = worker._load_topk_blobs([f"s:{i}" for i in range(5)])
    self.assertEqual(len(loaded), 5)
    self.assertEqual([len(c) for c in fake_redis.mget_calls], [2, 2, 1])
    # Entries remain readable until TTL expiry (no delete-on-consume).
    self.assertEqual(len(fake_redis.store), 5)

  def test_in_memory_stability_store_respects_byte_cap_nx_and_ttl(self) -> None:
    store = InMemoryStabilityStore(max_bytes=32)
    asyncio.run(store.put([("cap:1", b"a" * 20)]))
    asyncio.run(store.put([("cap:1", b"x" * 20)]))  # NX: ignored
    self.assertEqual(store.get(["cap:1"]), {"cap:1": b"a" * 20})

    asyncio.run(store.put([("cap:2", b"b" * 20)]))  # evicts cap:1
    self.assertEqual(store.get(["cap:1", "cap:2"]), {"cap:2": b"b" * 20})
    # Reading does not delete the entry.
    self.assertEqual(store.get(["cap:2"]), {"cap:2": b"b" * 20})

    # TTL expiry drops expired entries.
    with mock.patch("server.stability_store.time.monotonic", return_value=100.0):
      asyncio.run(store.put([("ttl:1", b"c" * 4)], ttl_seconds=10))
    with mock.patch("server.stability_store.time.monotonic", return_value=111.0):
      self.assertEqual(store.get(["ttl:1"]), {})


class TestPrimaryRankGuardAndWireCompat(unittest.TestCase):
  def test_non_primary_rank_does_not_write_topk_cache(self) -> None:
    packed = pack_topk_rows([[(1, -0.1), (2, -1.2)]], k=2)
    fake_worker = SimpleNamespace(
      generate=lambda *args, **kwargs: {"sequences": [{"tokens": [1], "logprobs": [-0.1], "stop_reason": "stop", **packed}]}
    )
    stability = InMemoryStabilityStore()
    proc = TrainingRequestsProcessor(store=SimpleNamespace(), worker=fake_worker, stability_store=stability)
    cmd = commands.Sample(
      request_id="rank-test",
      model_id="m1",
      prompt_tokens=[1],
      topk_sample_logprobs=2,
      record_stability_info=True,
    )

    with mock.patch("server.training_requests_processor.is_primary", return_value=False):
      asyncio.run(proc.dispatch_operation(cmd))
      self.assertEqual(stability.get(["rank-test:0"]), {})

    with mock.patch("server.training_requests_processor.is_primary", return_value=True):
      asyncio.run(proc.dispatch_operation(cmd))
      self.assertIn("rank-test:0", stability.get(["rank-test:0"]))

  def test_sample_command_wire_omits_default_fields(self) -> None:
    default_cmd = commands.Sample(request_id="r1", model_id="m1", prompt_tokens=[1, 2])
    wired_default = commands.wire(default_cmd)
    self.assertEqual(wired_default["op"], "sample")
    self.assertEqual(wired_default["request_id"], "r1")
    self.assertEqual(wired_default["model_id"], "m1")
    self.assertIsNone(wired_default["trace_context"])
    self.assertEqual(wired_default["payload"], {"prompt_tokens": [1, 2]})
    self.assertEqual(commands.parse_command(wired_default), default_cmd)

    opt_in = commands.Sample(request_id="r2", model_id="m1", prompt_tokens=[1, 2], record_stability_info=True)
    wired = commands.wire(opt_in)
    self.assertTrue(wired["payload"]["record_stability_info"])
    self.assertEqual(commands.parse_command(wired), opt_in)

  def test_proto_codec_decodes_loss_fn_input_spans(self) -> None:
    req = pb.ForwardBackwardRequest(model_id="m1", seq_id=1, loss_fn="stable_reinforce")
    d = req.data.add()
    d.model_input.add().encoded_text.tokens = proto_codec._to_bytes(proto_codec._INT32, [1, 2, 3])
    s1 = d.loss_fn_input_spans.add()
    s1.prompt_tokens.sequence_id = "req-1:0"
    s1.prompt_tokens.offset = 0
    s1.prompt_tokens.length = 1
    s2 = d.loss_fn_input_spans.add()
    s2.sampled_tokens.sequence_id = "req-1:0"
    s2.sampled_tokens.offset = 0
    s2.sampled_tokens.length = 2
    decoded = proto_codec.decode_forward_backward(req.SerializeToString())
    spans = decoded["forward_backward_input"]["data"][0]["loss_fn_input_spans"]
    self.assertEqual(
      spans,
      [
        {"type": "prompt_tokens", "sequence_id": "req-1:0", "offset": 0, "length": 1},
        {"type": "sampled_tokens", "sequence_id": "req-1:0", "offset": 0, "length": 2},
      ],
    )


class TestEdgeCasesFix11(unittest.TestCase):
  def test_extract_topk_blobs_skips_stamping_empty_sequence(self) -> None:
    empty_packed = pack_topk_rows([], k=4)
    result = {"type": "sample", "sequences": [{"tokens": [], "logprobs": [], "stop_reason": "stop", **empty_packed}]}
    stripped, blobs = extract_topk_blobs_for_redis("req-empty", result)
    self.assertEqual(blobs, [])
    self.assertNotIn("topk_sequence_id", stripped["sequences"][0])

  def test_pad_topk_inputs_rejects_bad_spans_and_overflow_in_pass1(self) -> None:
    blob = pack_topk_blob(*unpack_topk_b64(pack_topk_rows([[(1, -0.2), (2, -1.0)], [(3, -0.3), (4, -1.1)]], k=2)))
    worker = BaseTrainerWorker(stability_store=_make_memory_store({"req-1:0": blob}))
    worker.device = torch.device("cpu")
    weights = torch.ones((1, 2))

    # Unknown span type raises ValueError (no silent cursor shift).
    bad_type = Datum(
      model_input=[1, 2],
      loss_fn_inputs={"target_tokens": TensorData(data=[2, 3])},
      loss_fn_input_spans=[{"type": "mystery", "sequence_id": "req-1:0", "offset": 0, "length": 2}],
    )
    with self.assertRaisesRegex(ValueError, "Unknown provenance span type"):
      worker.pad_topk_inputs([bad_type], [2], weights)

    # Empty sequence_id raises ValueError in pass 1 (no KeyError).
    empty_sid = Datum(
      model_input=[1, 2],
      loss_fn_inputs={"target_tokens": TensorData(data=[2, 3])},
      loss_fn_input_spans=[{"type": "sampled_tokens", "sequence_id": "", "offset": 0, "length": 2}],
    )
    with self.assertRaisesRegex(ValueError, "non-empty sequence_id"):
      worker.pad_topk_inputs([empty_sid], [2], weights)

    # t_rows > length raises ValueError (no silent truncation).
    overflow_seq = Datum(model_input=[1], loss_fn_inputs={"target_tokens": TensorData(data=[2])}, topk_sequence_id="req-1:0")
    with self.assertRaisesRegex(ValueError, "exceeding sequence length"):
      worker.pad_topk_inputs([overflow_seq], [1], torch.ones((1, 1)))

    # Missing cache entry raises ValueError (not KeyError).
    missing_sid = Datum(model_input=[1, 2], loss_fn_inputs={"target_tokens": TensorData(data=[2, 3])}, topk_sequence_id="req-missing:0")
    with self.assertRaisesRegex(ValueError, "Missing top-K cache entry"):
      worker.pad_topk_inputs([missing_sid], [2], weights)

    # Valid provenance spans (1 prompt token + 2 sampled tokens) assemble cleanly.
    valid_datum = Datum(
      model_input=[10, 1, 3],
      loss_fn_inputs={"target_tokens": TensorData(data=[1, 3, 4])},
      loss_fn_input_spans=[
        {"type": "prompt_tokens", "sequence_id": "req-1:0", "offset": 0, "length": 1},
        {"type": "sampled_tokens", "sequence_id": "req-1:0", "offset": 0, "length": 2},
      ],
    )
    ids, lps = worker.pad_topk_inputs([valid_datum], [3], torch.ones((1, 3)))
    self.assertEqual(ids.shape, (1, 3, 2))
    self.assertEqual(ids[0, 0].tolist(), [0, 0])
    self.assertEqual(ids[0, 1].tolist(), [1, 2])
    self.assertEqual(ids[0, 2].tolist(), [3, 4])
    self.assertAlmostEqual(lps[0, 1, 0].item(), -0.2, places=5)
    self.assertEqual(unpack_topk_blob(blob)[2:], (2, 2))


class _DeviceOps(TorchDispatchMode):
  """Records every op that touches a tensor on `device`."""

  def __init__(self, device: str) -> None:
    super().__init__()
    self.device = device
    self.ops: list[str] = []

  def __torch_dispatch__(self, func, types, args=(), kwargs=None):
    kwargs = kwargs or {}
    on_device = any(isinstance(a, torch.Tensor) and a.device.type == self.device for a in (*args, *kwargs.values()))
    out = func(*args, **kwargs)
    if on_device or (isinstance(out, torch.Tensor) and out.device.type == self.device):
      self.ops.append(str(func))
    return out


class _TinyCacheLM(torch.nn.Module):
  def __init__(self, vocab_size: int = 8, hidden_size: int = 6) -> None:
    super().__init__()
    self.embed = torch.nn.Embedding(vocab_size, hidden_size)
    self.lm_head = torch.nn.Linear(hidden_size, vocab_size, bias=False)
    self._text_cfg = SimpleNamespace(final_logit_softcapping=None, vocab_size=vocab_size)
    self.config = SimpleNamespace(get_text_config=lambda: self._text_cfg)

  def get_output_embeddings(self) -> torch.nn.Module:
    return self.lm_head

  def forward(self, input_ids: torch.Tensor, **kwargs) -> SimpleNamespace:
    return SimpleNamespace(hidden_states=(self.embed(input_ids),))


class TestTopKCacheTPUPadding(unittest.TestCase):
  def _make_blobs(self) -> dict[str, bytes]:
    rows_a = [[(1, -0.2), (2, -1.0)], [(3, -0.3), (4, -1.1)], [(5, -0.4), (6, -1.2)]]
    rows_b = [[(2, -0.25), (3, -1.05)], [(4, -0.35), (5, -1.15)]]
    blob_a = pack_topk_blob(*unpack_topk_b64(pack_topk_rows(rows_a, k=2)))
    blob_b = pack_topk_blob(*unpack_topk_b64(pack_topk_rows(rows_b, k=2)))
    return {"req-a:0": blob_a, "req-b:0": blob_b}

  def test_cached_spans_and_seq_id_host_side_two_device_ops(self) -> None:
    stability = _make_memory_store(self._make_blobs())
    with mock.patch.dict(os.environ, {"OPEN_RL_DEVICE": "cpu"}):
      worker = BaseTrainerWorker(stability_store=stability)
    worker.device = torch.device("meta")

    # 3 real rows with 5 sampled/prompt spans total + 1 trailing padding_datum().
    real_data = [
      Datum(
        model_input=[1, 2, 3, 4, 5],
        loss_fn_inputs={"target_tokens": TensorData(data=[2, 3, 4, 5, 6]), "weights": TensorData(data=[0.0, 1.0, 1.0, 1.0, 1.0])},
        loss_fn_input_spans=[
          {"type": "prompt_tokens", "sequence_id": "req-a:0", "offset": 0, "length": 1},
          {"type": "sampled_tokens", "sequence_id": "req-a:0", "offset": 0, "length": 2},
          {"type": "sampled_tokens", "sequence_id": "req-b:0", "offset": 0, "length": 2},
        ],
      ),
      Datum(
        model_input=[2, 3, 4],
        loss_fn_inputs={"target_tokens": TensorData(data=[3, 4, 5]), "weights": TensorData(data=[0.0, 1.0, 1.0])},
        loss_fn_input_spans=[
          {"type": "prompt_tokens", "sequence_id": "req-b:0", "offset": 0, "length": 1},
          {"type": "sampled_tokens", "sequence_id": "req-b:0", "offset": 0, "length": 2},
        ],
      ),
      Datum(
        model_input=[1, 2, 3, 4],
        loss_fn_inputs={"target_tokens": TensorData(data=[2, 3, 4, 5]), "weights": TensorData(data=[0.0, 1.0, 1.0, 1.0])},
        topk_sequence_id="req-a:0",
      ),
    ]
    batch_data = [*real_data, BaseTrainerWorker.padding_datum()]
    _input_ids, _attention_mask, input_lengths = worker.pad_model_inputs(batch_data)
    _targets, weights, lengths = worker.pad_targets_and_weights(batch_data, input_lengths)
    with _DeviceOps("meta") as ops:
      padded_ids, padded_lps = worker.pad_topk_inputs(batch_data, lengths, weights, real_rows=len(real_data))
    self.assertEqual(len(ops.ops), 2, ops.ops)
    self.assertEqual(padded_ids.shape, (4, weights.shape[1], 2))
    self.assertEqual(padded_lps.shape, (4, weights.shape[1], 2))

  def test_shape_bucketing_cached_spans_and_seq_id_matches_unbucketed(self) -> None:
    stability = _make_memory_store(self._make_blobs())
    span_data = [
      Datum(
        model_input=[1, 2, 3, 4],
        loss_fn_inputs={
          "target_tokens": TensorData(data=[2, 3, 4, 5]),
          "weights": TensorData(data=[0.0, 1.0, 1.0, 1.0]),
          "logprobs": TensorData(data=[0.0, -0.8, -0.9, -1.0]),
          "advantages": TensorData(data=[0.0, 0.5, -0.25, 0.75]),
        },
        loss_fn_input_spans=[
          {"type": "prompt_tokens", "sequence_id": "req-a:0", "offset": 0, "length": 1},
          {"type": "sampled_tokens", "sequence_id": "req-a:0", "offset": 0, "length": 3},
        ],
      ),
      Datum(
        model_input=[2, 3, 4],
        loss_fn_inputs={
          "target_tokens": TensorData(data=[3, 4, 5]),
          "weights": TensorData(data=[0.0, 1.0, 1.0]),
          "logprobs": TensorData(data=[0.0, -0.7, -1.1]),
          "advantages": TensorData(data=[0.0, -0.5, 0.4]),
        },
        loss_fn_input_spans=[
          {"type": "prompt_tokens", "sequence_id": "req-b:0", "offset": 0, "length": 1},
          {"type": "sampled_tokens", "sequence_id": "req-b:0", "offset": 0, "length": 2},
        ],
      ),
      Datum(
        model_input=[3, 4, 5, 6],
        loss_fn_inputs={
          "target_tokens": TensorData(data=[4, 5, 6, 7]),
          "weights": TensorData(data=[0.0, 1.0, 1.0, 1.0]),
          "logprobs": TensorData(data=[0.0, -0.6, -0.8, -1.2]),
          "advantages": TensorData(data=[0.0, 0.3, 0.2, -0.1]),
        },
        topk_sequence_id="req-a:0",
      ),
    ]

    torch.manual_seed(0)
    model = _TinyCacheLM(vocab_size=8, hidden_size=6)
    with mock.patch.dict(os.environ, {"OPEN_RL_DEVICE": "cpu"}):
      worker = BaseTrainerWorker(stability_store=stability)

    model.zero_grad(set_to_none=True)
    with mock.patch.object(BaseTrainerWorker, "shape_bucketing_enabled", return_value=False):
      unbucketed = worker.forward_backward(model, span_data, loss_fn="stable_reinforce", loss_config={"mis_rho_max": 3.0})
    unbucketed_grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}

    model.zero_grad(set_to_none=True)
    with mock.patch.object(BaseTrainerWorker, "shape_bucketing_enabled", return_value=True):
      bucketed = worker.forward_backward(model, span_data, loss_fn="stable_reinforce", loss_config={"mis_rho_max": 3.0})
    bucketed_grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}

    self.assertAlmostEqual(bucketed["metrics"]["loss:sum"], unbucketed["metrics"]["loss:sum"], places=5)
    self.assertEqual(bucketed_grads.keys(), unbucketed_grads.keys())
    for name, expected_grad in unbucketed_grads.items():
      torch.testing.assert_close(bucketed_grads[name], expected_grad, rtol=1e-4, atol=1e-5, msg=name)


if __name__ == "__main__":
  unittest.main()
