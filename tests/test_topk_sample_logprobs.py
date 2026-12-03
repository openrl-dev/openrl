"""Unit tests for vllm_options top-K settings, binary top-K packing, and SampleResponse proto encoding."""

from __future__ import annotations

import array
import math
import os
import unittest
from types import SimpleNamespace
from unittest import mock

from pydantic import ValidationError

from server import api_server, proto_codec
from server.proto import tinker_public_pb2 as pb
from server.sampling_dispatcher import to_result
from server.sampling_store import (
  TOPK_MASK_LOGPROB,
  compact_sample_result,
  decode_topk_rows,
  pack_topk_arrays,
  pack_topk_rows,
  unpack_topk_b64,
)
from server.vllm_options import ENGINE_ENV, engine_args, logprobs_engine_kwargs, sample_params, sample_result
from server.vllm_sampler import _pack_vllm_topk
from training import commands


class TestVllmOptionsTopK(unittest.TestCase):
  def test_engine_env_includes_logprobs_vars(self) -> None:
    self.assertIn("VLLM_LOGPROBS_MODE", ENGINE_ENV)
    self.assertIn("VLLM_MAX_LOGPROBS", ENGINE_ENV)

  def test_logprobs_engine_kwargs_valid_and_invalid(self) -> None:
    with mock.patch.dict(os.environ, {"VLLM_LOGPROBS_MODE": "processed_logprobs", "VLLM_MAX_LOGPROBS": "64"}, clear=False):
      self.assertEqual(logprobs_engine_kwargs(), {"logprobs_mode": "processed_logprobs", "max_logprobs": 64})
      args = engine_args(is_lora=True)
      self.assertEqual(args["logprobs_mode"], "processed_logprobs")
      self.assertEqual(args["max_logprobs"], 64)

    with mock.patch.dict(os.environ, {"VLLM_LOGPROBS_MODE": "bogus_mode"}, clear=False), self.assertRaises(ValueError):
      logprobs_engine_kwargs()

  def test_sample_params_requests_topk_logprobs(self) -> None:
    rec = {"sampling_params": {"temperature": 1.0, "max_tokens": 8}, "include_prompt_logprobs": False}
    self.assertEqual(sample_params(rec)["logprobs"], 0)
    self.assertEqual(sample_params({**rec, "topk_sample_logprobs": 16})["logprobs"], 16)

  def test_sample_result_with_and_without_topk(self) -> None:
    plain = sample_result([([1, 2], [-0.1, -0.2], "stop")], None)
    self.assertNotIn("topk_logprobs", plain["sequences"][0])
    with_topk = sample_result([([1], [-0.1], "stop", [[(1, -0.1), (2, -2.0)]])], None, topk_k=2)
    self.assertEqual(with_topk["sequences"][0]["topk_k"], 2)
    self.assertEqual(with_topk["sequences"][0]["topk_logprobs"], [[(1, -0.1), (2, -2.0)]])


class TestBinaryTopKPacking(unittest.TestCase):
  def test_pack_unpack_and_decode_roundtrip(self) -> None:
    rows = [
      [(10, -0.1), (20, -1.5), (30, -3.0)],
      [(7, -0.2)],
    ]
    packed = pack_topk_rows(rows, k=3)
    self.assertEqual(packed["topk_k"], 3)
    self.assertEqual(packed["topk_length"], 2)

    ids_bytes, lps_bytes, k, length = unpack_topk_b64(packed)
    self.assertEqual((k, length), (3, 2))
    self.assertEqual(len(ids_bytes), 2 * 3 * 4)
    self.assertEqual(len(lps_bytes), 2 * 3 * 4)

    decoded = decode_topk_rows(packed)
    self.assertEqual(len(decoded), 2)
    self.assertEqual([t for t, _ in decoded[0]], [10, 20, 30])
    self.assertEqual([t for t, _ in decoded[1]], [7])
    self.assertAlmostEqual(decoded[0][1][1], -1.5, places=5)

  def test_compact_sample_result_and_json_decode(self) -> None:
    legacy = {
      "type": "sample",
      "sequences": [{"tokens": [1, 2], "logprobs": [-0.1, -0.2], "stop_reason": "stop", "topk_logprobs": [[(1, -0.1)], [(2, -0.2)]], "topk_k": 2}],
    }
    compacted = compact_sample_result(legacy)
    self.assertIn("topk_token_ids_b64", compacted["sequences"][0])
    self.assertNotIn("topk_logprobs", compacted["sequences"][0])

    json_expanded = api_server._decode_sample_json_topk(compacted)
    self.assertIn("topk_logprobs", json_expanded["sequences"][0])
    self.assertNotIn("topk_token_ids_b64", json_expanded["sequences"][0])
    self.assertEqual(json_expanded["sequences"][0]["topk_logprobs"][0][0][0], 1)

  def test_pack_topk_arrays_length_mismatch_raises(self) -> None:
    with self.assertRaises(ValueError):
      pack_topk_arrays([1, 2], [-0.1], k=2, length=1)


class TestVllmSamplerPackTopK(unittest.TestCase):
  def _unpack_ids_lps(self, packed: dict) -> tuple[list[int], list[float]]:
    ids_b, lps_b, _, _ = unpack_topk_b64(packed)
    ids = array.array("i")
    ids.frombytes(ids_b)
    lps = array.array("f")
    lps.frombytes(lps_b)
    return ids.tolist(), lps.tolist()

  def test_flat_logprobs_fast_path_vllm_v1_exact_duplicate(self) -> None:
    # vLLM V1 FlatLogprobs prepends sampled token (rank 2, tid 42) and also lists it at rank 2.
    flat = SimpleNamespace(
      start_indices=[0],
      end_indices=[4],
      token_ids=[42, 10, 42, 99],
      logprobs=[-0.5, -0.2, -0.5, -1.2],
      ranks=[2, 1, 2, 3],
    )
    packed = _pack_vllm_topk(flat, num_tokens=1, topk_k=3)
    ids, lps = self._unpack_ids_lps(packed)
    self.assertEqual(ids, [10, 42, 99])
    self.assertAlmostEqual(lps[0], -0.2, places=5)
    self.assertAlmostEqual(lps[1], -0.5, places=5)
    self.assertAlmostEqual(lps[2], -1.2, places=5)

  def test_flat_logprobs_duplicate_token_different_ranks_falls_back_and_dedups(self) -> None:
    # Duplicate token_id=42 with different ranks (1 and 3) must NOT appear twice in output.
    flat = SimpleNamespace(
      start_indices=[0],
      end_indices=[4],
      token_ids=[42, 10, 42, 99],
      logprobs=[-0.1, -0.4, -0.9, -1.5],
      ranks=[1, 2, 3, 4],
    )
    packed = _pack_vllm_topk(flat, num_tokens=1, topk_k=3)
    ids, lps = self._unpack_ids_lps(packed)
    self.assertEqual(ids, [42, 10, 99])
    self.assertEqual(len(set(ids)), 3)
    self.assertAlmostEqual(lps[0], -0.1, places=5)

  def test_dict_steps_fast_and_fallback_paths(self) -> None:
    def lp(val: float, rank: int | None) -> SimpleNamespace:
      return SimpleNamespace(logprob=val, rank=rank)

    steps = [
      {10: lp(-0.1, 1), 20: lp(-0.5, 2), 30: lp(-math.inf, 3)},
      # Non-contiguous ranks trigger fallback sort.
      {5: lp(-0.2, 2), 6: lp(-0.8, 5), 7: lp(-0.1, None)},
    ]
    packed = _pack_vllm_topk(steps, num_tokens=2, topk_k=3)
    ids, lps = self._unpack_ids_lps(packed)
    self.assertEqual(ids[:3], [10, 20, 30])
    self.assertAlmostEqual(lps[2], TOPK_MASK_LOGPROB, places=2)
    self.assertEqual(ids[3:6], [5, 6, 7])


class TestSamplingDispatcherTopK(unittest.TestCase):
  def test_to_result_deduplicates_and_sorts_by_rank_before_slicing(self) -> None:
    # Unordered + duplicate token_id=7 entries across compact and non-compact paths.
    body = {
      "choices": [
        {
          "token_ids": [7],
          "finish_reason": "stop",
          "logprobs": {
            "content": [
              {
                "logprob": -0.3,
                "top_logprobs": [
                  {"token_id": 99, "logprob": -2.0, "rank": 3},
                  {"token_id": 7, "logprob": -0.3, "rank": 2},
                  {"token_id": 7, "logprob": -0.3, "rank": 2},
                  {"token": "token_id:4", "logprob": -0.1, "rank": 1},
                  {"token_id": 55, "logprob": -3.0, "rank": 4},
                ],
              }
            ]
          },
        }
      ]
    }
    record = {"include_prompt_logprobs": False, "topk_sample_logprobs": 3}

    non_compact = to_result(body, record, compact=False)
    row = non_compact["sequences"][0]["topk_logprobs"][0]
    self.assertEqual([tid for tid, _ in row], [4, 7, 99])

    compact = to_result(body, record, compact=True)
    decoded = decode_topk_rows(compact["sequences"][0])
    self.assertEqual([tid for tid, _ in decoded[0]], [4, 7, 99])


class TestProtoCodecAndCommandsCompat(unittest.TestCase):
  def test_encode_sample_response_fast_binary_and_legacy_rows(self) -> None:
    packed = pack_topk_rows([[(11, -0.25), (22, -1.75)]], k=2)
    result = {
      "type": "sample",
      "sequences": [
        {"tokens": [11], "logprobs": [-0.25], "stop_reason": "stop", **packed},
        {"tokens": [33], "logprobs": [-0.5], "stop_reason": "length", "topk_logprobs": [[(33, -0.5)]], "topk_k": 2},
      ],
      "prompt_logprobs": [None, -0.75],
      "prompt_cache_hit_tokens": 5,
    }
    raw = proto_codec.encode_future_result(result)
    self.assertIsNotNone(raw)
    msg = pb.SampleResponse()
    msg.ParseFromString(raw)
    self.assertEqual(msg.prompt_cache_hit_tokens, 5)
    self.assertEqual(len(msg.sequences), 2)
    self.assertTrue(msg.sequences[0].HasField("topk_sampled_logprobs"))
    self.assertEqual(msg.sequences[0].topk_sampled_logprobs.k, 2)
    self.assertEqual(msg.sequences[0].topk_sampled_logprobs.length, 1)
    self.assertTrue(msg.sequences[1].HasField("topk_sampled_logprobs"))
    self.assertEqual(msg.sequences[1].topk_sampled_logprobs.k, 2)

  def test_sample_command_wire_omits_default_optional_fields(self) -> None:
    default_cmd = commands.Sample(request_id="r1", model_id="m1", prompt_tokens=[1, 2])
    wired = commands.wire(default_cmd)
    self.assertNotIn("top_p", wired["payload"])
    self.assertNotIn("top_k", wired["payload"])
    self.assertNotIn("topk_sample_logprobs", wired["payload"])
    parsed = commands.parse_command(wired)
    self.assertEqual(parsed, default_cmd)

    custom_cmd = commands.Sample(request_id="r2", model_id="m1", prompt_tokens=[1, 2], top_p=0.9, top_k=50, topk_sample_logprobs=16)
    wired_custom = commands.wire(custom_cmd)
    self.assertEqual(wired_custom["payload"]["top_p"], 0.9)
    self.assertEqual(wired_custom["payload"]["top_k"], 50)
    self.assertEqual(wired_custom["payload"]["topk_sample_logprobs"], 16)
    self.assertEqual(commands.parse_command(wired_custom), custom_cmd)

  def test_asample_request_validates_topk_bounds(self) -> None:
    req = api_server.AsampleRequest(topk_sample_logprobs=64)
    self.assertEqual(req.topk_sample_logprobs, 64)
    with self.assertRaises(ValidationError):
      api_server.AsampleRequest(topk_sample_logprobs=-1)
    with self.assertRaises(ValidationError):
      api_server.AsampleRequest(topk_prompt_logprobs=4)


if __name__ == "__main__":
  unittest.main()
