"""Tests and microbenchmark for the fast binary top-K logprobs wire path."""

from __future__ import annotations

import array
import json
import math
import sys
import time
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from server import api_server, proto_codec
from server.proto import tinker_public_pb2 as pb
from server.sampling_dispatcher import HttpSampler, to_result
from server.sampling_store import (
  TOPK_MASK_LOGPROB,
  compact_sample_result,
  decode_topk_rows,
  pack_topk_rows,
  unpack_topk_b64,
)
from server.vllm_sampler import Sampler, _pack_vllm_topk, _sort_step_topk
from tests.test_vllm_sampler import fake_vllm


def _legacy_extract_topk_rows(steps: list[Any], num_tokens: int, topk_k: int) -> list[list[tuple[int, float]]]:
  """Exact legacy vllm_sampler.py top-K extraction for bit-exact comparison."""
  topk_rows: list[list[tuple[int, float]]] = []
  for step in steps:
    if step:
      topk_rows.append(_sort_step_topk(step, topk_k))
    else:
      topk_rows.append([])
  if not steps and num_tokens:
    topk_rows = [[] for _ in range(num_tokens)]
  return topk_rows


def _unpack_proto_topk(msg: pb.TopkLogprobs) -> tuple[list[int], list[float], int, int]:
  ids = array.array("i")
  ids.frombytes(msg.token_ids)
  lps = array.array("f")
  lps.frombytes(msg.logprobs)
  return ids.tolist(), lps.tolist(), msg.k, msg.length


class FastTopkEquivalenceTest(unittest.TestCase):
  def _assert_bit_exact_proto(self, steps: list[Any], tokens: list[int], topk_k: int) -> None:
    legacy_rows = _legacy_extract_topk_rows(steps, len(tokens), topk_k)
    legacy_result = {
      "type": "sample",
      "sequences": [
        {
          "tokens": tokens,
          "logprobs": [-0.5] * len(tokens),
          "stop_reason": "stop",
          "topk_logprobs": legacy_rows,
          "topk_k": topk_k,
        }
      ],
    }
    packed = _pack_vllm_topk(steps, len(tokens), topk_k)
    fast_result = {
      "type": "sample",
      "sequences": [
        {
          "tokens": tokens,
          "logprobs": [-0.5] * len(tokens),
          "stop_reason": "stop",
          **packed,
        }
      ],
    }

    legacy_wire = proto_codec.encode_sample_response(json.loads(json.dumps(legacy_result)))
    fast_wire = api_server._encode_sample_response_fast(json.loads(json.dumps(fast_result)))
    self.assertEqual(fast_wire, legacy_wire)

    # Also verify compact_sample_result on the legacy result matches bit-for-bit.
    compacted_wire = api_server._encode_sample_response_fast(json.loads(json.dumps(compact_sample_result(legacy_result))))
    self.assertEqual(compacted_wire, legacy_wire)

  def test_standard_vllm_rank_ordered_steps_are_bit_exact(self) -> None:
    k = 4
    steps = [
      # Sampled token is rank 1 (in top-K).
      {
        101: SimpleNamespace(logprob=-0.125, rank=1),
        102: SimpleNamespace(logprob=-0.5, rank=2),
        103: SimpleNamespace(logprob=-1.25, rank=3),
        104: SimpleNamespace(logprob=-2.0, rank=4),
      },
      # Sampled token is outside top-K (rank 42).
      {
        999: SimpleNamespace(logprob=-12.5, rank=42),
        201: SimpleNamespace(logprob=-0.25, rank=1),
        202: SimpleNamespace(logprob=-0.75, rank=2),
        203: SimpleNamespace(logprob=-1.5, rank=3),
        204: SimpleNamespace(logprob=-3.0, rank=4),
      },
      # Fewer than k entries, contiguous ranks 1..2.
      {
        301: SimpleNamespace(logprob=-0.1, rank=1),
        302: SimpleNamespace(logprob=-2.1, rank=2),
      },
      # Empty step.
      {},
    ]
    self._assert_bit_exact_proto(steps, [101, 999, 301, 0], k)

  def test_fallback_edge_cases_are_bit_exact(self) -> None:
    k = 3
    steps = [
      # Missing rank attribute altogether.
      {10: SimpleNamespace(logprob=-0.2), 11: SimpleNamespace(logprob=-1.0), 12: SimpleNamespace(logprob=-0.5)},
      # Duplicate rank (two entries claim rank 1), including tid=0 with masked logprob.
      {
        0: SimpleNamespace(logprob=-99999.0, rank=1),
        20: SimpleNamespace(logprob=-0.3, rank=1),
        21: SimpleNamespace(logprob=-0.9, rank=2),
      },
      # Rank gap {1, 3} with fewer than k entries.
      {30: SimpleNamespace(logprob=-0.1, rank=1), 31: SimpleNamespace(logprob=-0.4, rank=3)},
      # Fewer than k entries in 1..k plus an extra entry with rank > k.
      {40: SimpleNamespace(logprob=-0.1, rank=1), 41: SimpleNamespace(logprob=-5.0, rank=50)},
      # Non-finite and below-threshold logprobs (NaN, -inf, +inf, -9999.0).
      {
        50: SimpleNamespace(logprob=math.nan, rank=1),
        51: SimpleNamespace(logprob=-math.inf, rank=2),
        52: SimpleNamespace(logprob=math.inf, rank=3),
      },
      # rank=0 treated as missing rank (10**9) in legacy sorter.
      {60: SimpleNamespace(logprob=-0.1, rank=0), 61: SimpleNamespace(logprob=-0.2, rank=1)},
    ]
    self._assert_bit_exact_proto(steps, [10, 20, 30, 40, 50, 61], k)

  def test_empty_steps_with_tokens_pads_with_mask_sentinel(self) -> None:
    self._assert_bit_exact_proto([], [10, 20, 30], 4)

  def test_flat_logprobs_structure_matches_dict_steps(self) -> None:
    k = 3
    dict_steps = [
      {
        10: SimpleNamespace(logprob=-0.2, rank=1),
        11: SimpleNamespace(logprob=-0.8, rank=2),
        12: SimpleNamespace(logprob=-1.5, rank=3),
      },
      {
        99: SimpleNamespace(logprob=-9.0, rank=100),
        20: SimpleNamespace(logprob=-0.1, rank=1),
        21: SimpleNamespace(logprob=-0.6, rank=2),
        22: SimpleNamespace(logprob=-2.2, rank=3),
      },
    ]
    flat = SimpleNamespace(
      start_indices=[0, 3],
      end_indices=[3, 7],
      token_ids=[10, 11, 12, 99, 20, 21, 22],
      logprobs=[-0.2, -0.8, -1.5, -9.0, -0.1, -0.6, -2.2],
      ranks=[1, 2, 3, 100, 1, 2, 3],
    )
    self.assertEqual(_pack_vllm_topk(flat, 2, k), _pack_vllm_topk(dict_steps, 2, k))

  def test_flat_logprobs_deduplicates_vllm_v1_prepended_sampled_token(self) -> None:
    """vLLM V1 FlatLogprobs prepends sampled_token even when it already appears in top_1..top_K."""
    k = 3
    dict_steps = [
      # Sampled token is rank 1 (prepended and repeated at rank 1).
      {
        10: SimpleNamespace(logprob=-0.2, rank=1),
        11: SimpleNamespace(logprob=-0.8, rank=2),
        12: SimpleNamespace(logprob=-1.5, rank=3),
      },
      # Sampled token is rank 2 (prepended and repeated at rank 2).
      {
        20: SimpleNamespace(logprob=-0.1, rank=1),
        21: SimpleNamespace(logprob=-0.6, rank=2),
        22: SimpleNamespace(logprob=-2.2, rank=3),
      },
      # Sampled token is outside top-K (rank 42), followed by top_1..top_K.
      {
        99: SimpleNamespace(logprob=-9.0, rank=42),
        30: SimpleNamespace(logprob=-0.3, rank=1),
        31: SimpleNamespace(logprob=-0.9, rank=2),
        32: SimpleNamespace(logprob=-1.8, rank=3),
      },
    ]
    flat = SimpleNamespace(
      start_indices=[0, 4, 8],
      end_indices=[4, 8, 12],
      token_ids=[10, 10, 11, 12, 21, 20, 21, 22, 99, 30, 31, 32],
      logprobs=[-0.2, -0.2, -0.8, -1.5, -0.6, -0.1, -0.6, -2.2, -9.0, -0.3, -0.9, -1.8],
      ranks=[1, 1, 2, 3, 2, 1, 2, 3, 42, 1, 2, 3],
    )
    with patch("server.vllm_sampler._finite_topk_logprob", side_effect=AssertionError("unexpected fallback")):
      packed = _pack_vllm_topk(flat, 3, k)
    self.assertEqual(packed, _pack_vllm_topk(dict_steps, 3, k))

  def test_json_backwards_compatibility_in_translate_future_result(self) -> None:
    rows = [[(10, -0.25), (11, -1.5), (12, -99999.0)], [(20, -0.125), (21, -2.0)]]
    packed = pack_topk_rows(rows, k=3)
    stored = {
      "type": "sample_completed",
      "sequences": [{"tokens": [10, 20], "logprobs": [-0.25, -0.125], "stop_reason": "stop", **packed}],
    }
    translated = api_server.translate_future_result(stored)
    self.assertEqual(translated["type"], "sample")
    seq = translated["sequences"][0]
    self.assertNotIn("topk_token_ids_b64", seq)
    self.assertNotIn("topk_logprobs_b64", seq)
    self.assertEqual(seq["topk_k"], 3)
    self.assertEqual(len(seq["topk_logprobs"]), 2)
    # Row 0 preserves (12, -99999.0) because tid=12 != 0; row 1 strips the trailing (0, -99999.0) pad.
    self.assertEqual([t for t, _ in seq["topk_logprobs"][0]], [10, 11, 12])
    self.assertAlmostEqual(seq["topk_logprobs"][0][0][1], -0.25, places=6)
    self.assertAlmostEqual(seq["topk_logprobs"][0][1][1], -1.5, places=6)
    self.assertAlmostEqual(seq["topk_logprobs"][0][2][1], TOPK_MASK_LOGPROB, places=3)
    self.assertEqual([t for t, _ in seq["topk_logprobs"][1]], [20, 21])
    self.assertAlmostEqual(seq["topk_logprobs"][1][0][1], -0.125, places=6)
    self.assertAlmostEqual(seq["topk_logprobs"][1][1][1], -2.0, places=6)

  def test_encode_sample_response_fast_accepts_legacy_uncompacted_result(self) -> None:
    legacy = {
      "type": "sample",
      "sequences": [
        {
          "tokens": [10, 20],
          "logprobs": [-0.25, -0.5],
          "stop_reason": "stop",
          "topk_logprobs": [[(10, -0.25), (11, -1.0)], [(20, -0.5)]],
          "topk_k": 2,
        }
      ],
    }
    self.assertEqual(api_server._encode_sample_response_fast(legacy), proto_codec.encode_sample_response(legacy))

  def test_sampler_generate_emits_binary_topk_end_to_end(self) -> None:
    import asyncio

    class TopkFakeEngine:
      errored = False

      async def generate(self, prompt, sampling_params, request_id, lora_request):
        choice = SimpleNamespace(
          token_ids=[10, 20],
          logprobs=[
            {10: SimpleNamespace(logprob=-0.25, rank=1), 11: SimpleNamespace(logprob=-1.25, rank=2)},
            {99: SimpleNamespace(logprob=-9.0, rank=50), 20: SimpleNamespace(logprob=-0.5, rank=1), 21: SimpleNamespace(logprob=-2.5, rank=2)},
          ],
          finish_reason="stop",
        )
        yield SimpleNamespace(outputs=[choice], prompt_logprobs=None)

    record = {
      "request_id": "req-1",
      "model": "base",
      "prompt_token_ids": [1, 2],
      "sampling_params": {"n": 1, "max_tokens": 2},
      "include_prompt_logprobs": False,
      "topk_sample_logprobs": 2,
    }
    with patch.dict(sys.modules, fake_vllm()):
      result = asyncio.run(Sampler(TopkFakeEngine(), "base").generate(record))

    seq = result["sequences"][0]
    self.assertIn("topk_token_ids_b64", seq)
    self.assertIn("topk_logprobs_b64", seq)
    self.assertNotIn("topk_logprobs", seq)
    self.assertIsNotNone(unpack_topk_b64(seq))
    self.assertEqual(decode_topk_rows(seq), [[[10, -0.25], [11, -1.25]], [[20, -0.5], [21, -2.5]]])

    msg = pb.SampleResponse()
    msg.ParseFromString(api_server._encode_sample_response_fast(json.loads(json.dumps(result))))
    ids, lps, k, length = _unpack_proto_topk(msg.sequences[0].topk_sampled_logprobs)
    self.assertEqual((ids, lps, k, length), ([10, 11, 20, 21], [-0.25, -1.25, -0.5, -2.5], 2, 2))

  def test_routed_to_result_compact_matches_legacy_bit_for_bit(self) -> None:
    record = {"prompt_token_ids": [1, 2], "sampling_params": {"n": 1, "max_tokens": 2}, "include_prompt_logprobs": False, "topk_sample_logprobs": 3}
    body = {
      "choices": [
        {
          "token_ids": [10, 20],
          "finish_reason": "stop",
          "logprobs": {
            "content": [
              {
                "token_id": 10,
                "logprob": -0.2,
                "top_logprobs": [
                  {"token_id": 10, "logprob": -0.2},
                  {"token_id": 11, "logprob": -1.5},
                  {"token_id": 12, "logprob": -9999.0},
                ],
              },
              {
                "token": "token_id:20",
                "logprob": -0.1,
                "top_logprobs": [
                  {"token": "token_id:20", "logprob": -0.1},
                  {"token": "token_id:21", "logprob": -2.5},
                ],
              },
            ]
          },
        }
      ]
    }
    legacy = to_result(body, record, compact=False)
    compact = to_result(body, record, compact=True)
    self.assertIn("topk_token_ids_b64", compact["sequences"][0])
    self.assertNotIn("topk_logprobs", compact["sequences"][0])
    self.assertEqual(
      api_server._encode_sample_response_fast(json.loads(json.dumps(compact))),
      proto_codec.encode_sample_response(json.loads(json.dumps(legacy))),
    )

  def test_detokenize_disabled_only_when_no_stop_strings(self) -> None:
    import asyncio

    seen_vllm: list[dict] = []

    class CaptureEngine:
      errored = False

      async def generate(self, prompt, sampling_params, request_id, lora_request):
        seen_vllm.append(dict(sampling_params))
        choice = SimpleNamespace(token_ids=[10], logprobs=[{10: SimpleNamespace(logprob=-0.5, rank=1)}], finish_reason="stop")
        yield SimpleNamespace(outputs=[choice], prompt_logprobs=None)

    base_rec = {
      "request_id": "req-detok",
      "model": "base",
      "revision": "",
      "prompt_token_ids": [1, 2],
      "include_prompt_logprobs": False,
      "topk_sample_logprobs": 2,
    }
    rec_no_stop = {**base_rec, "sampling_params": {"n": 1, "max_tokens": 2, "stop": [], "stop_token_ids": [2]}}
    rec_with_stop = {**base_rec, "sampling_params": {"n": 1, "max_tokens": 2, "stop": ["</answer>"], "stop_token_ids": []}}

    with patch.dict(sys.modules, fake_vllm()):
      asyncio.run(Sampler(CaptureEngine(), "base").generate(rec_no_stop))
      asyncio.run(Sampler(CaptureEngine(), "base").generate(rec_with_stop))
    self.assertIs(seen_vllm[0].get("detokenize"), False)
    self.assertNotIn("detokenize", seen_vllm[1])

    seen_http: list[dict] = []

    class FakeResponse:
      status_code = 200
      headers: dict[str, str] = {}

      def json(self):
        return {
          "choices": [
            {
              "token_ids": [10],
              "finish_reason": "stop",
              "logprobs": {"content": [{"token_id": 10, "logprob": -0.5, "top_logprobs": [{"token_id": 10, "logprob": -0.5}]}]},
            }
          ]
        }

    class FakeHttp:
      async def post(self, url, json, timeout=None):
        seen_http.append(json["sampling_params"])
        return FakeResponse()

      async def get(self, url, timeout=None):
        return SimpleNamespace(raise_for_status=lambda: SimpleNamespace(json=lambda: {"weight_version": "default"}))

    http_sampler = HttpSampler(FakeHttp(), "pool", "http://router", [])
    res = asyncio.run(http_sampler.generate(rec_no_stop))
    self.assertIn("topk_token_ids_b64", res["sequences"][0])
    asyncio.run(http_sampler.generate(rec_with_stop))
    self.assertIs(seen_http[0].get("detokenize"), False)
    self.assertNotIn("detokenize", seen_http[1])


class FastTopkBenchmarkTest(unittest.TestCase):
  def test_microbenchmark_512x250x32_speedup_and_exactness(self) -> None:
    """Measure old nested JSON vs new binary b64 on 512 seqs x 250 tokens x k=32 (128k tokens)."""
    # Build 8 distinct sequences and replicate 64x (512 total sequences = 128,000 tokens = 4,096,000 top-K entries).
    seq_len = 250
    k = 32
    base_steps: list[list[dict[int, Any]]] = []
    for s in range(8):
      steps = []
      for t in range(seq_len):
        d = {}
        if (s + t) % 2 == 0:
          d[1000 + t] = SimpleNamespace(logprob=-0.1, rank=1)
          for r in range(2, k + 1):
            d[r] = SimpleNamespace(logprob=-0.1 * r, rank=r)
        else:
          d[99999] = SimpleNamespace(logprob=-15.0, rank=500)
          for r in range(1, k + 1):
            d[r] = SimpleNamespace(logprob=-0.1 * r, rank=r)
        steps.append(d)
      base_steps.append(steps)
    tokens = list(range(seq_len))
    lps = [-0.5] * seq_len

    # Old path (64 prompts x 8 seqs = 512 seqs).
    t0 = time.perf_counter()
    old_base_seqs = [
      {"tokens": tokens, "logprobs": lps, "stop_reason": "stop", "topk_logprobs": _legacy_extract_topk_rows(steps, seq_len, k), "topk_k": k}
      for steps in base_steps
    ]
    t_old_extract = (time.perf_counter() - t0) * 64
    old_result = {"type": "sample", "sequences": old_base_seqs * 64}

    t0 = time.perf_counter()
    old_json = json.dumps(old_result)
    t_old_dumps = time.perf_counter() - t0

    t0 = time.perf_counter()
    old_loaded = json.loads(old_json)
    t_old_loads = time.perf_counter() - t0

    t0 = time.perf_counter()
    old_pb = proto_codec.encode_sample_response(old_loaded)
    t_old_pb = time.perf_counter() - t0

    # New path (64 prompts x 8 seqs = 512 seqs).
    t0 = time.perf_counter()
    new_base_seqs = [{"tokens": tokens, "logprobs": lps, "stop_reason": "stop", **_pack_vllm_topk(steps, seq_len, k)} for steps in base_steps]
    t_new_extract = (time.perf_counter() - t0) * 64
    new_result = {"type": "sample", "sequences": new_base_seqs * 64}

    t0 = time.perf_counter()
    new_json = json.dumps(new_result)
    t_new_dumps = time.perf_counter() - t0

    t0 = time.perf_counter()
    new_loaded = json.loads(new_json)
    t_new_loads = time.perf_counter() - t0

    t0 = time.perf_counter()
    new_pb = api_server._encode_sample_response_fast(new_loaded)
    t_new_pb = time.perf_counter() - t0

    self.assertEqual(new_pb, old_pb)
    old_wire_sec = t_old_dumps + t_old_loads + t_old_pb
    new_wire_sec = t_new_dumps + t_new_loads + t_new_pb
    old_total = t_old_extract + old_wire_sec
    new_total = t_new_extract + new_wire_sec
    print(
      f"\n[bench 512x{seq_len}x{k}] OLD: extract={t_old_extract:.3f}s dumps={t_old_dumps:.3f}s ({len(old_json) / 1e6:.1f}MB) "
      f"loads={t_old_loads:.3f}s pb={t_old_pb:.3f}s total={old_total:.3f}s (wire={old_wire_sec:.3f}s)"
    )
    print(
      f"[bench 512x{seq_len}x{k}] NEW: extract={t_new_extract:.3f}s dumps={t_new_dumps:.3f}s ({len(new_json) / 1e6:.1f}MB) "
      f"loads={t_new_loads:.3f}s pb={t_new_pb:.3f}s total={new_total:.3f}s (wire={new_wire_sec:.3f}s) "
      f"speedup: wire={old_wire_sec / max(1e-6, new_wire_sec):.1f}x total={old_total / max(1e-6, new_total):.1f}x"
    )
    self.assertLess(new_wire_sec, old_wire_sec / 4.0)
    self.assertLess(new_total, old_total / 2.0)


if __name__ == "__main__":
  unittest.main()
