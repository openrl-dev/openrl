"""Tests and microbenchmark for the fast binary top-K logprobs wire path."""

from __future__ import annotations

import array
import asyncio
import json
import math
import sys
import time
import unittest
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import torch

from server import api_server, proto_codec
from server.proto import tinker_public_pb2 as pb
from server.sampling_dispatcher import HttpSampler, to_result
from server.sampling_store import (
  TOPK_MASK_LOGPROB,
  SamplingStore,
  compact_sample_result,
  decode_topk_rows,
  extract_topk_blobs_for_redis,
  pack_topk_blob,
  pack_topk_rows,
  put_local_topk_blob,
  topk_cache_key,
  unpack_topk_b64,
  unpack_topk_blob,
)
from server.vllm_sampler import Sampler, _pack_vllm_topk, _sort_step_topk
from tests.test_vllm_sampler import fake_vllm
from training.trainer_worker import BaseTrainerWorker
from training.types import Datum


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


class _TinyLM(torch.nn.Module):
  def __init__(self, vocab_size: int = 32, hidden_size: int = 16) -> None:
    super().__init__()
    self.embed = torch.nn.Embedding(vocab_size, hidden_size)
    self.lm_head = torch.nn.Linear(hidden_size, vocab_size, bias=False)
    self.config = SimpleNamespace(get_text_config=lambda: SimpleNamespace(final_logit_softcapping=None))

  def get_output_embeddings(self) -> torch.nn.Module:
    return self.lm_head

  def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, **kwargs: Any) -> SimpleNamespace:
    h = self.embed(input_ids)
    return SimpleNamespace(hidden_states=[h], logits=self.lm_head(h))


class DirectRedisTopkBypassTest(unittest.TestCase):
  def test_pack_unpack_topk_blob_roundtrip_and_corruption_guards(self) -> None:
    packed = pack_topk_rows([[(3, -0.25), (7, -1.5)], [(1, -0.1), (9, -2.0)]], k=2)
    ids_b, lps_b, k, length = unpack_topk_b64(packed)
    blob = pack_topk_blob(ids_b, lps_b, k, length)
    self.assertEqual(len(blob), 8 + 2 * 2 * 8)
    ids_out, lps_out, k_out, len_out = unpack_topk_blob(blob)
    self.assertEqual((ids_out, lps_out, k_out, len_out), (ids_b, lps_b, 2, 2))

    # Empty blob is valid.
    empty = pack_topk_blob(b"", b"", 4, 0)
    self.assertEqual(unpack_topk_blob(empty), (b"", b"", 4, 0))

    # Corrupt / truncated blobs raise ValueError.
    with self.assertRaises(ValueError):
      unpack_topk_blob(b"short")
    with self.assertRaises(ValueError):
      unpack_topk_blob(blob[:-4])

  def test_extract_topk_blobs_for_redis_strips_payload_and_assigns_sequence_ids(self) -> None:
    rows = [[(5, -0.2), (8, -1.1)], [(2, -0.4), (9, -1.9)]]
    result = {
      "type": "sample",
      "sequences": [
        {"tokens": [5, 2], "logprobs": [-0.2, -0.4], "stop_reason": "stop", **pack_topk_rows(rows, k=2)},
        {"tokens": [8, 9], "logprobs": [-1.1, -1.9], "stop_reason": "length", "topk_logprobs": rows, "topk_k": 2},
      ],
    }
    stripped, blobs = extract_topk_blobs_for_redis("req-123", result)
    self.assertEqual([sid for sid, _ in blobs], ["req-123:0", "req-123:1"])
    for idx, seq in enumerate(stripped["sequences"]):
      self.assertEqual(seq["topk_sequence_id"], f"req-123:{idx}")
      self.assertEqual(seq["topk_k"], 2)
      self.assertEqual(seq["topk_length"], 2)
      self.assertNotIn("topk_token_ids_b64", seq)
      self.assertNotIn("topk_logprobs_b64", seq)
      self.assertNotIn("topk_logprobs", seq)

    # Protobuf encoding omits bulky topk_sampled_logprobs completely.
    encoded = api_server._encode_sample_response_fast(stripped)
    msg = pb.SampleResponse()
    msg.ParseFromString(encoded)
    self.assertEqual(len(msg.sequences), 2)
    self.assertEqual(msg.sequences[0].topk_sampled_logprobs.length, 0)
    self.assertEqual(msg.sequences[0].topk_sampled_logprobs.token_ids, b"")

  def test_proto_codec_decodes_loss_fn_input_spans(self) -> None:
    req = pb.ForwardBackwardRequest(model_id="m-1", seq_id=1, loss_fn="reinforce")
    d = req.data.add()
    chunk = d.model_input.add()
    chunk.encoded_text.tokens = proto_codec._to_bytes(proto_codec._INT32, [1, 2, 3, 4])
    d.loss_fn_inputs["target_tokens"].dtype = pb.DTYPE_INT64
    d.loss_fn_inputs["target_tokens"].dense = proto_codec._to_bytes(proto_codec._INT64, [2, 3, 4, 5])
    s0 = d.loss_fn_input_spans.add()
    s0.prompt_tokens.sequence_id = "prompt-0"
    s0.prompt_tokens.offset = 0
    s0.prompt_tokens.length = 2
    s1 = d.loss_fn_input_spans.add()
    s1.sampled_tokens.sequence_id = "req-42:0"
    s1.sampled_tokens.offset = 1
    s1.sampled_tokens.length = 2

    decoded = proto_codec.decode_forward_backward(req.SerializeToString())
    datum_dict = decoded["forward_backward_input"]["data"][0]
    self.assertEqual(
      datum_dict["loss_fn_input_spans"],
      [
        {"type": "prompt_tokens", "sequence_id": "prompt-0", "offset": 0, "length": 2},
        {"type": "sampled_tokens", "sequence_id": "req-42:0", "offset": 1, "length": 2},
      ],
    )
    datum = Datum.model_validate(datum_dict)
    self.assertEqual(datum.loss_fn_input_spans, datum_dict["loss_fn_input_spans"])

  def test_sampling_store_set_result_writes_redis_topk_keys_atomically(self) -> None:
    written_sets: list[tuple[str, bytes, int | None]] = []
    written_futures: list[tuple[str, str]] = []

    class FakePipe:
      async def xrange(self, stream, start, end):
        return [("1-0", {})]

      def multi(self):
        pass

      def set(self, key, val, ex=None):
        written_sets.append((key, val, ex))

      def rpush(self, key, val):
        written_futures.append((key, val))

      def expire(self, key, ttl):
        pass

      def xdel(self, stream, entry_id):
        pass

    class FakeRedis:
      async def transaction(self, fn, *keys, value_from_callable=False):
        return await fn(FakePipe())

    store = SamplingStore(FakeRedis())  # type: ignore[arg-type]
    rows = [[(4, -0.3), (7, -1.2)], [(9, -0.5), (1, -2.0)]]
    record = {"request_id": "req-77", "pool": "p1", "job": "j1", "entry_id": "1000-0", "topk_transport": "redis"}
    result = {
      "type": "sample",
      "sequences": [{"tokens": [4, 9], "logprobs": [-0.3, -0.5], "stop_reason": "stop", **pack_topk_rows(rows, k=2)}],
    }
    saved = asyncio.run(store.set_result(record, result, started_at=1.0))
    self.assertTrue(saved)
    self.assertEqual(len(written_sets), 1)
    self.assertEqual(written_sets[0][0], topk_cache_key("req-77:0"))
    self.assertIsInstance(written_sets[0][1], bytes)
    self.assertGreater(written_sets[0][2], 0)

    future_payload = json.loads(written_futures[0][1])
    seq0 = future_payload["sequences"][0]
    self.assertEqual(seq0["topk_sequence_id"], "req-77:0")
    self.assertNotIn("topk_token_ids_b64", seq0)
    self.assertNotIn("topk_logprobs_b64", seq0)

  def test_end_to_end_forward_backward_equivalence_sequence_id_and_spans(self) -> None:
    torch.manual_seed(0)
    worker = BaseTrainerWorker()
    worker.device = torch.device("cpu")

    # 2 sequences: prompt len = 2 (weight 0), completion len = 3 (weight 1), K = 4.
    topk_rows_0 = [
      [(3, -0.2), (5, -1.1), (8, -2.0), (11, -3.1)],
      [(4, -0.3), (6, -1.3), (9, -2.2), (12, -3.4)],
      [(7, -0.4), (2, -1.5), (10, -2.5), (13, -3.7)],
    ]
    topk_rows_1 = [
      [(6, -0.15), (1, -1.4), (14, -2.1), (15, -3.0)],
      [(8, -0.35), (2, -1.2), (16, -2.3), (17, -3.2)],
      [(9, -0.55), (3, -1.6), (18, -2.6), (19, -3.5)],
    ]
    sample_res = {
      "type": "sample",
      "sequences": [
        {"tokens": [3, 4, 7], "logprobs": [-0.2, -0.3, -0.4], "stop_reason": "stop", **pack_topk_rows(topk_rows_0, k=4)},
        {"tokens": [6, 8, 9], "logprobs": [-0.15, -0.35, -0.55], "stop_reason": "stop", **pack_topk_rows(topk_rows_1, k=4)},
      ],
    }
    _, blobs = extract_topk_blobs_for_redis("req-eq", sample_res)
    blob_store = dict(blobs)

    mget_calls: list[list[str]] = []

    def fake_loader(seq_ids: list[str]) -> dict[str, bytes]:
      mget_calls.append(list(seq_ids))
      return {sid: blob_store[sid] for sid in seq_ids if sid in blob_store}

    worker._topk_blob_loader = fake_loader

    def make_base_inputs(target: list[int], lps: list[float], adv: list[float]) -> dict[str, Any]:
      return {
        "target_tokens": {"data": target},
        "logprobs": {"data": lps},
        "advantages": {"data": adv},
        "weights": {"data": [0.0, 0.0, 1.0, 1.0, 1.0]},
      }

    inline_datums = [
      Datum.model_validate(
        {
          "model_input": [1, 2, 3, 4, 7],
          "loss_fn_inputs": {
            **make_base_inputs([2, 3, 4, 7, 0], [0.0, 0.0, -0.2, -0.3, -0.4], [0.0, 0.0, 1.0, 1.0, 1.0]),
            "topk_token_ids": {"data": [tid for row in topk_rows_0 for tid, _ in row], "shape": [3, 4]},
            "topk_logprobs": {"data": [lp for row in topk_rows_0 for _, lp in row], "shape": [3, 4]},
          },
        }
      ),
      Datum.model_validate(
        {
          "model_input": [1, 5, 6, 8, 9],
          "loss_fn_inputs": {
            **make_base_inputs([5, 6, 8, 9, 0], [0.0, 0.0, -0.15, -0.35, -0.55], [0.0, 0.0, -1.0, -1.0, -1.0]),
            "topk_token_ids": {"data": [tid for row in topk_rows_1 for tid, _ in row], "shape": [3, 4]},
            "topk_logprobs": {"data": [lp for row in topk_rows_1 for _, lp in row], "shape": [3, 4]},
          },
        }
      ),
    ]
    seq_id_datums = [
      Datum.model_validate(
        {
          "model_input": [1, 2, 3, 4, 7],
          "loss_fn_inputs": make_base_inputs([2, 3, 4, 7, 0], [0.0, 0.0, -0.2, -0.3, -0.4], [0.0, 0.0, 1.0, 1.0, 1.0]),
          "topk_sequence_id": "req-eq:0",
        }
      ),
      Datum.model_validate(
        {
          "model_input": [1, 5, 6, 8, 9],
          "loss_fn_inputs": make_base_inputs([5, 6, 8, 9, 0], [0.0, 0.0, -0.15, -0.35, -0.55], [0.0, 0.0, -1.0, -1.0, -1.0]),
          "topk_sequence_id": "req-eq:1",
        }
      ),
    ]
    span_datums = [
      Datum.model_validate(
        {
          "model_input": [1, 2, 3, 4, 7],
          "loss_fn_inputs": make_base_inputs([2, 3, 4, 7, 0], [0.0, 0.0, -0.2, -0.3, -0.4], [0.0, 0.0, 1.0, 1.0, 1.0]),
          "loss_fn_input_spans": [
            {"type": "prompt_tokens", "length": 2},
            {"type": "sampled_tokens", "sequence_id": "req-eq:0", "offset": 0, "length": 3},
          ],
        }
      ),
      Datum.model_validate(
        {
          "model_input": [1, 5, 6, 8, 9],
          "loss_fn_inputs": make_base_inputs([5, 6, 8, 9, 0], [0.0, 0.0, -0.15, -0.35, -0.55], [0.0, 0.0, -1.0, -1.0, -1.0]),
          "loss_fn_input_spans": [
            {"type": "prompt_tokens", "length": 2},
            {"type": "sampled_tokens", "sequence_id": "req-eq:1", "offset": 0, "length": 3},
          ],
        }
      ),
    ]

    for loss_fn, cfg in (
      ("importance_sampling", {"score_centering": True, "mis_ratio_max": 2.0}),
      ("reinforce", {"score_centering": True}),
    ):
      base_model = _TinyLM()
      init_state = {k: v.clone() for k, v in base_model.state_dict().items()}

      results = {}
      grads = {}
      mget_calls.clear()
      for label, datums in (("inline", inline_datums), ("seq_id", seq_id_datums), ("spans", span_datums)):
        model = _TinyLM()
        model.load_state_dict(init_state)
        out = worker.forward_backward(model, datums, loss_fn=loss_fn, loss_config=cfg)
        results[label] = out["metrics"]["loss:sum"]
        grads[label] = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}

      # Exactly 1 batched MGET call for seq_id batch and 1 for spans batch.
      self.assertEqual(len(mget_calls), 2)
      self.assertEqual(mget_calls[0], ["req-eq:0", "req-eq:1"])
      self.assertEqual(mget_calls[1], ["req-eq:0", "req-eq:1"])

      for label in ("seq_id", "spans"):
        self.assertAlmostEqual(results[label], results["inline"], places=6)
        for name, ref_grad in grads["inline"].items():
          self.assertTrue(torch.allclose(grads[label][name], ref_grad, atol=1e-6), f"{loss_fn}/{label}/{name} mismatch")

  def test_topk_offset_local_cache_and_error_guards(self) -> None:
    worker = BaseTrainerWorker()
    worker.device = torch.device("cpu")
    rows = [[(1, -0.1), (2, -0.5)], [(3, -0.2), (4, -0.6)], [(5, -0.3), (6, -0.7)]]
    _, blobs = extract_topk_blobs_for_redis("req-off", {"type": "sample", "sequences": [pack_topk_rows(rows, k=2)]})
    put_local_topk_blob("req-off:0", blobs[0][1])

    # Offset=1 slices rows [1, 2] via local cache fallback (no REDIS_URL needed).
    with patch.dict("os.environ", {"REDIS_URL": ""}):
      datum = Datum.model_validate(
        {
          "model_input": [10, 11, 12],
          "loss_fn_inputs": {"target_tokens": [11, 12, 13]},
          "topk_sequence_id": "req-off:0",
          "topk_offset": 1,
        }
      )
      ids, lps = worker.pad_topk_inputs([datum], [3], torch.tensor([[0.0, 1.0, 1.0]]))
      self.assertEqual(ids[0, 1].tolist(), [3, 4])
      self.assertEqual(ids[0, 2].tolist(), [5, 6])
      self.assertAlmostEqual(float(lps[0, 1, 0]), -0.2, places=5)

      # Missing sequence_id raises a clear cache-miss ValueError.
      missing = Datum.model_validate({"model_input": [1, 2], "loss_fn_inputs": {}, "topk_sequence_id": "req-missing:0"})
      with self.assertRaisesRegex(ValueError, "Top-K cache miss"):
        worker.pad_topk_inputs([missing], [2], torch.tensor([[1.0, 1.0]]))

      # Uncovered weighted position in provenance spans raises ValueError.
      uncovered = Datum.model_validate(
        {
          "model_input": [1, 2, 3],
          "loss_fn_inputs": {},
          "loss_fn_input_spans": [
            {"type": "prompt_tokens", "length": 1},
            {"type": "sampled_tokens", "sequence_id": "req-off:0", "offset": 0, "length": 2},
          ],
        }
      )
      with self.assertRaisesRegex(ValueError, "do not cover"):
        worker.pad_topk_inputs([uncovered], [3], torch.tensor([[1.0, 1.0, 1.0]]))

  def test_benchmark_redis_bypass_vs_inline_payload_and_pad_speed(self) -> None:
    """Compare inline JSON+protobuf round-trip vs direct Redis sequence_id bypass on 512x250x32."""
    seq_len, k = 250, 32
    tokens = list(range(seq_len))
    lps = [-0.5] * seq_len
    packed_one = pack_topk_rows([[(j + 1, -0.1 * (j + 1)) for j in range(k)] for _ in range(seq_len)], k=k)
    full_result = {
      "type": "sample",
      "sequences": [{"tokens": tokens, "logprobs": lps, "stop_reason": "stop", **packed_one} for _ in range(512)],
    }

    # Inline path: client receives 512 top-K sequences in JSON/protobuf.
    inline_json_bytes = len(json.dumps(full_result))
    inline_pb_bytes = len(api_server._encode_sample_response_fast(full_result))

    # Direct Redis bypass path: strip top-K into binary blobs, client only gets sequence_ids.
    t0 = time.perf_counter()
    stripped, blobs = extract_topk_blobs_for_redis("bench-req", full_result)
    t_extract = time.perf_counter() - t0
    redis_json_bytes = len(json.dumps(stripped))
    redis_pb_bytes = len(api_server._encode_sample_response_fast(stripped))

    # Trainer pad_topk_inputs on 64 sequences (a realistic training microbatch) from Redis blobs.
    worker = BaseTrainerWorker()
    worker.device = torch.device("cpu")
    blob_map = dict(blobs[:64])
    worker._topk_blob_loader = lambda sids: {sid: blob_map[sid] for sid in sids}
    redis_datums = [Datum.model_validate({"model_input": tokens, "loss_fn_inputs": {}, "topk_sequence_id": f"bench-req:{i}"}) for i in range(64)]
    weights = torch.ones((64, seq_len), dtype=torch.float32)

    t0 = time.perf_counter()
    ids_t, lps_t = worker.pad_topk_inputs(redis_datums, [seq_len] * 64, weights)
    t_pad_redis = time.perf_counter() - t0
    self.assertEqual(tuple(ids_t.shape), (64, seq_len, k))
    self.assertEqual(tuple(lps_t.shape), (64, seq_len, k))

    print(
      f"\n[bench redis-bypass 512x{seq_len}x{k}] "
      f"client JSON: {inline_json_bytes / 1e6:.2f}MB -> {redis_json_bytes / 1e6:.2f}MB ({inline_json_bytes / redis_json_bytes:.1f}x smaller), "
      f"client PB: {inline_pb_bytes / 1e6:.2f}MB -> {redis_pb_bytes / 1e6:.2f}MB ({inline_pb_bytes / redis_pb_bytes:.1f}x smaller), "
      f"extract_512={t_extract:.3f}s, trainer_pad_64={t_pad_redis * 1000:.1f}ms"
    )
    self.assertLess(redis_json_bytes, inline_json_bytes / 20.0)
    self.assertLess(redis_pb_bytes, inline_pb_bytes / 20.0)


if __name__ == "__main__":
  unittest.main()
