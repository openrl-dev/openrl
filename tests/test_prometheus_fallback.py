"""Finite-sample fallback through the actual Prometheus HTTP response reader."""

import os
import unittest
from unittest.mock import patch

import httpx

from server.observability import metrics

PROFILE = "DCGM_FI_PROF_GR_ENGINE_ACTIVE"
UTIL = "DCGM_FI_DEV_GPU_UTIL"


def series(gpu, *values):
  return {"metric": {"UUID": gpu}, "values": [[index * 10, value] for index, value in enumerate(values)]}


class PrometheusFallbackTest(unittest.IsolatedAsyncioTestCase):
  def setUp(self):
    self.answers = {}
    self.queries = []
    real_client = httpx.AsyncClient

    def respond(request):
      self.assertEqual(request.url.host, "metrics.invalid")
      self.assertEqual(request.url.path, "/api/v1/query_range")
      expression = request.url.params["query"]
      metric = next(name for name in (PROFILE, UTIL) if name in expression)
      self.queries.append(metric)
      return httpx.Response(200, json={"status": "success", "data": {"resultType": "matrix", "result": self.answers.get(metric, [])}})

    self.enterContext(patch.dict(os.environ, {"OPEN_RL_PROMETHEUS_URL": "https://metrics.invalid"}))
    self.enterContext(patch.object(httpx, "AsyncClient", lambda **kwargs: real_client(transport=httpx.MockTransport(respond), **kwargs)))

  async def query(self):
    return await metrics.query("gpu_busy", ["GPU-a", "GPU-b"], 0, 60, 6)

  async def test_nonfinite_profile_samples_allow_the_utilization_fallback(self):
    self.answers[PROFILE] = [series("GPU-a", "NaN", "+Inf", "-Inf")]
    self.answers[UTIL] = [series("GPU-a", "42")]
    answer = await self.query()
    self.assertEqual(answer["metric"], UTIL)
    self.assertEqual(answer["series"], [{"labels": {"UUID": "GPU-a"}, "points": [[0.0, 42.0]]}])
    self.assertEqual(self.queries, [PROFILE, UTIL])

  async def test_empty_profile_rows_allow_the_utilization_fallback(self):
    self.answers[PROFILE] = [series("GPU-a")]
    self.answers[UTIL] = [series("GPU-a", "42")]
    self.assertEqual((await self.query())["metric"], UTIL)
    self.assertEqual(self.queries, [PROFILE, UTIL])

  async def test_a_primary_metric_with_valid_samples_keeps_precedence(self):
    self.answers[PROFILE] = [series("GPU-a", "NaN"), series("GPU-b", "NaN", "25")]
    self.answers[UTIL] = [series("GPU-a", "80")]
    answer = await self.query()
    self.assertEqual(answer["metric"], PROFILE)
    self.assertEqual(answer["series"], [{"labels": {"UUID": "GPU-b"}, "points": [[10.0, 25.0]]}])
    self.assertEqual(self.queries, [PROFILE])

  async def test_zero_is_usable_primary_data(self):
    self.answers[PROFILE] = [series("GPU-a", "0")]
    self.answers[UTIL] = [series("GPU-a", "80")]
    answer = await self.query()
    self.assertEqual(answer["metric"], PROFILE)
    self.assertEqual(answer["series"][0]["points"], [[0.0, 0.0]])
    self.assertEqual(self.queries, [PROFILE])

  async def test_no_finite_samples_in_either_metric_returns_no_series(self):
    self.answers[PROFILE] = [series("GPU-a", "NaN")]
    self.answers[UTIL] = [series("GPU-a", "+Inf")]
    answer = await self.query()
    self.assertEqual(answer["series"], [])
    self.assertEqual(self.queries, [PROFILE, UTIL])

  async def test_null_primary_results_keep_the_existing_fallback(self):
    self.answers[PROFILE] = None
    self.answers[UTIL] = [series("GPU-a", "42")]
    self.assertEqual((await self.query())["metric"], UTIL)
    self.assertEqual(self.queries, [PROFILE, UTIL])
