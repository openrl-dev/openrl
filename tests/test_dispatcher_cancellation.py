"""Owned sampler tasks stop when another result publisher has already answered them."""

import asyncio
import json
import tempfile
import uuid
from pathlib import Path
from unittest.mock import patch

from server.sampling_dispatcher import Dispatcher, failed
from server.sampling_store import SamplingStore, future_key
from tests.redis_server import RedisTestCase

SAMPLE = {"type": "sample", "sequences": [{"tokens": [7], "logprobs": [-0.1], "stop_reason": "length"}]}


class ControlledSampler:
  def __init__(self):
    self.started = asyncio.Event()
    self.release = asyncio.Event()
    self.cancelled = asyncio.Event()
    self.jobs: list[str] = []

  async def ensure_weights(self, revision):
    return True

  async def generate(self, record):
    self.jobs.append(record["job"])
    if record["job"] == "blocked":
      self.started.set()
      try:
        await self.release.wait()
      except asyncio.CancelledError:
        self.cancelled.set()
        raise
    return SAMPLE


class DispatcherCancellationTest(RedisTestCase):
  async def asyncSetUp(self):
    await super().asyncSetUp()
    self.store = SamplingStore(self.redis)
    self.pool = f"sampler-{uuid.uuid4()}"
    self.sampler = ControlledSampler()
    self.dispatcher = Dispatcher(self.store, self.pool, self.sampler, concurrency=1)
    self.addAsyncCleanup(self.stop_sends)

  async def stop_sends(self):
    self.sampler.release.set()
    tasks = list(self.dispatcher.in_flight.values())
    for task in tasks:
      task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)

  async def accept(self, job, revision=""):
    record = {
      "request_id": str(uuid.uuid4()),
      "pool": self.pool,
      "job": job,
      "model": job,
      "revision": revision,
      "prompt_token_ids": [1],
      "sampling_params": {"n": 1, "max_tokens": 1},
      "include_prompt_logprobs": False,
    }
    await self.store.accept(record)
    return record

  async def start_blocked_send(self, revision=""):
    record = await self.accept("blocked", revision)
    await self.dispatcher.dispatch()
    await asyncio.wait_for(self.sampler.started.wait(), timeout=2)
    return record, self.dispatcher.in_flight[record["request_id"]]

  async def assert_released_for_live_job(self, old_task):
    live = await self.accept("live")
    await self.dispatcher.read()
    await asyncio.wait_for(self.sampler.cancelled.wait(), timeout=2)
    await asyncio.gather(old_task, return_exceptions=True)
    self.assertTrue(old_task.cancelled())
    await self.dispatcher.dispatch()
    await asyncio.gather(*list(self.dispatcher.in_flight.values()))
    self.assertEqual(self.sampler.jobs, ["blocked", "live"])
    self.assertEqual(json.loads(await self.redis.lindex(future_key(live["request_id"]), -1)), SAMPLE)

  async def test_deleted_shared_job_releases_its_in_flight_slot(self):
    record, task = await self.start_blocked_send()
    result = failed("Model deleted")
    self.assertEqual(await self.store.fail_job(self.pool, "blocked", result), 1)
    await self.assert_released_for_live_job(task)
    self.assertEqual(json.loads(await self.redis.lindex(future_key(record["request_id"]), -1)), result)

  async def test_result_from_another_publisher_stops_the_duplicate_local_send(self):
    record, task = await self.start_blocked_send()
    [pending] = await self.store.pending(self.pool)
    self.assertTrue(await SamplingStore(self.redis).set_result(pending, SAMPLE))
    await self.assert_released_for_live_job(task)
    self.assertEqual(await self.redis.llen(future_key(record["request_id"])), 1)

  async def test_answering_another_job_does_not_cancel_a_pending_send(self):
    record, task = await self.start_blocked_send()
    await self.accept("other")
    self.assertEqual(await self.store.fail_job(self.pool, "other", failed("Other model deleted")), 1)
    await self.dispatcher.read()
    self.assertEqual(task.cancelling(), 0)
    self.assertFalse(self.sampler.cancelled.is_set())
    self.sampler.release.set()
    await task
    self.assertEqual(self.sampler.jobs, ["blocked"])
    self.assertEqual(json.loads(await self.redis.lindex(future_key(record["request_id"]), -1)), SAMPLE)

  async def test_locally_failed_revision_releases_its_in_flight_slot(self):
    with tempfile.TemporaryDirectory() as directory:
      metadata = Path(directory, "metadata.json")
      metadata.write_text('{"format":"full"}')
      record, task = await self.start_blocked_send(directory)
      metadata.unlink()
      await self.dispatcher.dispatch()
      await self.assert_released_for_live_job(task)
      result = json.loads(await self.redis.lindex(future_key(record["request_id"]), -1))
      self.assertEqual(result["type"], "RequestFailedResponse")
      self.assertIn("no longer exist", result["error_message"])

  async def test_normal_self_completion_does_not_cancel_its_own_send(self):
    record = await self.accept("live")
    await self.dispatcher.dispatch()
    task = self.dispatcher.in_flight[record["request_id"]]
    await task
    self.assertFalse(task.cancelled())
    self.assertEqual(task.cancelling(), 0)
    self.assertEqual(await self.store.pending(self.pool), [])
    self.assertEqual(self.dispatcher.records, {})
    self.assertEqual(json.loads(await self.redis.lindex(future_key(record["request_id"]), -1)), SAMPLE)

  async def test_observer_cancellation_after_publication_keeps_result_and_cleanup(self):
    record = await self.accept("live")
    committed, release = asyncio.Event(), asyncio.Event()
    original = self.store.set_result

    async def publish_then_wait(*args, **kwargs):
      result = await original(*args, **kwargs)
      committed.set()
      await release.wait()
      return result

    with patch.object(self.store, "set_result", side_effect=publish_then_wait):
      await self.dispatcher.dispatch()
      task = self.dispatcher.in_flight[record["request_id"]]
      try:
        await asyncio.wait_for(committed.wait(), timeout=2)
        await self.dispatcher.read()
        await asyncio.wait_for(asyncio.gather(task, return_exceptions=True), timeout=2)
        self.assertTrue(task.cancelled())
      finally:
        release.set()
    self.assertEqual(self.dispatcher.records, {})
    self.assertEqual(self.dispatcher.in_flight, {})
    self.assertEqual(await self.store.pending(self.pool), [])
    self.assertEqual(await self.redis.llen(future_key(record["request_id"])), 1)
    self.assertEqual(json.loads(await self.redis.lindex(future_key(record["request_id"]), -1)), SAMPLE)
