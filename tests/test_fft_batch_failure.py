import asyncio
import contextlib
import os
import tempfile
import unittest
from unittest.mock import patch

from server.store import InMemoryStateStore, InMemoryStore
from server.training_requests_processor import TrainingRequestsProcessor


class SlicerStub:
  faulted = None

  @contextlib.asynccontextmanager
  async def acquire(self, workload):
    yield

  async def register(self, workload):
    return {"ok": True}

  async def unregister(self, workload):
    return {"ok": True}

  async def close(self):
    pass


class BrokenWorker:
  cpu_offload = True

  def wake_up(self):
    raise RuntimeError("CUDA out of memory")

  def sleep(self):
    pass


class OffloadGuardedWorker:
  """Reproduces FFTTrainingWorker's real cpu_offload guard without needing CUDA: wake_up there is a
  no-op off real hardware, which would hide a misclassified save op reaching it while offloaded."""

  cpu_offload = True

  def __init__(self):
    self._is_offloaded = True
    self.save_calls: list[str] = []
    self.last_save_metrics: dict = {}

  def wake_up(self):
    self._is_offloaded = False

  def sleep(self):
    self._is_offloaded = True

  def save_state(self, model_id, state_path, include_optimizer=False, kind="state"):
    if self.cpu_offload and not self._is_offloaded:
      raise RuntimeError("Cannot save state while worker is not offloaded (self._is_offloaded is False) when cpu_offload=True.")
    self.save_calls.append(kind)
    os.makedirs(state_path, exist_ok=True)
    return {"path": state_path}


class BatchStore(InMemoryStore):
  def __init__(self, batch):
    super().__init__()
    self.batch = batch
    self.futures = {}

  async def get_requests_for_model(self, model_id):
    batch, self.batch = self.batch, []
    return batch

  async def set_result(self, request_id, result):
    self.futures[request_id] = result


def processor(store, slicer):
  with patch.dict(os.environ, {"REDIS_URL": "redis://test"}):
    return TrainingRequestsProcessor(store, BrokenWorker(), "run-a", time_slicer=slicer)


class FFTBatchFailureTest(unittest.TestCase):
  def test_a_batch_that_fails_before_answering_fails_every_request(self) -> None:
    store = BatchStore([{"request_id": "fb-1", "op": "forward_backward"}, {"request_id": "os-1", "op": "optim_step"}])
    proc = processor(store, SlicerStub())
    with self.assertRaises(RuntimeError):
      asyncio.run(proc.run_once())
    self.assertEqual(sorted(store.futures), ["fb-1", "os-1"])
    for result in store.futures.values():
      self.assertEqual(result["type"], "RequestFailedResponse")
      self.assertIn("CUDA out of memory", result["error_message"])

  def test_a_worker_the_slicer_could_not_park_exits_without_unregistering(self) -> None:
    store = BatchStore([{"request_id": "sv-1", "op": "save_state"}])
    slicer = SlicerStub()
    proc = processor(store, slicer)
    exits = []

    async def record_exit(unregister=True):
      exits.append(unregister)

    async def handled(request):
      slicer.faulted = "checkpoint failed for workload run-a; it still holds the accelerator and must exit"
      return request["request_id"], {"type": "SaveWeightsResponse"}

    proc.handle_request = handled
    proc.exit_gracefully = record_exit
    asyncio.run(proc.run_once())
    self.assertEqual(store.futures["sv-1"]["type"], "SaveWeightsResponse")
    self.assertEqual(exits, [False])

  def test_save_weights_external_runs_offloaded_like_save_state_does(self) -> None:
    # If save_weights_external is ever dropped from handle_batch's save_ops, this request is
    # misclassified as a GPU op, which wakes the worker (clearing _is_offloaded) before running it,
    # so OffloadGuardedWorker.save_state's cpu_offload guard raises and the result below would come
    # back as a RequestFailedResponse instead.
    with tempfile.TemporaryDirectory() as tmp:
      store = BatchStore([{"request_id": "ew-1", "op": "save_weights_external", "model_id": "run-a", "path": os.path.join(tmp, "ext-1")}])
      worker = OffloadGuardedWorker()
      with patch.dict(os.environ, {"REDIS_URL": "redis://test"}):
        proc = TrainingRequestsProcessor(store, worker, "run-a", time_slicer=SlicerStub())
      proc.state = InMemoryStateStore()
      asyncio.run(proc.run_once())
      self.assertEqual(store.futures["ew-1"]["type"], "external_weights_saved", store.futures["ew-1"])
      self.assertEqual(worker.save_calls, ["external"])


if __name__ == "__main__":
  unittest.main()
