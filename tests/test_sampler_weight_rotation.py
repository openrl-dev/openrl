import asyncio
import json
import os
import tempfile
import time
import unittest
from unittest.mock import patch

from server import checkpoints
from server import training_requests_processor as trp
from server.lora_snapshots import lora_sampler_names_key, snapshot_name, snapshot_root
from server.model_metadata import TrainingModelMetadata, persist_model_metadata
from server.sampling_store import SamplingStore
from server.store import InMemoryStateStore, InMemoryStore, RedisStore
from tests.redis_server import RedisTestCase
from tests.test_fft_batch_failure import SlicerStub
from training import commands


class RecordingWorker(trp.FFTTrainingWorker):
  def __init__(self):
    super().__init__()
    self.saves = []

  def save_state(self, model_id, state_path, include_optimizer=False, kind="state"):
    os.makedirs(state_path, exist_ok=True)
    os.utime(state_path, (len(self.saves), len(self.saves)))
    self.saves.append(os.path.basename(state_path))
    return {"path": state_path}


class RecordingLoraWorker(trp.LoraTrainingWorker):
  """A save_for_sampler that, like the real LoraTrainingWorker, announces no
  checkpoint path of its own: the sampler hot-loads straight from the frozen
  adapter directory freeze_adapter() produces."""

  def __init__(self):
    self.base_model_name = "base-model"
    self.last_save_metrics = {}

  def save_for_sampler(self, model_id, alias, ref):
    peft_dir = os.path.join(os.environ["OPEN_RL_TMP_DIR"], "peft", model_id, model_id)
    os.makedirs(peft_dir, exist_ok=True)
    with open(os.path.join(peft_dir, "adapter_config.json"), "w") as f:
      json.dump({"base_model_name_or_path": "placeholder", "r": 8}, f)
    with open(os.path.join(peft_dir, "adapter_model.safetensors"), "wb") as f:
      f.write(b"w")
    return None


class SamplerWeightRotationTest(unittest.TestCase):
  def test_only_the_newest_versions_stay_on_the_volume(self) -> None:
    with (
      tempfile.TemporaryDirectory() as tmp,
      patch.dict(os.environ, {"REDIS_URL": "redis://test", "OPEN_RL_TMP_DIR": tmp}),
      patch.object(trp, "SAMPLER_VERSIONS_KEPT", 3),
    ):
      worker = RecordingWorker()
      proc = trp.TrainingRequestsProcessor(InMemoryStore(), worker, "run-a", time_slicer=SlicerStub())
      proc.state = InMemoryStateStore()
      versions = os.path.join(tmp, "sampler_full", "run-a", "sampler_weights")
      for step in range(1, 6):
        command = commands.SaveWeightsForSampler(request_id=f"r{step}", model_id="run-a", path=f"tinker://run-a/sampler_weights/sampler-{step}")
        asyncio.run(proc.dispatch_operation(command))
        time.sleep(0.01)
      self.assertEqual(worker.saves, [f"sampler-{s}" for s in range(1, 6)])
      self.assertEqual(sorted(os.listdir(versions)), ["sampler-3", "sampler-4", "sampler-5"])
      listed = asyncio.run(checkpoints.list_checkpoints_for_model(proc.state, "run-a"))
      self.assertEqual({c.checkpoint_id for c in listed}, {"sampler_weights/sampler-3", "sampler_weights/sampler-4", "sampler_weights/sampler-5"})


class SinglesProcessLoraSamplerSaveTest(unittest.TestCase):
  def test_a_named_lora_sampler_save_is_discoverable_without_redis(self) -> None:
    """The in-process trainer has no Redis, so self.sampling is None (#291): a named
    LoRA save must still freeze the adapter and record the ref for later discovery."""
    with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"REDIS_URL": "redis://test", "OPEN_RL_TMP_DIR": tmp}, clear=True):
      state = InMemoryStateStore()
      proc = trp.TrainingRequestsProcessor(InMemoryStore(), RecordingLoraWorker(), "run-a", time_slicer=SlicerStub())
      proc.state = state
      ref = "tinker://run-a/sampler_weights/final"
      command = commands.SaveWeightsForSampler(request_id="r1", model_id="run-a", path=ref)

      asyncio.run(proc.dispatch_operation(command))

      self.assertIsNone(proc.sampling)
      self.assertIn(ref, asyncio.run(state.set_members(lora_sampler_names_key("run-a"))))
      self.assertTrue((snapshot_root() / snapshot_name(ref)).is_dir())

  def test_an_unnamed_lora_sampler_save_does_not_freeze_without_redis(self) -> None:
    """Unlike a named save, an unnamed (session-only) save has nothing to rotate it out
    later (drop_old_checkpoints only runs for the FFT `if checkpoint:` branch), so without
    a Redis sampling pool it must stay skipped exactly as before #291, or every ephemeral
    save leaks an adapter copy under snapshot_root() that nothing ever cleans up."""
    with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"REDIS_URL": "redis://test", "OPEN_RL_TMP_DIR": tmp}, clear=True):
      proc = trp.TrainingRequestsProcessor(InMemoryStore(), RecordingLoraWorker(), "run-a", time_slicer=SlicerStub())
      session_ref = "tinker://run-a/sampler_weights/session-7"
      command = commands.SaveWeightsForSampler(request_id="r1", model_id="run-a", sampling_session_id=session_ref)

      asyncio.run(proc.dispatch_operation(command))

      self.assertIsNone(proc.sampling)
      self.assertFalse((snapshot_root() / snapshot_name(session_ref)).exists())


class PinnedVersionTest(RedisTestCase):
  async def test_a_version_a_pending_request_names_outlives_retention(self) -> None:
    tmp = self.enterContext(tempfile.TemporaryDirectory())
    self.enterContext(patch.dict(os.environ, {"REDIS_URL": self.url, "OPEN_RL_TMP_DIR": tmp}))
    self.enterContext(patch.object(trp, "SAMPLER_VERSIONS_KEPT", 3))
    state, meta = InMemoryStateStore(), TrainingModelMetadata(base_model="base", fine_tuning_type="full")
    await persist_model_metadata(state, "run-a", meta)
    self.enterContext(patch.object(trp, "get_state_store", return_value=state))
    versions = os.path.join(tmp, "sampler_full", "run-a", "sampler_weights")
    pinned = {"request_id": "waiting", "pool": meta.pool("run-a"), "job": "run-a", "model": "base", "idempotency_key": None}
    pinned["revision"] = os.path.join(versions, "sampler-1")
    await SamplingStore(self.redis).accept(pinned)
    proc = trp.TrainingRequestsProcessor(RedisStore(self.redis), RecordingWorker(), "run-a", time_slicer=SlicerStub())
    for step in range(1, 6):
      await proc.dispatch_operation(
        commands.SaveWeightsForSampler(request_id=f"r{step}", model_id="run-a", path=f"tinker://run-a/sampler_weights/sampler-{step}")
      )
      await asyncio.sleep(0.01)
    self.assertEqual(sorted(os.listdir(versions)), ["sampler-1", "sampler-3", "sampler-4", "sampler-5"])


if __name__ == "__main__":
  unittest.main()
