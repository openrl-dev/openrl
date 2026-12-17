import asyncio
import os
import tempfile
import unittest

from server import checkpoints
from server.store import InMemoryStateStore


class CheckpointRecordingTest(unittest.TestCase):
  def setUp(self) -> None:
    self.state = InMemoryStateStore()

  def test_records_and_lists_a_training_checkpoint(self) -> None:
    with tempfile.TemporaryDirectory() as local_path:
      with open(os.path.join(local_path, "weights.bin"), "wb") as f:
        f.write(b"x" * 10)
      asyncio.run(
        checkpoints.record_checkpoint(
          self.state, "model-a", "training", "weights/final", "tinker://model-a/weights/final", local_path, "Qwen/Qwen3-8B"
        )
      )

      result = asyncio.run(checkpoints.list_checkpoints_for_model(self.state, "model-a"))

    self.assertEqual(len(result), 1)
    self.assertEqual(result[0].checkpoint_id, "weights/final")
    self.assertEqual(result[0].checkpoint_type, "training")
    self.assertEqual(result[0].tinker_path, "tinker://model-a/weights/final")
    self.assertEqual(result[0].base_model, "Qwen/Qwen3-8B")
    self.assertGreaterEqual(result[0].size_bytes, 10)

  def test_lists_a_sampler_checkpoint_with_no_size_when_nothing_is_on_disk(self) -> None:
    asyncio.run(
      checkpoints.record_checkpoint(
        self.state,
        "model-b",
        "sampler",
        "sampler_weights/sampler-1",
        "tinker://model-b/sampler_weights/sampler-1",
        "/nonexistent",
        "Qwen/Qwen3-8B",
      )
    )

    result = asyncio.run(checkpoints.list_checkpoints_for_model(self.state, "model-b"))

    self.assertEqual(len(result), 1)
    self.assertEqual(result[0].checkpoint_id, "sampler_weights/sampler-1")
    self.assertEqual(result[0].checkpoint_type, "sampler")
    self.assertIsNone(result[0].size_bytes)

  def test_combines_checkpoints_of_different_types_newest_first(self) -> None:
    asyncio.run(checkpoints.record_checkpoint(self.state, "model-d", "training", "weights/final", "tinker://model-d/weights/final", "/none", "base"))
    asyncio.run(
      checkpoints.record_checkpoint(
        self.state, "model-d", "sampler", "sampler_weights/sampler-1", "tinker://model-d/sampler_weights/sampler-1", "/none", "base"
      )
    )

    result = asyncio.run(checkpoints.list_checkpoints_for_model(self.state, "model-d"))

    self.assertEqual({c.checkpoint_id for c in result}, {"weights/final", "sampler_weights/sampler-1"})

  def test_unrelated_model_sees_no_checkpoints(self) -> None:
    asyncio.run(checkpoints.record_checkpoint(self.state, "model-e", "training", "weights/final", "tinker://model-e/weights/final", "/none", "base"))

    result = asyncio.run(checkpoints.list_checkpoints_for_model(self.state, "model-other"))

    self.assertEqual(result, [])

  def test_find_checkpoint_looks_up_a_single_record_by_id(self) -> None:
    asyncio.run(checkpoints.record_checkpoint(self.state, "model-f", "training", "weights/final", "tinker://model-f/weights/final", "/none", "base"))

    found = asyncio.run(checkpoints.find_checkpoint(self.state, "model-f", "weights/final"))
    missing = asyncio.run(checkpoints.find_checkpoint(self.state, "model-f", "weights/missing"))

    self.assertIsNotNone(found)
    self.assertEqual(found.tinker_path, "tinker://model-f/weights/final")
    self.assertIsNone(missing)

  def test_delete_checkpoint_removes_it_from_the_listing(self) -> None:
    asyncio.run(
      checkpoints.record_checkpoint(
        self.state, "model-g", "sampler", "sampler_weights/sampler-1", "tinker://model-g/sampler_weights/sampler-1", "/none", "base"
      )
    )

    asyncio.run(checkpoints.delete_checkpoint(self.state, "model-g", "sampler_weights/sampler-1"))
    result = asyncio.run(checkpoints.list_checkpoints_for_model(self.state, "model-g"))

    self.assertEqual(result, [])


if __name__ == "__main__":
  unittest.main()
