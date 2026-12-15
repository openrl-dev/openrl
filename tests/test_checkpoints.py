import asyncio
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from server import checkpoints
from server.lora_snapshots import freeze_adapter, lora_sampler_names_key
from server.store import InMemoryStateStore


class CheckpointDiscoveryTest(unittest.TestCase):
  def setUp(self) -> None:
    self.tmp_dir = self.enterContext(tempfile.TemporaryDirectory())
    self.enterContext(patch.object(checkpoints, "TMP_DIR", self.tmp_dir))
    self.enterContext(patch.dict(os.environ, {"OPEN_RL_TMP_DIR": self.tmp_dir}))
    self.state = InMemoryStateStore()

  def write_training_weights(self, model_id: str, name: str, base_model: str) -> None:
    state_dir = os.path.join(self.tmp_dir, "checkpoints", model_id, "weights", name)
    os.makedirs(state_dir, exist_ok=True)
    with open(os.path.join(state_dir, "metadata.json"), "w") as f:
      json.dump({"base_model": base_model}, f)
    with open(os.path.join(state_dir, "weights.bin"), "wb") as f:
      f.write(b"x" * 10)

  def write_fft_sampler(self, model_id: str, name: str, base_model: str) -> None:
    state_dir = os.path.join(self.tmp_dir, "sampler_full", model_id, "sampler_weights", name)
    os.makedirs(state_dir, exist_ok=True)
    with open(os.path.join(state_dir, "metadata.json"), "w") as f:
      json.dump({"base_model": base_model}, f)

  async def write_lora_sampler(self, model_id: str, name: str, base_model: str) -> None:
    live = os.path.join(self.tmp_dir, "peft", model_id, model_id)
    os.makedirs(live, exist_ok=True)
    with open(os.path.join(live, "adapter_config.json"), "w") as f:
      json.dump({"base_model_name_or_path": "placeholder", "r": 8}, f)
    with open(os.path.join(live, "adapter_model.safetensors"), "wb") as f:
      f.write(b"w")
    ref = f"tinker://{model_id}/sampler_weights/{name}"
    freeze_adapter(model_id, base_model, ref)
    await self.state.add_to_set(lora_sampler_names_key(model_id), ref)

  def test_lists_training_weights_checkpoints(self) -> None:
    self.write_training_weights("model-a", "final", "Qwen/Qwen3-8B")

    result = asyncio.run(checkpoints.list_checkpoints_for_model(self.state, "model-a"))

    self.assertEqual(len(result), 1)
    self.assertEqual(result[0].checkpoint_id, "weights/final")
    self.assertEqual(result[0].checkpoint_type, "training")
    self.assertEqual(result[0].tinker_path, "tinker://model-a/weights/final")
    self.assertEqual(result[0].base_model, "Qwen/Qwen3-8B")
    self.assertGreaterEqual(result[0].size_bytes, 10)  # weights.bin plus metadata.json

  def test_lists_fft_sampler_checkpoints(self) -> None:
    self.write_fft_sampler("model-b", "sampler-1", "Qwen/Qwen3-8B")

    result = asyncio.run(checkpoints.list_checkpoints_for_model(self.state, "model-b"))

    self.assertEqual(len(result), 1)
    self.assertEqual(result[0].checkpoint_id, "sampler_weights/sampler-1")
    self.assertEqual(result[0].checkpoint_type, "sampler")

  def test_lists_lora_sampler_checkpoints_via_the_name_index(self) -> None:
    asyncio.run(self.write_lora_sampler("model-c", "final", "Qwen/Qwen2.5-0.5B"))

    result = asyncio.run(checkpoints.list_checkpoints_for_model(self.state, "model-c"))

    self.assertEqual(len(result), 1)
    self.assertEqual(result[0].checkpoint_id, "sampler_weights/final")
    self.assertEqual(result[0].checkpoint_type, "sampler")
    self.assertEqual(result[0].base_model, "Qwen/Qwen2.5-0.5B")

  def test_combines_all_three_layouts_newest_first(self) -> None:
    self.write_training_weights("model-d", "final", "base")
    self.write_fft_sampler("model-d", "sampler-1", "base")
    asyncio.run(self.write_lora_sampler("model-d", "lora-1", "base"))

    result = asyncio.run(checkpoints.list_checkpoints_for_model(self.state, "model-d"))

    self.assertEqual({c.checkpoint_id for c in result}, {"weights/final", "sampler_weights/sampler-1", "sampler_weights/lora-1"})

  def test_unrelated_model_sees_no_checkpoints(self) -> None:
    self.write_training_weights("model-e", "final", "base")

    result = asyncio.run(checkpoints.list_checkpoints_for_model(self.state, "model-other"))

    self.assertEqual(result, [])

  def test_a_partially_written_metadata_json_is_skipped_not_fatal(self) -> None:
    # A listing can race a concurrent save that opens metadata.json in "w" mode and
    # hasn't finished json.dump yet (or left a truncated file behind after a crash).
    self.write_training_weights("model-f", "good", "base")
    state_dir = os.path.join(self.tmp_dir, "checkpoints", "model-f", "weights", "partial")
    os.makedirs(state_dir, exist_ok=True)
    with open(os.path.join(state_dir, "metadata.json"), "w") as f:
      f.write('{"base_model": "base"')  # truncated mid-write

    result = asyncio.run(checkpoints.list_checkpoints_for_model(self.state, "model-f"))

    self.assertEqual({c.checkpoint_id for c in result}, {"weights/good"})


if __name__ == "__main__":
  unittest.main()
