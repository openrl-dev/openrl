import asyncio
import io
import json
import os
import tarfile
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

  def test_checkpoint_dir_resolves_each_layout_and_rejects_unknown(self) -> None:
    self.write_training_weights("model-f", "final", "base")
    self.write_fft_sampler("model-f", "sampler-1", "base")
    asyncio.run(self.write_lora_sampler("model-f", "lora-1", "base"))

    self.assertTrue(checkpoints.checkpoint_dir("model-f", "weights/final").endswith("weights/final"))
    self.assertTrue(checkpoints.checkpoint_dir("model-f", "sampler_weights/sampler-1").endswith("sampler_weights/sampler-1"))
    self.assertIsNotNone(checkpoints.checkpoint_dir("model-f", "sampler_weights/lora-1"))
    self.assertIsNone(checkpoints.checkpoint_dir("model-f", "weights/missing"))
    self.assertIsNone(checkpoints.checkpoint_dir("model-f", "not-a-real-segment"))

  def test_checkpoint_dir_rejects_names_that_escape_the_checkpoint_directory(self) -> None:
    # checkpoint_id reaches checkpoint_dir from an unauthenticated, path-typed route
    # parameter (#291): an absolute or ".."-laden tail must not resolve outside TMP_DIR.
    os.makedirs("/tmp/open-rl-escape-target", exist_ok=True)

    self.assertIsNone(checkpoints.checkpoint_dir("model-f", "weights//tmp/open-rl-escape-target"))
    self.assertIsNone(checkpoints.checkpoint_dir("model-f", "weights/../../escape"))
    self.assertIsNone(checkpoints.checkpoint_dir("../escape", "weights/final"))
    self.assertIsNone(checkpoints.checkpoint_dir("model-f", "sampler_weights//tmp/open-rl-escape-target"))


class StreamCheckpointArchiveTest(unittest.TestCase):
  def test_tar_contains_only_plain_files_no_symlinks_or_hardlinks(self) -> None:
    with tempfile.TemporaryDirectory() as state_dir:
      os.makedirs(os.path.join(state_dir, "nested"))
      with open(os.path.join(state_dir, "metadata.json"), "w") as f:
        f.write('{"base_model": "base"}')
      with open(os.path.join(state_dir, "nested", "weights.bin"), "wb") as f:
        f.write(b"x" * 50000)
      # A hardlinked file, the way LoRA snapshots are stored on disk - the tar
      # entries must still come out as plain files, not tar hardlink records.
      os.link(os.path.join(state_dir, "metadata.json"), os.path.join(state_dir, "metadata-link.json"))

      archive = b"".join(checkpoints.stream_checkpoint_archive(state_dir))

      with tarfile.open(fileobj=io.BytesIO(archive), mode="r") as tar:
        members = {m.name: m for m in tar.getmembers()}
        self.assertEqual(set(members), {"metadata.json", "metadata-link.json", "nested/weights.bin"})
        for member in members.values():
          self.assertTrue(member.isfile())
          self.assertFalse(member.issym() or member.islnk())
        self.assertEqual(tar.extractfile("nested/weights.bin").read(), b"x" * 50000)

  def test_flattens_a_nested_lora_training_checkpoint_to_the_adapter_root(self) -> None:
    # lora_trainer_worker.save_state's on-disk shape: PEFT nests a non-"default"
    # adapter name under its own subfolder instead of state_path's root (#291 R7).
    with tempfile.TemporaryDirectory() as state_dir:
      with open(os.path.join(state_dir, "metadata.json"), "w") as f:
        json.dump({"model_id": "run-a", "base_model": "base"}, f)
      adapter_dir = os.path.join(state_dir, "run-a")
      os.makedirs(adapter_dir)
      with open(os.path.join(adapter_dir, "adapter_config.json"), "w") as f:
        f.write('{"base_model_name_or_path": "base", "r": 8}')
      with open(os.path.join(adapter_dir, "adapter_model.safetensors"), "wb") as f:
        f.write(b"w")

      archive = b"".join(checkpoints.stream_checkpoint_archive(state_dir))

      with tarfile.open(fileobj=io.BytesIO(archive), mode="r") as tar:
        self.assertEqual(set(tar.getnames()), {"adapter_config.json", "adapter_model.safetensors"})

  def test_leaves_an_already_flat_lora_sampler_snapshot_unchanged(self) -> None:
    with tempfile.TemporaryDirectory() as state_dir:
      with open(os.path.join(state_dir, "adapter_config.json"), "w") as f:
        f.write('{"base_model_name_or_path": "base", "r": 8}')
      with open(os.path.join(state_dir, "adapter_model.safetensors"), "wb") as f:
        f.write(b"w")

      archive = b"".join(checkpoints.stream_checkpoint_archive(state_dir))

      with tarfile.open(fileobj=io.BytesIO(archive), mode="r") as tar:
        self.assertEqual(set(tar.getnames()), {"adapter_config.json", "adapter_model.safetensors"})

  def test_leaves_an_fft_checkpoint_unchanged(self) -> None:
    with tempfile.TemporaryDirectory() as state_dir:
      with open(os.path.join(state_dir, "metadata.json"), "w") as f:
        json.dump({"model_id": "run-b", "base_model": "base"}, f)
      with open(os.path.join(state_dir, "config.json"), "w") as f:
        f.write("{}")

      archive = b"".join(checkpoints.stream_checkpoint_archive(state_dir))

      with tarfile.open(fileobj=io.BytesIO(archive), mode="r") as tar:
        self.assertEqual(set(tar.getnames()), {"metadata.json", "config.json"})

  def test_a_writer_failure_raises_instead_of_yielding_a_truncated_archive(self) -> None:
    with tempfile.TemporaryDirectory() as state_dir:
      with open(os.path.join(state_dir, "metadata.json"), "w") as f:
        f.write('{"base_model": "base"}')

      with patch("tarfile.open", side_effect=OSError("disk gone")), self.assertRaises(OSError):
        b"".join(checkpoints.stream_checkpoint_archive(state_dir))


if __name__ == "__main__":
  unittest.main()
