"""Discovers a training run's checkpoints across OpenRL's three on-disk layouts, for the
tinker checkpoint list / checkpoint info commands (#291)."""

import json
import os
import tarfile
import threading
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from server.lora_snapshots import lora_sampler_names_key, snapshot_name, snapshot_root
from server.store import StateStore

TMP_DIR = os.getenv("OPEN_RL_TMP_DIR", "/tmp/open-rl")

CheckpointType = Literal["training", "sampler", "external"]


class Checkpoint(BaseModel):
  """tinker.types.Checkpoint."""

  checkpoint_id: str
  checkpoint_type: CheckpointType
  time: datetime
  tinker_path: str
  size_bytes: int | None = None
  public: bool = False
  user_metadata: dict[str, str] | None = None
  expires_at: datetime | None = None
  base_model: str | None = None


def _dir_size(path: str) -> int:
  return sum(f.stat().st_size for f in Path(path).rglob("*") if f.is_file())


def _checkpoint_base_model(state_dir: str) -> str | None:
  """A checkpoint's base_model, from metadata.json (weights / FFT sampler saves) or
  adapter_config.json (LoRA sampler snapshots, which have no metadata.json)."""
  metadata_path = os.path.join(state_dir, "metadata.json")
  if os.path.exists(metadata_path):
    with open(metadata_path) as f:
      saved = json.load(f)
    return saved.get("base_model") if isinstance(saved, dict) else None
  adapter_config_path = os.path.join(state_dir, "adapter_config.json")
  if os.path.exists(adapter_config_path):
    with open(adapter_config_path) as f:
      config = json.load(f)
    return config.get("base_model_name_or_path") if isinstance(config, dict) else None
  return None


def _checkpoint_from_dir(checkpoint_type: CheckpointType, checkpoint_id: str, tinker_path: str, state_dir: str) -> Checkpoint | None:
  if not os.path.isdir(state_dir):
    return None
  base_model = _checkpoint_base_model(state_dir)
  if base_model is None:
    return None
  mtime = os.stat(state_dir).st_mtime
  return Checkpoint(
    checkpoint_id=checkpoint_id,
    checkpoint_type=checkpoint_type,
    time=datetime.fromtimestamp(mtime, tz=UTC),
    tinker_path=tinker_path,
    size_bytes=_dir_size(state_dir),
    base_model=base_model,
  )


def _training_weights_checkpoints(model_id: str) -> list[Checkpoint]:
  weights_dir = os.path.join(TMP_DIR, "checkpoints", model_id, "weights")
  if not os.path.isdir(weights_dir):
    return []
  checkpoints = []
  for name in os.listdir(weights_dir):
    cp = _checkpoint_from_dir("training", f"weights/{name}", f"tinker://{model_id}/weights/{name}", os.path.join(weights_dir, name))
    if cp is not None:
      checkpoints.append(cp)
  return checkpoints


def _fft_sampler_checkpoints(model_id: str) -> list[Checkpoint]:
  sampler_dir = os.path.join(TMP_DIR, "sampler_full", model_id, "sampler_weights")
  if not os.path.isdir(sampler_dir):
    return []
  checkpoints = []
  for name in os.listdir(sampler_dir):
    cp = _checkpoint_from_dir("sampler", f"sampler_weights/{name}", f"tinker://{model_id}/sampler_weights/{name}", os.path.join(sampler_dir, name))
    if cp is not None:
      checkpoints.append(cp)
  return checkpoints


async def _lora_sampler_checkpoints(state: StateStore, model_id: str) -> list[Checkpoint]:
  refs = await state.set_members(lora_sampler_names_key(model_id))
  checkpoints = []
  for ref in refs:
    checkpoint_id = ref[len(f"tinker://{model_id}/") :]
    state_dir = str(snapshot_root() / snapshot_name(ref))
    cp = _checkpoint_from_dir("sampler", checkpoint_id, ref, state_dir)
    if cp is not None:
      checkpoints.append(cp)
  return checkpoints


async def list_checkpoints_for_model(state: StateStore, model_id: str) -> list[Checkpoint]:
  checkpoints = _training_weights_checkpoints(model_id) + _fft_sampler_checkpoints(model_id)
  checkpoints += await _lora_sampler_checkpoints(state, model_id)
  checkpoints.sort(key=lambda c: c.time, reverse=True)
  return checkpoints


def _under(base: str, *parts: str) -> str | None:
  """os.path.join(base, *parts), or None if any part is absolute, contains a ".."
  segment, or the joined path otherwise resolves outside base. checkpoint_id's tail
  reaches here from an unauthenticated, path-typed route parameter (#291), so an
  absolute or ".."-laden segment must not be able to escape TMP_DIR."""
  for part in parts:
    if not part or part == "." or os.path.isabs(part) or ".." in part.split("/"):
      return None
  real_base = os.path.realpath(base)
  path = os.path.realpath(os.path.join(base, *parts))
  if path == real_base or os.path.commonpath([real_base, path]) != real_base:
    return None
  return os.path.join(base, *parts)


def checkpoint_dir(model_id: str, checkpoint_id: str) -> str | None:
  """A checkpoint's on-disk directory by its tinker checkpoint_id (e.g. "weights/final"
  or "sampler_weights/final"), without needing the LoRA sampler name index: the
  snapshot hash is derivable once the caller already names the exact checkpoint."""
  segment, _, name = checkpoint_id.partition("/")
  if not name:
    return None
  if segment == "weights":
    path = _under(TMP_DIR, "checkpoints", model_id, "weights", name)
    return path if path is not None and os.path.isdir(path) else None
  if segment == "sampler_weights":
    fft_dir = _under(TMP_DIR, "sampler_full", model_id, "sampler_weights", name)
    if fft_dir is not None and os.path.isdir(fft_dir):
      return fft_dir
    if _under(TMP_DIR, model_id) is None:
      return None
    lora_dir = str(snapshot_root() / snapshot_name(f"tinker://{model_id}/sampler_weights/{name}"))
    return lora_dir if os.path.isdir(lora_dir) else None
  return None


def find_checkpoint(model_id: str, checkpoint_id: str) -> Checkpoint | None:
  state_dir = checkpoint_dir(model_id, checkpoint_id)
  if state_dir is None:
    return None
  checkpoint_type: CheckpointType = "training" if checkpoint_id.startswith("weights/") else "sampler"
  return _checkpoint_from_dir(checkpoint_type, checkpoint_id, f"tinker://{model_id}/{checkpoint_id}", state_dir)


def _archive_root(state_dir: str) -> str:
  """The directory a checkpoint's archive should be tarred from.

  LoRA training-weight checkpoints come from PeftModel.save_pretrained(state_path,
  selected_adapters=[model_id]) (lora_trainer_worker.save_state): since the adapter's name
  is never PEFT's "default", PEFT writes the adapter into a state_path/<model_id>/ subfolder
  instead of state_path's root. load_from_state already knows to look there; the archive
  needs to too, so the extracted directory is a standard PEFT adapter at its root (#291 R7)
  rather than one subfolder level down. Sampler LoRA snapshots (lora_snapshots.freeze_adapter)
  already copy from that subfolder, so they're flat already and this is a no-op for them.
  FFT checkpoints have no adapter_config.json or matching subfolder, so this is also a no-op."""
  if os.path.exists(os.path.join(state_dir, "adapter_config.json")):
    return state_dir
  metadata_path = os.path.join(state_dir, "metadata.json")
  if os.path.exists(metadata_path):
    with open(metadata_path) as f:
      model_id = json.load(f).get("model_id")
    if model_id:
      nested = os.path.join(state_dir, model_id)
      if os.path.exists(os.path.join(nested, "adapter_config.json")):
        return nested
  return state_dir


def stream_checkpoint_archive(state_dir: str) -> Iterator[bytes]:
  """Tars state_dir (or, for a nested LoRA adapter, its flattened root - see
  _archive_root) as plain files only (no symlink/hardlink tar entries, regardless of how
  the files are stored on disk - LoRA snapshots are hardlinked internally), streaming
  through a pipe so a multi-GB FFT checkpoint is never held in memory at once."""
  root = _archive_root(state_dir)
  read_fd, write_fd = os.pipe()
  failure: list[BaseException] = []

  def _write() -> None:
    try:
      with os.fdopen(write_fd, "wb") as raw, tarfile.open(fileobj=raw, mode="w|") as tar:
        for path in sorted(Path(root).rglob("*")):
          if not path.is_file():
            continue
          info = tarfile.TarInfo(str(path.relative_to(root)))
          info.size = path.stat().st_size
          info.mtime = int(path.stat().st_mtime)
          info.mode = 0o644
          with open(path, "rb") as f:
            tar.addfile(info, f)
    except BrokenPipeError:
      pass
    except BaseException as exc:
      failure.append(exc)

  thread = threading.Thread(target=_write, daemon=True)
  thread.start()
  try:
    with os.fdopen(read_fd, "rb") as reader:
      while chunk := reader.read(1 << 16):
        yield chunk
  finally:
    thread.join()
  if failure:
    raise failure[0]
