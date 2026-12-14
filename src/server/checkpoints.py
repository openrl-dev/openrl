"""Discovers a training run's checkpoints across OpenRL's three on-disk layouts, for the
tinker checkpoint list / checkpoint info commands (#291)."""

import json
import os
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
    try:
      with open(metadata_path) as f:
        saved = json.load(f)
    except (OSError, json.JSONDecodeError):
      return None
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


def find_checkpoint(model_id: str, checkpoint_id: str) -> Checkpoint | None:
  """A single checkpoint by its tinker checkpoint_id (e.g. "weights/final" or
  "sampler_weights/final"), without needing the LoRA sampler name index: the
  snapshot hash is derivable once the caller already names the exact checkpoint."""
  segment, _, name = checkpoint_id.partition("/")
  if not name:
    return None
  if segment == "weights":
    return _checkpoint_from_dir(
      "training", checkpoint_id, f"tinker://{model_id}/weights/{name}", os.path.join(TMP_DIR, "checkpoints", model_id, "weights", name)
    )
  if segment == "sampler_weights":
    tinker_path = f"tinker://{model_id}/sampler_weights/{name}"
    fft_dir = os.path.join(TMP_DIR, "sampler_full", model_id, "sampler_weights", name)
    cp = _checkpoint_from_dir("sampler", checkpoint_id, tinker_path, fft_dir)
    if cp is not None:
      return cp
    return _checkpoint_from_dir("sampler", checkpoint_id, tinker_path, str(snapshot_root() / snapshot_name(tinker_path)))
  return None
