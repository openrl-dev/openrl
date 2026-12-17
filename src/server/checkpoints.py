"""Checkpoint metadata, recorded in StateStore at save time so the tinker checkpoint list /
checkpoint info commands (#291) never scan disk: a save is the only moment a size is cheap
to measure, and StateStore has no notion of file sizes of its own."""

import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from server.store import StateStore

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


def _checkpoint_key(model_id: str, checkpoint_id: str) -> str:
  return f"open_rl:checkpoint:{model_id}:{checkpoint_id}"


def _checkpoint_prefix(model_id: str) -> str:
  return f"open_rl:checkpoint:{model_id}:"


async def record_checkpoint(
  state: StateStore,
  model_id: str,
  checkpoint_type: CheckpointType,
  checkpoint_id: str,
  tinker_path: str,
  local_path: str,
  base_model: str | None,
) -> Checkpoint:
  """Record a just-saved checkpoint's metadata, superseding any earlier record under
  the same checkpoint_id (a sampler save reusing a name writes the same identity)."""
  checkpoint = Checkpoint(
    checkpoint_id=checkpoint_id,
    checkpoint_type=checkpoint_type,
    time=datetime.now(UTC),
    tinker_path=tinker_path,
    size_bytes=_dir_size(local_path) if os.path.isdir(local_path) else None,
    base_model=base_model,
  )
  await state.set_value(_checkpoint_key(model_id, checkpoint_id), checkpoint.model_dump_json())
  return checkpoint


async def delete_checkpoint(state: StateStore, model_id: str, checkpoint_id: str) -> None:
  await state.delete_values(_checkpoint_key(model_id, checkpoint_id))


async def list_checkpoints_for_model(state: StateStore, model_id: str) -> list[Checkpoint]:
  values = await state.scan_values(_checkpoint_prefix(model_id))
  checkpoints = [Checkpoint.model_validate_json(value) for value in values.values()]
  checkpoints.sort(key=lambda c: c.time, reverse=True)
  return checkpoints


async def find_checkpoint(state: StateStore, model_id: str, checkpoint_id: str) -> Checkpoint | None:
  value = await state.get_value(_checkpoint_key(model_id, checkpoint_id))
  return Checkpoint.model_validate_json(value) if value is not None else None
