import hashlib
import json
import os
import re
from dataclasses import dataclass
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field

from server.accelerators import Accelerator
from server.store import StateStore
from training.types import TRAINER_BACKENDS, Dtype, FFTConfig, FineTuningType, LoraConfig, SamplerDtype

K8S_NAME = re.compile(r"[a-z0-9]([-a-z0-9]{0,61}[a-z0-9])?")

SPARSE_DELTA_VERSION = 2


@dataclass
class WeightSyncConfig:
  """How the trainer publishes weights each step: sparse deltas or full checkpoints.
  The sampler reads the file format and applies either."""

  strategy: str = "delta"

  @classmethod
  def from_env(cls, env: Any = None) -> "WeightSyncConfig":
    """Reconstruct WeightSyncConfig dataclass from environment variables inside a worker process."""
    get_val = (env.get if hasattr(env, "get") else None) or os.getenv

    strategy = (get_val("OPEN_RL_WEIGHT_SYNC_STRATEGY") or "delta").lower()
    if strategy not in ("delta", "full"):
      strategy = "delta"
    return cls(strategy=strategy)


class TrainingModelMetadata(BaseModel):
  # Preserve fields written by other server versions when updating a record.
  model_config = ConfigDict(extra="allow")

  base_model: str
  created_at: float = 0.0
  fine_tuning_type: FineTuningType = "lora"
  weight_sync_config: WeightSyncConfig = Field(default_factory=WeightSyncConfig)
  full_config: FFTConfig = Field(default_factory=FFTConfig)
  lora_config: LoraConfig = Field(default_factory=LoraConfig)
  sampler_replicas: int = 1
  exclusive: bool = False
  trainer_backend: str = "pytorch"
  # Set once when the model is created. Records from before these fields ran on GPU.
  trainer_accel_prefs: Accelerator = "gpu"
  sampler_accel_prefs: Accelerator = "gpu"
  # Records from before the rename hold it as trainer_gpus.
  trainer_device_count: int = Field(default=1, validation_alias=AliasChoices("trainer_device_count", "trainer_gpus"))
  # Devices one sampler spreads the model over with tensor parallelism.
  sampler_device_count: int = 1
  trainer_cp: int = 1
  sampler_dtype: SamplerDtype | None = None
  master_dtype: Dtype | None = None
  recipe: Literal["rl", "sft"] | None = None
  client_log_id: str | None = None
  # Which of the base model's shared LoRA runtimes serves this job. The API
  # server fills runtimes up to OPEN_RL_LORA_JOBS_PER_RUNTIME jobs each.
  runtime_slot: int = 0
  status: str = "active"
  updated_at: float = 0.0
  completed_at: float | None = None
  # Sessions that created, restored or sampled this model, in order. The model
  # view reads them to say whether the model's own session is still live; a
  # shared runtime's other sessions do not count.
  session_ids: list[str] = Field(default_factory=list)

  def is_exclusive(self) -> bool:
    """Whether this job owns dedicated devices, explicitly or because it spans multiple devices."""
    return self.exclusive or self.trainer_device_count > 1 or self.sampler_device_count > 1

  def shares_gpu(self) -> bool:
    """Whether other workers may time-slice this job's GPUs. An FFT worker
    suspends between turns. A LoRA worker cannot, so its GPUs are never shared.
    A multi-device trainer or sampler cannot park either."""
    return self.fine_tuning_type != "lora" and not self.is_exclusive()

  def shares_runtime(self) -> bool:
    """Whether this job's workers may serve other jobs too. A LoRA worker serves
    many jobs, one adapter each. An FFT worker serves one job. A multi-device
    trainer or sampler is sized for its job, so it serves only that job."""
    return self.fine_tuning_type == "lora" and not self.is_exclusive()

  def trainer_shards(self) -> int:
    """How many devices split the trainer's weights, gradients and optimizer state. The torchtitan trainer shards
    them over all its chips; any other trainer holds a whole replica on each device."""
    return self.trainer_device_count if self.trainer_backend == "torchtitan" else 1

  def accelerator_for(self, role: str) -> Accelerator:
    """The accelerator a role's workers run on."""
    return self.trainer_accel_prefs if role == "trainer" else self.sampler_accel_prefs

  def trainer_image(self) -> str | None:
    """The image trainer_backend names, when it is an image and not a trainer."""
    return None if self.trainer_backend in TRAINER_BACKENDS else self.trainer_backend

  def runtime(self, model_id: str) -> str:
    """The id of the workers that serve this job. LoRA jobs share workers only
    with jobs on the same trainer backend and the same accelerators. A sampling
    session on a bare base-model name that does not share is kept apart from the
    base model's shared runtime."""
    if not self.shares_runtime():
      return f"base-{model_id}" if model_id == self.base_model else model_id
    return self.shared_runtime(self.runtime_slot)

  def shared_runtime(self, slot: int) -> str:
    """The id of one of the shared LoRA runtimes for this job's base model and
    trainer backend. Slot 0 keeps the plain id."""
    # A TPU runtime is its own; GPU keeps the bare id. When only one role runs on
    # TPU the id names it, so jobs share only workers on the same hardware.
    on_tpu = [role for role in ("trainer", "sampler") if self.accelerator_for(role) == "tpu"]
    accel = "" if not on_tpu else "tpu-" if len(on_tpu) == 2 else f"tpu-{on_tpu[0]}-"
    if self.trainer_backend == "pytorch":
      shared = f"{accel}{self.base_model}"
    elif image := self.trainer_image():
      # An image ref is not label safe, so a hash of it keeps images apart.
      shared = f"{accel}image-{hashlib.sha256(image.encode()).hexdigest()[:10]}-{self.base_model}"
    else:
      shared = f"{accel}{self.trainer_backend}-{self.base_model}"
    return shared if slot == 0 else f"{shared}#slot{slot}"

  def pool(self, model_id: str) -> str:
    """The sampling pool that serves this job's runtime. Base model names are not
    valid Kubernetes names, so those runtimes get a slug and a hash."""
    return pool_name(self.runtime(model_id))


def pool_name(runtime: str) -> str:
  """The sampling pool that serves a runtime."""
  return runtime_name(runtime, "sampler-")


def runtime_name(runtime: str, prefix: str = "") -> str:
  """A Kubernetes name for a runtime. A runtime that is not already a valid name
  keeps a hash of itself, so two runtimes never share workers or a pool."""
  if K8S_NAME.fullmatch(name := f"{prefix}{runtime}"):
    return name
  digest = hashlib.sha256(runtime.encode()).hexdigest()[:8]
  slug = re.sub(r"[^a-z0-9]+", "-", runtime.lower()).strip("-")[: 62 - len(prefix) - len(digest)].rstrip("-")
  return f"{prefix}{slug}-{digest}" if slug else f"{prefix}{digest}"


def decode_model_metadata(raw: str | None) -> TrainingModelMetadata | None:
  if raw is None:
    return None
  data = json.loads(raw)
  if not isinstance(data, dict):
    raise ValueError("Model metadata must be a JSON object")
  # Older restores used a placeholder kind and could omit the base model.
  # Normalize that persisted format here; new creates resolve the checkpoint.
  if data.get("fine_tuning_type") == "restored":
    data["fine_tuning_type"] = "lora"
    data["base_model"] = data.get("base_model") or ""
  for key in ("full_config", "lora_config", "weight_sync_config"):
    if data.get(key) is None:
      data[key] = {}
  return TrainingModelMetadata.model_validate(data)


MODEL_META_PREFIX = "open_rl:model_meta:"


async def get_model_metadata(state: StateStore, model_id: str) -> TrainingModelMetadata | None:
  return decode_model_metadata(await state.get_value(f"{MODEL_META_PREFIX}{model_id}"))


async def list_model_metadata(state: StateStore) -> dict[str, TrainingModelMetadata]:
  """Every persisted model (training run), keyed by model_id. A record that fails to
  decode is skipped rather than failing the whole listing."""
  raw = await state.scan_values(MODEL_META_PREFIX)
  result: dict[str, TrainingModelMetadata] = {}
  for key, value in raw.items():
    model_id = key[len(MODEL_META_PREFIX) :]
    try:
      if (meta := decode_model_metadata(value)) is not None:
        result[model_id] = meta
    except (ValueError, TypeError):
      continue
  return result


async def persist_model_metadata(state: StateStore, model_id: str, metadata: TrainingModelMetadata) -> None:
  await state.set_value(f"{MODEL_META_PREFIX}{model_id}", metadata.model_dump_json())
