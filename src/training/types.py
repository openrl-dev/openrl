"""Wire types shared by the API server, the request queue and the trainer workers.

Nothing here imports torch, so the API server can build and validate commands
without loading a training stack.
"""

from typing import Any, Literal

from pydantic import BaseModel, model_validator


class TensorData(BaseModel):
  data: list[int] | list[float]
  shape: list[int] | None = None


class Datum(BaseModel):
  """One training example: input tokens and the per-position loss inputs."""

  model_input: list[int]
  loss_fn_inputs: dict[str, TensorData]
  loss_fn_input_spans: list[dict[str, Any]] | None = None
  topk_sequence_id: str | None = None
  topk_offset: int = 0

  @model_validator(mode="before")
  @classmethod
  def flatten_wire_format(cls, raw: Any) -> Any:
    """Accept the Tinker wire datum, whose model_input is a list of token chunks
    and whose loss_fn_inputs may be bare 1D/2D lists or dicts with shape."""
    if not isinstance(raw, dict):
      return raw
    if isinstance(raw.get("model_input"), dict):
      tokens: list[int] = []
      for chunk in raw["model_input"].get("chunks", []):
        tokens.extend(chunk.get("tokens", []))
    else:
      tokens = raw.get("model_input")
    raw_inputs = raw.get("loss_fn_inputs")
    if not isinstance(raw_inputs, dict):
      return raw
    loss_fn_inputs: dict[str, Any] = {}
    for key, value in raw_inputs.items():
      if isinstance(value, TensorData):
        loss_fn_inputs[key] = value
      elif isinstance(value, dict) and "data" in value:
        data = value["data"]
        shape = value.get("shape")
        if isinstance(data, list) and data and isinstance(data[0], list):
          width = len(data[0])
          if any(not isinstance(row, list) or len(row) != width for row in data):
            raise ValueError(f"loss_fn_inputs[{key!r}] nested rows must all have equal width {width}")
          shape = shape or [len(data), width]
          data = [item for row in data for item in row]
        loss_fn_inputs[key] = {"data": data, "shape": shape} if shape is not None else {"data": data}
      elif isinstance(value, list) and value and isinstance(value[0], list):
        width = len(value[0])
        if any(not isinstance(row, list) or len(row) != width for row in value):
          raise ValueError(f"loss_fn_inputs[{key!r}] nested rows must all have equal width {width}")
        loss_fn_inputs[key] = {"data": [item for row in value for item in row], "shape": [len(value), width]}
      elif isinstance(value, list):
        loss_fn_inputs[key] = {"data": value}
      else:
        loss_fn_inputs[key] = value
    out: dict[str, Any] = {"model_input": tokens, "loss_fn_inputs": loss_fn_inputs}
    if "loss_fn_input_spans" in raw:
      out["loss_fn_input_spans"] = raw["loss_fn_input_spans"]
    if "topk_sequence_id" in raw:
      out["topk_sequence_id"] = raw["topk_sequence_id"]
    if "topk_offset" in raw:
      out["topk_offset"] = raw["topk_offset"]
    return out


class LoraConfig(BaseModel):
  rank: int = 16
  seed: int | None = None
  lora_alpha: int = 16
  lora_dropout: float = 0.05
  train_attn: bool = True
  train_mlp: bool = True
  train_unembed: bool = False


class FFTConfig(BaseModel):
  seed: int | None = None
  cpu_offload: bool = True
  weight_sync_strategy: str | None = None


FineTuningType = Literal["lora", "full"]
# Trainers by name. Any other trainer_backend is an image.
TRAINER_BACKENDS = ("pytorch", "automodel")
