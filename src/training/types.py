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
    return {"model_input": tokens, "loss_fn_inputs": loss_fn_inputs}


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
TRAINER_BACKENDS = ("pytorch", "automodel", "torchtitan")

# Precision modes supported by the vLLM sampler:
# - fp8: platform-appropriate FP8 (on TPU: vLLM-TPU online per-output-channel W8 +
#   dynamic per-token A8 linear layers with BF16 KV cache/norms/lm_head;
#   on GPU: blockwise FP8).
# - fp8_per_block, fp8_per_tensor: GPU-only FP8 quantization modes.
SamplerDtype = Literal["float32", "bfloat16", "fp8", "fp8_per_block", "fp8_per_tensor"]
SAMPLER_DTYPES: tuple[str, ...] = ("float32", "bfloat16", "fp8", "fp8_per_block", "fp8_per_tensor")
FP8_SAMPLER_DTYPES: tuple[str, ...] = ("fp8", "fp8_per_block", "fp8_per_tensor")
GPU_ONLY_FP8_SAMPLER_DTYPES: tuple[str, ...] = ("fp8_per_block", "fp8_per_tensor")

SUPPORTED_SAMPLER_DTYPES: dict[str, tuple[str, ...]] = {
  "lora": ("bfloat16",),
  "full": SAMPLER_DTYPES,
}


def check_sampler_dtype(fine_tuning_type: str, sampler_dtype: str, sampler_accel: str = "gpu") -> None:
  """Raise ValueError unless sampler_dtype is supported for this fine_tuning_type and accelerator."""
  supported = SUPPORTED_SAMPLER_DTYPES.get(fine_tuning_type, SAMPLER_DTYPES)
  if sampler_dtype not in supported:
    reason = "vLLM's LoRA kernels support fp16/bf16 only" if fine_tuning_type == "lora" else "unsupported"
    raise ValueError(
      f"openrl.sampler_dtype={sampler_dtype} is not supported for fine_tuning_type={fine_tuning_type} (supported: {', '.join(supported)}): {reason}"
    )
  if sampler_accel == "tpu" and sampler_dtype in GPU_ONLY_FP8_SAMPLER_DTYPES:
    raise ValueError(f"openrl.sampler_dtype={sampler_dtype} is GPU-only and not supported on TPU samplers; use openrl.sampler_dtype=fp8 on TPU")
