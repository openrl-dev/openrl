"""vLLM weight-transfer plugin: apply sparse patches or a full checkpoint from disk while generation is paused."""

import json
import logging
import math
import os
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load_file
from vllm.distributed.weight_transfer.base import WeightTransferEngine, WeightTransferInitInfo, WeightTransferUpdateInfo
from vllm.distributed.weight_transfer.factory import WeightTransferEngineFactory
from vllm.model_executor.model_loader.checkpoint_weight_patch import CheckpointWeightPatch, load_checkpoint_weight_patches
from vllm.model_executor.model_loader.reload import finalize_layerwise_reload, initialize_layerwise_reload
from vllm.model_executor.model_loader.weight_utils import safetensors_weights_iterator

from server.model_metadata import SPARSE_DELTA_VERSION
from server.tpu_weights import check_flipped_again, check_fp8_requantized, clear_flipped, flipped_modules, fp8_modules, remember_flipped
from server.vllm_options import on_tpu_platform
from training.prefetch import checkpoint_files

logger = logging.getLogger(__name__)

DTYPE_NAMES = {torch.float32: "float32", torch.bfloat16: "bfloat16", torch.float16: "float16"}
FP8_DTYPES = tuple(
  dtype for name in ("float8_e4m3fn", "float8_e4m3fnuz", "float8_e5m2", "float8_e5m2fnuz") if (dtype := getattr(torch, name, None)) is not None
)
_FP8_LM_HEAD_PATCHED = False


def read_weight_metadata(path: Path) -> dict:
  metadata_path = path / "metadata.json"
  if path.is_dir() and metadata_path.exists():
    with metadata_path.open() as stream:
      metadata = json.load(stream)
    if not isinstance(metadata, dict):
      raise ValueError("Weight metadata must be an object")
    return metadata
  return {}


def check_weight_dtype(metadata: dict, engine_dtype: torch.dtype) -> None:
  """Validate checkpoint metadata dtype and log when cross-precision casting applies."""
  saved = metadata.get("dtype")
  if saved is None:
    return
  if saved not in ("float32", "bfloat16"):
    raise ValueError(f"Unsupported checkpoint dtype {saved!r}; expected float32 or bfloat16")
  running = DTYPE_NAMES.get(engine_dtype, str(engine_dtype))
  if saved != running:
    logger.info("Cross-precision weight transfer: loading weights saved in %s into sampler running in %s", saved, running)


def _quantize_lm_head_weight(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, int, int]:
  """Per-tensor symmetric W8 quantization of ``lm_head.weight`` padded to 16-alignment for CUTLASS."""
  from vllm import _custom_ops as ops

  with torch.inference_mode(False), torch.no_grad():
    w_normal = weight.detach().clone()
    orig_n, orig_k = w_normal.shape
    pad_n = (16 - orig_n % 16) % 16
    pad_k = (16 - orig_k % 16) % 16
    padded = torch.nn.functional.pad(w_normal, (0, pad_k, 0, pad_n)) if (pad_k or pad_n) else w_normal.contiguous()
    qweight, w_scale = ops.scaled_fp8_quant(padded, scale=None)
    return qweight.detach().clone(), w_scale.detach().clone(), orig_n, pad_k


def refresh_fp8_lm_head_caches(model: torch.nn.Module) -> None:
  """Re-quantize any cached FP8 ``lm_head`` tensors in-place so captured CUDA graphs see updated weights."""
  with torch.inference_mode(False), torch.no_grad():
    for module in model.modules():
      cache = getattr(module, "_openrl_fp8_head_cache", None)
      if cache is not None:
        cached_qw, cached_ws, _, _ = cache
        new_qw, new_ws, _, _ = _quantize_lm_head_weight(module.weight)
        cached_qw.copy_(new_qw)
        cached_ws.copy_(new_ws)


def install_fp8_lm_head_hook() -> None:
  """Enable optional W8A8 per-tensor FP8 projection on ``LogitsProcessor._apply_head`` when ``OPEN_RL_FP8_LM_HEAD=1``."""
  global _FP8_LM_HEAD_PATCHED
  if _FP8_LM_HEAD_PATCHED or os.getenv("OPEN_RL_FP8_LM_HEAD") != "1":
    return
  if on_tpu_platform() or not torch.cuda.is_available():
    logger.info("Skipping W8A8 FP8 lm_head hook: CUDA is unavailable or running on TPU")
    return

  from vllm import _custom_ops as ops
  from vllm.model_executor.layers.logits_processor import LogitsProcessor

  orig_apply_head = LogitsProcessor._apply_head

  def _fp8_apply_head(self, lm_head, hidden_states: torch.Tensor, embedding_bias: torch.Tensor | None) -> torch.Tensor:
    if not hidden_states.is_cuda or hidden_states.dtype not in (torch.bfloat16, torch.float16):
      return orig_apply_head(self, lm_head, hidden_states, embedding_bias)
    cache = getattr(lm_head, "_openrl_fp8_head_cache", None)
    if cache is None:
      qw, ws, orig_n, pad_k = _quantize_lm_head_weight(lm_head.weight)
      lm_head._openrl_fp8_head_cache = (qw, ws, orig_n, pad_k)
      logger.info("Initialized W8A8 FP8 lm_head (%d x %d)", orig_n, lm_head.weight.shape[1])
    else:
      qw, ws, orig_n, pad_k = cache

    flat = hidden_states.reshape(-1, hidden_states.shape[-1])
    if pad_k > 0:
      flat = torch.nn.functional.pad(flat, (0, pad_k))
    x_q, x_s = ops.scaled_fp8_quant(flat.contiguous(), scale=None)
    bias = embedding_bias
    if bias is not None and qw.shape[0] > orig_n:
      bias = torch.nn.functional.pad(bias, (0, qw.shape[0] - orig_n))
    logits = ops.cutlass_scaled_mm(
      x_q,
      qw.t(),
      out_dtype=hidden_states.dtype,
      scale_a=x_s,
      scale_b=ws,
      bias=bias,
    )
    if qw.shape[0] > orig_n:
      logits = logits[..., :orig_n].contiguous()
    return logits.reshape(*hidden_states.shape[:-1], orig_n)

  LogitsProcessor._apply_head = _fp8_apply_head  # type: ignore[method-assign]
  _FP8_LM_HEAD_PATCHED = True
  logger.info("Installed optional W8A8 FP8 LogitsProcessor._apply_head hook")


def _has_fp8_weights(model: torch.nn.Module, model_config: object | None = None) -> bool:
  """Whether the loaded model uses quantized/FP8 weights that require CPU-shadow reload for sparse deltas."""
  if getattr(model_config, "quantization", None):
    return True
  for param in model.parameters():
    if param.dtype in FP8_DTYPES:
      return True
  return any(getattr(m, "_openrl_fp8_head_cache", None) is not None for m in model.modules())


def read_sparse_patches(path: Path, metadata: dict, device: torch.device | str = "cpu") -> list[CheckpointWeightPatch]:
  """Read and validate a whole sparse delta before any model writes; reject old fused coordinates.

  Only indices and values move to the device. Staging on CPU would make the
  native loader copy full checkpoint tensors over PCIe, losing the sparse savings.
  """
  if metadata.get("format_version") != SPARSE_DELTA_VERSION:
    raise ValueError("Sparse weights require format_version=2 (native checkpoint coordinates); regenerate legacy deltas with the upgraded trainer.")
  names = metadata.get("layer_names")
  shapes = metadata.get("layer_shapes")
  if not isinstance(names, list) or not isinstance(shapes, list) or len(names) != len(shapes):
    raise ValueError("Sparse layer_names and layer_shapes must be matching lists")
  if any(not isinstance(name, str) or not name for name in names) or len(set(names)) != len(names):
    raise ValueError("Sparse layer_names must be unique non-empty strings")
  tensors = load_file(str(path / "delta.safetensors"), device="cpu")
  expected = {f"{i}.{kind}" for i in range(len(names)) for kind in ("indices", "values")}
  if set(tensors) != expected:
    raise ValueError("Sparse tensor keys do not match the declared layers")
  patches = []
  for i, (name, shape) in enumerate(zip(names, shapes, strict=True)):
    if not isinstance(shape, list) or any(type(dim) is not int or dim < 0 for dim in shape):
      raise ValueError(f"Invalid checkpoint shape for {name}")
    numel = math.prod(shape)
    indices, values = tensors[f"{i}.indices"], tensors[f"{i}.values"]
    if indices.ndim != 1 or indices.dtype not in (torch.int32, torch.int64):
      raise ValueError(f"Sparse indices must be a 1D integer tensor: {name}")
    if indices.numel() > 1 and torch.any(indices[1:] <= indices[:-1]).item():
      raise ValueError(f"Sparse indices must be strictly increasing: {name}")
    if values.ndim != 1 or not values.is_floating_point() or indices.numel() != values.numel():
      raise ValueError(f"Sparse values must be a matching 1D floating tensor: {name}")
    if indices.numel():
      if int(indices[0].item()) < 0 or int(indices[-1].item()) >= numel:
        raise ValueError(f"Sparse indices out of range [0, {numel}) for {name}")
      if torch.isnan(values).any().item():
        raise ValueError(f"Sparse values cannot contain NaN for {name}")
      patches.append(CheckpointWeightPatch(name, tuple(shape), values.dtype, values.to(device), indices.to(device)))
  return patches


@dataclass
class DeltaSnapshotUpdateInfo(WeightTransferUpdateInfo):
  target_weights_path: str


class DeltaSnapshotWeightTransferEngine(WeightTransferEngine):
  """Pull checkpoint files while the sampler has generation paused.

  The registry name stays delta_snapshot for deployment compatibility. The
  sampler process tracks the loaded version and refuses to serve after a failure.
  """

  init_info_cls = WeightTransferInitInfo
  update_info_cls = DeltaSnapshotUpdateInfo
  supports_draft_weight_update = False
  _cpu_shadow: dict[str, torch.Tensor] | None = None

  def __init__(self, *args, **kwargs) -> None:
    super().__init__(*args, **kwargs)
    self._tpu_flipped_modules: list[torch.nn.Module] = flipped_modules(self.model)
    self._tpu_fp8_modules: list[torch.nn.Module] = fp8_modules(self.model)

  def init_transfer_engine(self, init_info: WeightTransferInitInfo) -> None:
    pass

  def start_weight_update(self) -> None:
    pass

  def finish_weight_update(self) -> None:
    pass

  def shutdown(self) -> None:
    self._cpu_shadow = None

  def _ensure_cpu_shadow(self, metadata: dict) -> dict[str, torch.Tensor]:
    if self._cpu_shadow is not None:
      return self._cpu_shadow
    base = getattr(getattr(self, "model_config", None), "model", None) or metadata.get("base_model")
    if not base:
      raise ValueError("Cannot initialize CPU shadow for sparse delta reload: base_model is unknown; load a full checkpoint first")
    files = [str(p) for p in checkpoint_files(str(base))]
    if not files:
      raise ValueError(f"Cannot initialize CPU shadow for sparse delta reload: no safetensors found for base_model={base!r}")
    self._cpu_shadow = {name: tensor.detach().cpu().clone() for name, tensor in safetensors_weights_iterator(files, use_tqdm_on_load=False)}
    logger.info("Initialized CPU BF16/FP32 weight shadow (%d tensors) from %s", len(self._cpu_shadow), base)
    return self._cpu_shadow

  def _reload(self, weights) -> None:
    """Rebuild every layer from checkpoint-layout weights so vLLM re-quantizes weights and scales."""
    initialize_layerwise_reload(self.model)
    self.model.load_weights(weights)
    finalize_layerwise_reload(self.model, self.model_config)
    refresh_fp8_lm_head_caches(self.model)

  def _apply_sparse_patches_via_shadow(self, path: Path, metadata: dict) -> None:
    patches = read_sparse_patches(path, metadata, device="cpu")
    if not patches:
      logger.info("Empty sparse delta from %s (0 changed weights); skipping device reload", path)
      return
    shadow = self._ensure_cpu_shadow(metadata)
    for patch in patches:
      if patch.name not in shadow:
        raise ValueError(f"Sparse patch layer {patch.name!r} missing from base checkpoint shadow")
      if tuple(shadow[patch.name].shape) != patch.shape:
        raise ValueError(f"Sparse patch shape {patch.shape} != shadow shape {tuple(shadow[patch.name].shape)} for {patch.name!r}")
    for patch in patches:
      assert patch.indices is not None
      dst = shadow[patch.name]
      dst.view(-1)[patch.indices.to(torch.long)] = patch.values.to(dtype=dst.dtype)
    self._reload(list(shadow.items()))
    logger.info("Applied %d sparse patches via local CPU shadow (FP8 path) from %s", len(patches), path)
    del patches
    if torch.cuda.is_available():
      torch.cuda.empty_cache()

  def receive_weights(self, update_info: DeltaSnapshotUpdateInfo) -> None:
    path = Path(update_info.target_weights_path)
    if not path.exists():
      raise ValueError(f"Target weights path does not exist: {path}")
    metadata = read_weight_metadata(path)
    flipped = remember_flipped(self.model, self._tpu_flipped_modules)
    engine_dtype = getattr(getattr(self, "model_config", None), "dtype", None)
    if engine_dtype is not None:
      check_weight_dtype(metadata, engine_dtype)
    if metadata.get("format") == "sparse_delta":
      # Patch indices are in checkpoint layout; TPU linear weights are transposed.
      if flipped:
        raise ValueError("Sparse deltas cannot patch transposed TPU weights; use weight_sync_strategy=full")
      if _has_fp8_weights(self.model, getattr(self, "model_config", None)):
        self._apply_sparse_patches_via_shadow(path, metadata)
      else:
        patches = read_sparse_patches(path, metadata, self.device)
        # The reader verified sorted, unique indices on CPU; skip re-sorting on GPU.
        load_checkpoint_weight_patches(self.model, patches, validate_unique_indices=False)
        logger.info("Applied %d checkpoint-coordinate sparse patches from %s", len(patches), path)
        # Free the patch and NaN staging tensors so the trainer gets them back while the engine sleeps.
        del patches
        if torch.cuda.is_available():
          torch.cuda.empty_cache()
    else:
      files = sorted(str(file) for file in path.glob("*.safetensors")) if path.is_dir() else [str(path)]
      if not files or any(not file.endswith(".safetensors") or Path(file).name == "delta.safetensors" for file in files):
        raise ValueError(f"No full checkpoint safetensors found at {path}")
      clear_flipped(flipped)
      sync_strategy = (os.getenv("OPEN_RL_WEIGHT_SYNC_STRATEGY") or "").strip().lower()
      keep_shadow = self._cpu_shadow is not None or (
        not flipped and _has_fp8_weights(self.model, getattr(self, "model_config", None)) and sync_strategy != "full"
      )
      if keep_shadow:
        # Drop the previous CPU shadow before building the new one to avoid a 2x host-RAM spike.
        self._cpu_shadow = None
        new_shadow = {name: tensor.detach().cpu().clone() for name, tensor in safetensors_weights_iterator(files, use_tqdm_on_load=False)}
        # Dense checkpoints need layerwise post-processing; sparse patches must bypass it.
        self._reload(list(new_shadow.items()))
        check_flipped_again(flipped, str(path))
        check_fp8_requantized(self._tpu_fp8_modules, str(path))
        self._cpu_shadow = new_shadow
      else:
        # Dense checkpoints need layerwise post-processing; sparse patches must bypass it.
        self._reload(safetensors_weights_iterator(files, use_tqdm_on_load=False))
        check_flipped_again(flipped, str(path))
        check_fp8_requantized(self._tpu_fp8_modules, str(path))
      logger.info("Loaded full checkpoint from %s", path)


def register_delta_weight_transfer() -> None:
  """vLLM general plugin: register in the frontend and spawned worker processes."""
  WeightTransferEngineFactory.register_engine("delta_snapshot", DeltaSnapshotWeightTransferEngine)
  install_fp8_lm_head_hook()
