"""Engine and sampling options for the vLLM samplers."""

import json
import os
from collections.abc import Mapping, Sequence
from typing import Any

LOGPROBS_MODES = ("raw_logprobs", "processed_logprobs")
# Default and hard upper bounds for `topk_sample_logprobs` on vLLM samplers.
# vLLM's stock default is 20, which would reject common K=64 requests at runtime if omitted.
# Allocate +1 in the default engine cap to cover the extra candidate slot when the sampled token falls outside top-K.
DEFAULT_MAX_TOPK_SAMPLE_LOGPROBS = 64
MAX_TOPK_SAMPLE_LOGPROBS = 1024
DEFAULT_VLLM_MAX_LOGPROBS = DEFAULT_MAX_TOPK_SAMPLE_LOGPROBS + 1
# The one quantization the TPU platform applies to a BF16 checkpoint at load time.
TPU_FP8_QUANTIZATION = "fp8"

# Every setting the sampler engine reads from the environment. The API server passes each one to sampler pods, so an
# engine in the sampler's process and a vllm serve replica see the same values. VLLM_ARCHITECTURE_OVERRIDE,
# OPEN_RL_SAMPLER_DTYPE, and OPEN_RL_FP8_LM_HEAD depend on the model/accelerator, so worker_env sets them per pod.
ENGINE_ENV = (
  "VLLM_GPU_MEMORY_UTILIZATION",
  "VLLM_MAX_MODEL_LEN",
  "VLLM_MAX_NUM_SEQS",
  "VLLM_MAX_NUM_BATCHED_TOKENS",
  "VLLM_ENFORCE_EAGER",
  "VLLM_ENABLE_MULTIMODAL",
  "VLLM_MAX_LORAS",
  "VLLM_MAX_LORA_RANK",
  "VLLM_LOGPROBS_MODE",
  "VLLM_MAX_LOGPROBS",
)


def vllm_max_logprobs() -> int:
  """Effective vLLM `max_logprobs` engine cap.

  Explicit `VLLM_MAX_LOGPROBS` wins (including vLLM's `-1` unlimited sentinel).
  When unset, GPU samplers default to `DEFAULT_VLLM_MAX_LOGPROBS` (65, covering
  `K=64 + 1` extra candidate slot with zero overhead when `logprobs=0`), while
  TPU samplers default to `0` to avoid per-step top-K overhead on TPU when
  `topk_sample_logprobs` is not requested.
  """
  raw = os.getenv("VLLM_MAX_LOGPROBS")
  if not raw:
    # TODO(https://github.com/vllm-project/vllm-torchtpu/issues/4314): Remove the TPU-specific
    # `0` default once vllm-torchtpu avoids per-step top-K overhead when `logprobs=0`.
    return 0 if on_tpu_platform() else DEFAULT_VLLM_MAX_LOGPROBS
  value = int(raw)
  if value < -1:
    raise ValueError(f"VLLM_MAX_LOGPROBS must be >= -1, got {value}")
  return value


def max_topk_sample_logprobs() -> int:
  """Maximum `topk_sample_logprobs` a vLLM sampler can serve under the active VLLM_MAX_LOGPROBS setting."""
  if not os.getenv("VLLM_MAX_LOGPROBS"):
    return 0 if on_tpu_platform() else DEFAULT_MAX_TOPK_SAMPLE_LOGPROBS
  limit = vllm_max_logprobs()
  if limit == -1:
    return MAX_TOPK_SAMPLE_LOGPROBS
  return min(MAX_TOPK_SAMPLE_LOGPROBS, limit)


def logprobs_engine_kwargs() -> dict[str, Any]:
  """Which distribution the sampler's logprobs describe, and how many it may return."""
  kwargs: dict[str, Any] = {"max_logprobs": vllm_max_logprobs()}
  mode = os.getenv("VLLM_LOGPROBS_MODE")
  if mode:
    if mode not in LOGPROBS_MODES:
      raise ValueError(f"VLLM_LOGPROBS_MODE must be one of {', '.join(LOGPROBS_MODES)}, got {mode!r}")
    kwargs["logprobs_mode"] = mode
  return kwargs


def default_sampler_dtype(is_lora: bool = False) -> str | None:
  """Default vLLM dtype matching ``training.device.model_dtype`` when ``OPEN_RL_SAMPLER_DTYPE`` is unset.

  Prevents vLLM's ``"auto"`` from loading an FP16 or FP32 HuggingFace checkpoint in a different
  dtype from the trainer (which loads ``bfloat16`` on TPU and BF16-capable GPUs). LoRA samplers
  never force ``float32`` on non-BF16 GPUs because vLLM's LoRA kernels reject ``float32``.
  """
  if on_tpu_platform():
    return "bfloat16"
  try:
    import torch

    if torch.cuda.is_available():
      if torch.cuda.is_bf16_supported():
        return "bfloat16"
      return None if is_lora else "float32"
  except Exception:
    pass
  return None


def _gpu_fp32_head_overrides() -> dict[str, Any]:
  """Keep ``lm_head`` output in FP32 on GPU BF16/FP8 samplers to match the trainer's FP32 head projection."""
  if on_tpu_platform() or os.getenv("OPEN_RL_FP8_LM_HEAD") == "1":
    return {}
  return {"head_dtype": "float32"}


def sampler_precision_engine_kwargs(is_lora: bool) -> tuple[dict[str, Any], dict[str, Any]]:
  """Return ``(engine_kwargs, hf_overrides)`` for ``OPEN_RL_SAMPLER_DTYPE``.

  - ``float32``: full FP32 weights, activations, and KV cache.
  - ``bfloat16``: BF16 weights, activations, and KV cache (with ``head_dtype="float32"``
    on GPU unless ``OPEN_RL_FP8_LM_HEAD=1``).
  - ``fp8``: on TPU, vLLM-TPU's online FP8 (``quantization="fp8"``,
    ``kv_cache_dtype="auto"``) with no ``hf_overrides``: per-output-channel W8
    (``float8_e4m3fn``) + dynamic per-token A8 linear layers, with BF16 KV
    cache, norms, embedding, and ``lm_head``. On GPU, resolves to 128x128
    blockwise W8 + 1x128 groupwise A8 FP8 (``quantization="fp8_per_block"``,
    ``kv_cache_dtype="auto"``, ``hf_overrides={"head_dtype": "float32"}``).
  - ``fp8_per_block`` / ``fp8_per_tensor``: GPU-only FP8 modes; rejected on
    TPU with an error pointing to ``fp8``.
  """
  sampler_dtype = (os.getenv("OPEN_RL_SAMPLER_DTYPE") or "").strip().lower()
  if not sampler_dtype:
    return {}, {}
  if is_lora and sampler_dtype != "bfloat16":
    raise ValueError(f"A LoRA sampler runs in bfloat16 only (vLLM's LoRA kernels), not {sampler_dtype}")
  if sampler_dtype == "float32":
    return {"dtype": "float32"}, {}
  if sampler_dtype == "bfloat16":
    return {"dtype": "bfloat16"}, _gpu_fp32_head_overrides()
  if sampler_dtype in ("fp8_per_block", "fp8_per_tensor"):
    if on_tpu_platform():
      raise ValueError(
        f"OPEN_RL_SAMPLER_DTYPE={sampler_dtype} is GPU-only and not supported on the TPU platform; use OPEN_RL_SAMPLER_DTYPE=fp8 on TPU"
      )
    if sampler_dtype == "fp8_per_tensor":
      return {"dtype": "bfloat16", "quantization": "fp8_per_tensor", "kv_cache_dtype": "fp8"}, {}
    return {"dtype": "bfloat16", "quantization": "fp8_per_block", "kv_cache_dtype": "auto"}, _gpu_fp32_head_overrides()
  if sampler_dtype == "fp8":
    if on_tpu_platform():
      return {"dtype": "bfloat16", "quantization": TPU_FP8_QUANTIZATION, "kv_cache_dtype": "auto"}, {}
    return {"dtype": "bfloat16", "quantization": "fp8_per_block", "kv_cache_dtype": "auto"}, _gpu_fp32_head_overrides()
  raise ValueError(
    f"OPEN_RL_SAMPLER_DTYPE must be float32, bfloat16, fp8, fp8_per_block, or fp8_per_tensor on a sampler worker, got {sampler_dtype!r}"
  )


def tensor_parallel_size() -> int:
  """Devices the engine splits the model over, one vLLM worker each. The API server sets it from openrl.sampler_device_count."""
  return int(os.getenv("VLLM_TENSOR_PARALLEL_SIZE", "1"))


# Formats vLLM never loads, often bundled alongside safetensors on the Hub (e.g. Llama original/, TF/Flax/ONNX exports).
PREFETCH_IGNORE = ("original/*", "onnx/*", "*.msgpack", "*.h5", "*.ot", "*.onnx", "*.onnx_data", "*.tflite", "*.gguf")
LEGACY_WEIGHT_PATTERNS = ("*.bin", "*.pt", "*.pth")


def prefetch_for_tensor_parallel(base_model: str) -> None:
  """Populate the HF cache once before vLLM spawns tensor-parallel workers so they do not race on shared cache lock files."""
  if tensor_parallel_size() <= 1 or os.path.isdir(base_model):
    return
  from huggingface_hub import HfApi, snapshot_download

  ignore = list(PREFETCH_IGNORE)
  try:
    files = HfApi().list_repo_files(base_model)
  except Exception:
    files = []
  # Match vLLM's auto loader: skip legacy PyTorch weights once safetensors are present.
  if any(path.endswith(".safetensors") and not path.startswith(("original/", "onnx/")) for path in files):
    ignore.extend(LEGACY_WEIGHT_PATTERNS)
  snapshot_download(base_model, ignore_patterns=ignore)


def text_only_engine_kwargs() -> dict:
  """Stop vLLM reserving an encoder cache OpenRL can never use.

  Text checkpoints published under a `*ForConditionalGeneration` architecture
  make vLLM profile a max-resolution image and video at startup and reserve a
  multi-GiB encoder cache before the KV cache is sized, which can OOM engine
  init. OpenRL only ever passes token ids, so that capacity is unreachable.
  `VLLM_ENABLE_MULTIMODAL=1` restores stock vLLM behaviour.
  """
  if os.getenv("VLLM_ENABLE_MULTIMODAL", "0") == "1":
    return {}
  return {"limit_mm_per_prompt": {"image": 0, "video": 0}}


def split_stop(stop: str | Sequence[str] | Sequence[int] | None) -> tuple[list[str] | None, list[int] | None]:
  """Split a sampling request's `stop` into vLLM's `stop` and `stop_token_ids`.

  The sampling API types stop as `str | Sequence[str] | Sequence[int]` and which
  one arrives depends on the client's renderer. vLLM keeps strings and token ids
  in separate arguments and rejects a string in `stop_token_ids`. Each half is
  None when empty so callers do not override a vLLM default with [].
  """
  if stop is None:
    return None, None
  if isinstance(stop, str):
    return [stop], None
  strings = [s for s in stop if isinstance(s, str)]
  # bool is an int subclass; a stray True would be read as token id 1.
  token_ids = [t for t in stop if isinstance(t, int) and not isinstance(t, bool)]
  return (strings or None), (token_ids or None)


def on_tpu_platform() -> bool:
  """Whether vLLM runs on the out-of-tree TPU platform. Its worker has no weight-transfer methods, and it compiles its
  own programs instead of capturing CUDA graphs."""
  try:
    from vllm.platforms import current_platform
  except ImportError:
    return False
  return current_platform.is_out_of_tree() and current_platform.device_type == "tpu"


def gpu_memory_utilization() -> float:
  """vLLM's share of the device: an explicit VLLM_GPU_MEMORY_UTILIZATION, else 0.90.

  OPEN_RL_ACCELERATOR_MEMORY is deliberately not consulted. It is the placement
  claim the scheduler sized this worker for, not a runtime cap: workers that
  share an accelerator are time-sliced, so whichever one holds the device may
  use all of it. Sizing vLLM from the claim starved the sampler of KV cache on
  large devices and made Gemma-4's first engine init fail when the cold
  torch.compile transient did not fit in the claim.
  """
  explicit = os.getenv("VLLM_GPU_MEMORY_UTILIZATION")
  if explicit:
    return float(explicit)
  return 0.90


def sampler_batch_limits(device_memory_bytes: int | None = None) -> dict[str, int]:
  """vLLM's concurrency for this device: sequences in flight and prefill tokens per step.

  A sweep's sampler serves many groups at once, and the defaults (64
  sequences, 2048 prefill tokens) leave most of an 80 GB card idle. Explicit
  VLLM_MAX_NUM_SEQS / VLLM_MAX_NUM_BATCHED_TOKENS win; otherwise size by memory.
  """
  if device_memory_bytes is None:
    # A tensor-parallel engine's KV cache spans all its devices.
    device_memory_bytes = detected_device_memory_bytes() * tensor_parallel_size()
  gib = device_memory_bytes / 2**30
  if gib >= 60:
    seqs, tokens = 256, 16384
  elif gib >= 36:
    seqs, tokens = 128, 8192
  else:
    seqs, tokens = 64, 4096
  return {
    "max_num_seqs": int(os.getenv("VLLM_MAX_NUM_SEQS", seqs)),
    "max_num_batched_tokens": int(os.getenv("VLLM_MAX_NUM_BATCHED_TOKENS", tokens)),
  }


def cudagraph_capture_sizes(max_num_seqs: int) -> list[int]:
  """Batch sizes vLLM records a CUDA graph for: powers of two up to max_num_seqs.

  vLLM's default list has dozens of sizes, and capturing them (once to profile
  memory, once for real) is a large part of a sampler's start-up. A batch runs
  on the next captured size up.
  """
  return [2**i for i in range(max_num_seqs.bit_length())]


def detected_device_memory_bytes() -> int:
  """Memory of the accelerator this process runs on, read from its torch device module (torch.cuda, torch.tpu), else 0."""
  try:
    import torch

    device = torch.accelerator.current_accelerator(check_available=True)
    if device is not None:
      return int(torch.get_device_module(device).get_device_properties(0).total_memory)
  except Exception:
    pass
  return 0


def sample_params(r: Mapping[str, Any]) -> dict[str, Any]:
  """vLLM sampling params for a pool record, asking for the logprobs (and top-K when requested) every result carries."""
  topk_k = int(r.get("topk_sample_logprobs") or 0)
  logprobs = max(1, topk_k) if topk_k > 0 else 0
  return {**r["sampling_params"], "logprobs": logprobs, "prompt_logprobs": 0 if r["include_prompt_logprobs"] else None}


def sample_result(
  sequences: list[tuple[list[int], list[float], str] | tuple[list[int], list[float], str, list[list[tuple[int, float]]] | None]],
  prompt_logprobs: list[float | None] | None,
  topk_k: int = 0,
) -> dict[str, Any]:
  """The result a pool saves for a record, from each sequence's tokens, logprobs, stop reason, and optional top-K logprobs."""
  seq_dicts: list[dict[str, Any]] = []
  for item in sequences:
    if len(item) == 4:
      t, lp, s, topk_lp = item
    else:
      t, lp, s = item
      topk_lp = None
    entry: dict[str, Any] = {"tokens": t, "logprobs": lp, "stop_reason": s}
    if topk_lp is not None:
      entry["topk_logprobs"] = topk_lp
      entry["topk_k"] = int(topk_k)
    seq_dicts.append(entry)
  result: dict[str, Any] = {"type": "sample", "sequences": seq_dicts}
  if prompt_logprobs is not None:
    result["prompt_logprobs"] = prompt_logprobs
  return result


def engine_args(is_lora: bool, sleep_mode: bool = False) -> dict[str, Any]:
  """vLLM engine settings for a sampler, the same for a `vllm serve` replica and an engine in the sampler's process.
  Both compute them on the sampler's own pod, so the batch is sized for the GPU it runs on."""
  # Not for LoRA, where every save is a new adapter and no cached block outlives a step. With prefix caching on, a
  # 13-job shared pool took twice as long as main to answer its first batch.
  args: dict[str, Any] = {"enable_prefix_caching": not is_lora}
  # A checkpoint's generation_config.json could add sampling params the client never asked for, such as a repetition penalty.
  args["generation_config"] = "vllm"
  args["max_model_len"] = int(os.getenv("VLLM_MAX_MODEL_LEN", "8192"))
  # vLLM's own default of 0.92 has run FFT delta applies out of memory on an L4.
  args["gpu_memory_utilization"] = gpu_memory_utilization()
  args.update(sampler_batch_limits())
  args.update(logprobs_engine_kwargs())
  precision_kwargs, precision_hf_overrides = sampler_precision_engine_kwargs(is_lora)
  args.update(precision_kwargs)
  if "dtype" not in args:
    default_dtype = default_sampler_dtype(is_lora=is_lora)
    if default_dtype is not None:
      args["dtype"] = default_dtype
      if default_dtype == "bfloat16":
        precision_hf_overrides = {**_gpu_fp32_head_overrides(), **precision_hf_overrides}
  if tensor_parallel_size() > 1:
    args["tensor_parallel_size"] = tensor_parallel_size()
  if os.getenv("VLLM_ENFORCE_EAGER", "0") == "1":
    args["enforce_eager"] = True
  elif not on_tpu_platform():
    args["compilation_config"] = {"cudagraph_capture_sizes": cudagraph_capture_sizes(args["max_num_seqs"])}
  args.update(text_only_engine_kwargs())
  hf_overrides: dict[str, Any] = {}
  if architecture := os.getenv("VLLM_ARCHITECTURE_OVERRIDE"):
    hf_overrides["architectures"] = [architecture]
  hf_overrides.update(precision_hf_overrides)
  if hf_overrides:
    args["hf_overrides"] = hf_overrides
  if is_lora:
    args.update(enable_lora=True, max_loras=int(os.getenv("VLLM_MAX_LORAS", "8")), max_lora_rank=int(os.getenv("VLLM_MAX_LORA_RANK", "64")))
  else:
    args["weight_transfer_config"] = {"backend": "delta_snapshot"}
    # vLLM refuses an extension that redefines a worker's methods, so only the TPU worker gets it.
    if on_tpu_platform():
      args["worker_extension_cls"] = "server.tpu_worker_extension.TPUWeightTransferExtension"
  if sleep_mode:
    args["enable_sleep_mode"] = True
  return args


SAMPLER_PORT = 23501


def serve_args(base_model: str, is_lora: bool, port: int = SAMPLER_PORT) -> list[str]:
  """`vllm serve` flags for a sampling pool replica, computed on the replica's pod."""
  args = [base_model, "--port", str(port), "--api-server-count", "1", "--enable-scale-out"]
  for name, value in engine_args(is_lora).items():
    flag = name.replace("_", "-")
    if isinstance(value, bool):
      # vllm serve takes booleans as --flag and --no-flag; a value after the flag is an error.
      args.append(f"--{flag}" if value else f"--no-{flag}")
    else:
      args += [f"--{flag}", json.dumps(value) if isinstance(value, dict) else str(value)]
  return args
