"""Full fine-tuning on torchtitan's model and parallelism, driven by OpenRL.

torchtitan (google-pytorch fork) supplies the Qwen3 model, conversion to and
from Hugging Face weight names, sharding over the chips of a TPU node, splash
attention, optional per-block compilation, and sharded weight loading. OpenRL
keeps the request loop, batching into passes, loss, optimizer step, and the
Hugging Face checkpoint the sampler reloads. torchtitan's own trainer,
dataloader, optimizer, and loss are not used.
"""

import json
import os
import time
from datetime import datetime
from types import SimpleNamespace
from typing import Any

import torch
import torch.distributed as dist
from huggingface_hub import snapshot_download
from safetensors.torch import save_file
from torch.distributed.tensor import DTensor
from torch.utils.checkpoint import checkpoint
from transformers import AutoConfig, AutoTokenizer, GenerationConfig

from training.device import model_dtype
from training.distributed import barrier, broadcast_object, is_primary, rank, world_size
from training.fft_trainer_worker import ENABLE_GRADIENT_CHECKPOINTING, FFTTrainingWorker
from training.trainer_worker import chunk_target_logprobs

# Dense Qwen3 flavors in torchtitan's registry by (hidden size, layers).
QWEN3_FLAVORS = {(1024, 28): "0.6B", (2048, 28): "1.7B", (2560, 36): "4B", (4096, 36): "8B", (5120, 40): "14B", (5120, 64): "32B"}
# Positions the rotary cache covers; a pass wider than this is refused.
MAX_POSITIONS = 8192
# torchtitan wraps each checkpointed block, adding this segment to param names.
CHECKPOINT_WRAPPER = "._checkpoint_wrapped_module"
# bf16 weights, as in the existing TPU trainer. torchtitan's default (float32
# weights cast to bf16 when gathered) does not fit Qwen3-8B with optimizer
# state on 4 v6e chips.
WEIGHT_DTYPE = "bfloat16"
# Config and tokenizer files fetched on rank 0 before validating the model
# flavor, so an unsupported model fails before downloading multi-GB weights.
METADATA_PATTERNS = ["*.json", "*.txt", "*.jinja"]
WEIGHT_PATTERNS = ["*.safetensors", *METADATA_PATTERNS]


def qwen3_flavor(hf_config: Any, path: str) -> str:
  """Resolve a Hugging Face config to a dense Qwen3 flavor in torchtitan."""
  flavor = QWEN3_FLAVORS.get((hf_config.hidden_size, hf_config.num_hidden_layers)) if hf_config.model_type == "qwen3" else None
  if flavor is None:
    raise ValueError(f"The torchtitan trainer supports dense Qwen3 ({', '.join(QWEN3_FLAVORS.values())}) only, not {path}")
  return flavor


def split_fused_qkv(
  state: dict[str, torch.Tensor],
  num_attention_heads: int,
  num_key_value_heads: int,
  head_dim: int,
) -> dict[str, torch.Tensor]:
  """Split fused `qkv_linear.wqkv.{weight,bias}` tensors into `wq`/`wk`/`wv`.

  Matches `FusedQKVLinear._split_qkv_on_save` on CPU so rank 0 can split each
  gathered weight without holding all layers' replicated DTensors in HBM at
  once. Non-fused entries pass through unchanged.
  """
  heads_per_kv = num_attention_heads // num_key_value_heads
  r_dim = heads_per_kv + 2
  out: dict[str, torch.Tensor] = {}
  for key, tensor in state.items():
    for suffix in ("weight", "bias"):
      marker = f"qkv_linear.wqkv.{suffix}"
      if key.endswith(marker):
        prefix = key[: -len(f"wqkv.{suffix}")]
        n_kv = tensor.shape[0] // (r_dim * head_dim)
        tail = (tensor.shape[1],) if tensor.ndim == 2 else ()
        grouped = tensor.reshape(n_kv, r_dim, head_dim, *tail)
        out[f"{prefix}wq.{suffix}"] = grouped[:, :heads_per_kv].reshape(-1, *tail).contiguous()
        out[f"{prefix}wk.{suffix}"] = grouped[:, heads_per_kv].reshape(-1, *tail).contiguous()
        out[f"{prefix}wv.{suffix}"] = grouped[:, heads_per_kv + 1].reshape(-1, *tail).contiguous()
        break
    else:
      out[key] = tensor
  return out


class RowAttention(torch.nn.Module):
  """Dense attention on the folded token stream, masked per sequence.

  SplashAttention falls back to it when its kernel cannot take the stream
  length (or on CPU). The mask comes from sequence ids, so no shape depends
  on the data.
  """

  def forward(self, q, k, v, *, scale=None, enable_gqa=False, is_causal=True, attention_masks=None, positions=None, segment_ids=None, **kwargs):
    if segment_ids is None:
      segment_ids = (torch.cumsum((positions == 0).int(), dim=-1) - 1).int()
    segment_ids = segment_ids.reshape(-1)
    order = torch.arange(q.shape[0], device=q.device)
    allowed = (order[:, None] >= order[None, :]) & (segment_ids[:, None] == segment_ids[None, :])
    qh, kh, vh = q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1)
    groups = qh.shape[0] // kh.shape[0]
    kh, vh = kh.repeat_interleave(groups, dim=0), vh.repeat_interleave(groups, dim=0)
    scores = (qh @ kh.transpose(-1, -2)) * (scale or qh.shape[-1] ** -0.5)
    out = torch.softmax(scores.masked_fill(~allowed, float("-inf")), dim=-1) @ vh
    return out.transpose(0, 1)


class TorchTitanFFTTrainingWorker(FFTTrainingWorker):
  """Full fine-tuning of torchtitan's Qwen3, sharded over every rank.

  Every rank runs every request. It writes full checkpoints only.
  """

  backward_runs_collectives = True
  # Each pass gathers parameters, so every rank runs the same padded shapes.
  aligned_shapes = True

  def __init__(self):
    from torchtitan.config import CompileConfig, ParallelismConfig, TrainingConfig
    from torchtitan.distributed import ParallelDims

    super().__init__()
    self.hf_config = None
    self.generation_config = None
    self.adapter = None
    self.parallelism = ParallelismConfig(use_simple_fsdp=True)
    self.training = TrainingConfig(
      max_context_length=MAX_POSITIONS, dtype=WEIGHT_DTYPE, mixed_precision_param="bfloat16", mixed_precision_reduce="float32"
    )
    # Per-block compilation helped only small passes and used the most chip
    # memory, so it is opt-in.
    self.compile_config = CompileConfig(enable=os.getenv("OPEN_RL_TORCHTITAN_COMPILE", "0") == "1", backend="tpu", components=["model"])
    self.parallel_dims = ParallelDims.from_config(self.parallelism, world_size())

  # -- ranks -----------------------------------------------------------------

  def shard_rank(self) -> int:
    return rank()

  def shard_count(self) -> int:
    return world_size()

  def shard_all_reduce_max(self, value: int) -> int:
    tensor = torch.tensor([value], dtype=torch.long)
    dist.all_reduce(tensor, op=dist.ReduceOp.MAX)
    return int(tensor.item())

  def shard_all_reduce_sum(self, value: float) -> float:
    tensor = torch.tensor([value], dtype=torch.float64)
    dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
    return float(tensor.item())

  def shard_all_gather_object(self, value: Any) -> list[Any]:
    gathered: list[Any] = [None] * self.shard_count()
    dist.all_gather_object(gathered, value)
    return gathered

  def loss_scale(self) -> float:
    """torchtitan sums gradients over ranks, so the summed loss needs no factor."""
    return 1.0

  # -- model -----------------------------------------------------------------

  def check_full_weight_sync(self) -> None:
    # A sparse delta uses checkpoint coordinates, which a shard does not hold.
    if self.weight_sync_cfg.strategy == "delta":
      raise ValueError("The torchtitan trainer needs openrl.weight_sync=full")

  def load_base_model(self, base_model_name: str) -> None:
    """Load tokenizer and model from a rank-0-populated cache folder.

    Only rank 0 downloads into the shared cache so ranks never race on it.
    """
    if self.model is not None and self.base_model_name == base_model_name:
      print(f"Full fine-tuning model {base_model_name} already loaded.")
      return

    self.check_full_weight_sync()
    print(f"Loading full fine-tuning model {base_model_name} on {self.device}...")
    self.base_model_name = base_model_name
    metadata_folder = self.snapshot(base_model_name, allow_patterns=METADATA_PATTERNS)
    self.tokenizer = AutoTokenizer.from_pretrained(metadata_folder)
    self.model = self._load_causal_lm(base_model_name, metadata_folder=metadata_folder)
    print("Successfully loaded full fine-tuning model.")

  def _load_causal_lm(self, path: str, metadata_folder: str | None = None) -> torch.nn.Module:
    """Load via torchtitan: meta model, sharded, placed, then filled per shard.

    Its checkpoint manager reads each rank's shard of every parameter from the
    Hugging Face safetensors, so no rank holds the whole model in host memory.
    The manager is used for this load only.
    """
    from torchtitan.components.checkpointer import CheckpointManager
    from torchtitan.distributed.activation_checkpoint import FullAC
    from torchtitan.experiments.tpu.kernels.splash_attention import SplashAttention
    from torchtitan.experiments.tpu.qwen3.infra.parallelize import parallelize_qwen3
    from torchtitan.models.qwen3 import model_registry
    from torchtitan.tools.utils import set_default_dtype

    self.check_full_weight_sync()
    started = time.perf_counter()
    meta_folder = metadata_folder or self.snapshot(path, allow_patterns=METADATA_PATTERNS)
    self.hf_config = AutoConfig.from_pretrained(meta_folder)
    try:
      self.generation_config = GenerationConfig.from_pretrained(meta_folder)
    except OSError:
      self.generation_config = None
    flavor = qwen3_flavor(self.hf_config, path)
    spec = model_registry(flavor, attn_backend="sdpa", seq_len=MAX_POSITIONS)
    tied = spec.model.enable_weight_tying
    if tied != self.hf_config.tie_word_embeddings:
      raise ValueError(f"torchtitan Qwen3 {flavor} and {path} disagree on a tied output head")
    self.adapter = spec.state_dict_adapter(spec.model, None)
    spec.model.update_from_config(config=SimpleNamespace(parallelism=self.parallelism, training=self.training))
    folder = self.snapshot(path, allow_patterns=WEIGHT_PATTERNS)

    with torch.device("meta"), set_default_dtype(getattr(torch, WEIGHT_DTYPE)):
      model = spec.model.build()
    # torchtitan's default attention loses track of the rows when a
    # checkpointed block runs again in backward, giving a wrong bf16 gradient.
    # SplashAttention masks by sequence from the positions alone.
    for layer in model.layers.values():
      layer.attention.inner_attention = SplashAttention(is_causal=True, original_module=RowAttention(), auto_block_size=True)
    # Forward returns final hidden states; compute_target_logprobs runs the
    # head in chunks.
    model._skip_lm_head = True
    model = parallelize_qwen3(
      model,
      parallel_dims=self.parallel_dims,
      training=self.training,
      parallelism=self.parallelism,
      compile_config=self.compile_config,
      ac_config=FullAC.Config() if ENABLE_GRADIENT_CHECKPOINTING else None,
      dump_folder=os.path.join(os.getenv("OPEN_RL_TMP_DIR", "/tmp/open-rl"), "torchtitan"),
    )
    model.to_empty(device=self.device)
    # init_states re-ties a tied head by assigning the head's weight, which
    # fails once the weight is sharded; the worker ties the shards itself.
    model.enable_weight_tying = False
    with torch.no_grad():
      # The rotary cache is computed on the host and moved: computed on the
      # TPU its cos and sin values are off by up to 5e-4.
      model.init_states(buffer_device=torch.device("cpu"))
    for module in model.modules():
      for name, buffer in module._buffers.items():
        if buffer is not None:
          module._buffers[name] = buffer.to(torch.device(self.device.type))
    model.enable_weight_tying = tied
    self.tie_head(model)

    config = CheckpointManager.Config(enable=True, initial_load_in_hf=True, initial_load_path=folder, folder="torchtitan-none", keep_latest_k=0)
    checkpointer = CheckpointManager(
      config,
      dataloader=None,
      model_parts=[model],
      optimizers=None,
      lr_schedulers=None,
      states={},
      sd_adapter=self.adapter,
      base_folder=os.getenv("OPEN_RL_TMP_DIR", "/tmp/open-rl"),
    )
    if not checkpointer.load():
      raise RuntimeError(f"torchtitan's checkpoint manager loaded nothing from {folder}")
    self.tie_head(model)
    torch.accelerator.synchronize()
    if is_primary():
      print(
        f"[torchtitan] Qwen3 {flavor} from {path} sharded over {world_size()} ranks in {time.perf_counter() - started:.1f} s; "
        f"torchtitan commit {os.getenv('OPEN_RL_TORCHTITAN_COMMIT', 'unknown')}, compile {self.compile_config.enable}, tied head {tied}",
        flush=True,
      )
    return model

  def tie_head(self, model: torch.nn.Module) -> None:
    """Point a sharded tied embedding back at the head's weight shard."""
    if model.enable_weight_tying:
      model.tok_embeddings._parameters["weight"] = model.lm_head._parameters["weight"]

  def snapshot(self, name: str, allow_patterns: list[str] | None = None) -> str:
    """Resolve `name` to a local cache folder via rank 0.

    Rank 0 downloads and broadcasts the path so other ranks never race on a
    shared network cache (which fails with stale file handles).
    """
    if os.path.isdir(name):
      return name
    patterns = WEIGHT_PATTERNS if allow_patterns is None else allow_patterns
    folder: str | None = None
    primary_exc: Exception | None = None
    error: str | None = None
    if is_primary():
      try:
        folder = snapshot_download(name, allow_patterns=patterns)
      except Exception as exc:
        primary_exc = exc
        error = f"{type(exc).__name__}: {exc}"
    folder, error = broadcast_object((folder, error))
    if error is not None:
      if primary_exc is not None:
        raise primary_exc
      raise RuntimeError(f"Primary rank failed to download {name}: {error}")
    assert folder is not None
    return folder

  def prepare_model_for_training(self) -> None:
    assert self.model is not None, "Model is not loaded. Call load_base_model first."
    for param in self.model.parameters():
      param.requires_grad_(True)
    self.trainable_params = list(self.model.parameters())
    self.model_layer_shapes = {name: tuple(p.shape) for name, p in self.model.named_parameters()}
    self.total_model_elements = sum(p.numel() for p in self.model.parameters())
    self.model.train()

  # -- passes ----------------------------------------------------------------

  def head_logprobs(self, hidden: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return chunk_target_logprobs(self.model.lm_head, None, hidden, targets)

  def compute_target_logprobs(
    self, model: torch.nn.Module, input_ids: torch.Tensor, attention_mask: torch.Tensor, target_token_ids: torch.Tensor
  ) -> torch.Tensor:
    """Selected target logprobs with shape [rows, target width].

    torchtitan takes the rows folded into one token stream, with positions
    that restart on every row. It has no padding mask: rows are padded on the
    right, and causal attention keeps real tokens from seeing the padding.
    """
    from torchtitan.experiments.tpu.components.unflatten_shim import set_unflatten_seq_len

    rows, width = input_ids.shape
    if width > MAX_POSITIONS:
      raise ValueError(f"A pass {width} tokens wide exceeds the torchtitan trainer's {MAX_POSITIONS} positions")
    target_len = target_token_ids.shape[1]
    positions = torch.arange(width).repeat(rows).to(self.device)
    # torchtitan's block layout reads the row width from here.
    with set_unflatten_seq_len(width):
      hidden = model(input_ids.reshape(-1), positions)
    hidden = hidden.reshape(rows, width, -1)[:, :target_len].reshape(rows * target_len, -1)
    targets = target_token_ids.reshape(-1)
    size = self.LOGPROB_CHUNK_TOKENS
    # Run the head one chunk at a time, recomputed in backward, so full
    # [tokens x vocab] logits are never materialized.
    chunks = [
      checkpoint(self.head_logprobs, hidden[start : start + size], targets[start : start + size], use_reentrant=False)
      for start in range(0, hidden.shape[0], size)
    ]
    return torch.cat(chunks).reshape(rows, target_len)

  def compute_target_and_topk_logprobs(
    self,
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    target_token_ids: torch.Tensor,
    *,
    top_p: float = 1.0,
    temperature: float = 1.0,
    topk_token_ids: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor | None]:
    raise NotImplementedError(
      "TorchTitanFFTTrainingWorker does not yet support top-p/temperature replay or top-K logprob gathering "
      "(use default top_p=1.0, temperature=1.0 without top-K logprobs, or trainer_backend=pytorch)"
    )

  # -- checkpoints -----------------------------------------------------------

  def save_state(self, model_id: str, state_path: str, include_optimizer: bool = False, kind: str = "state") -> dict[str, Any]:
    assert self.model is not None, "Model must be loaded first."
    self.last_save_metrics = {}
    self.check_full_weight_sync()
    try:
      state = {}
      for name, param in self.model.named_parameters():
        # Gathering is a collective, so every rank joins; only the primary
        # keeps the result, cast to the sampler's dtype.
        full = param.full_tensor() if isinstance(param, DTensor) else param
        if is_primary():
          state[name.replace(CHECKPOINT_WRAPPER, "")] = full.detach().to(device="cpu", dtype=model_dtype(self.device), copy=True)
        else:
          torch.accelerator.synchronize()
      if is_primary():
        self.write_hf_checkpoint(model_id, state_path, kind, state)
    finally:
      # A rank's next request may read the checkpoint, so every rank waits
      # for the write, even a failed one.
      barrier()
    return {"path": state_path}

  def write_hf_checkpoint(self, model_id: str, state_path: str, kind: str, state: dict[str, torch.Tensor]) -> None:
    """Write a Hugging Face checkpoint (weights, config, tokenizer, metadata)."""
    os.makedirs(state_path, exist_ok=True)
    split_state = split_fused_qkv(
      state,
      self.hf_config.num_attention_heads,
      self.hf_config.num_key_value_heads,
      self.hf_config.head_dim,
    )
    hf_state = self.adapter.to_hf(split_state)
    # A tied weight appears once under either name; HF stores it on embed_tokens.
    if self.hf_config.tie_word_embeddings:
      hf_state["model.embed_tokens.weight"] = (
        split_state["tok_embeddings.weight"] if "tok_embeddings.weight" in split_state else split_state["lm_head.weight"]
      )
      hf_state.pop("lm_head.weight", None)
    save_file(
      {name: value.contiguous() for name, value in hf_state.items()}, os.path.join(state_path, "model.safetensors"), metadata={"format": "pt"}
    )
    self.hf_config.save_pretrained(state_path)
    if self.generation_config is not None:
      self.generation_config.save_pretrained(state_path)
    if self.tokenizer is not None:
      self.tokenizer.save_pretrained(state_path)
    saved_dtype = next((str(v.dtype).removeprefix("torch.") for v in hf_state.values() if v.is_floating_point()), None)
    metadata = {
      "base_model": self.base_model_name,
      "created_at": datetime.now().isoformat(),
      "kind": kind,
      "has_optimizer": False,
      "model_id": model_id,
      "timestamp": time.time(),
      **({"dtype": saved_dtype} if saved_dtype is not None else {}),
    }
    with open(os.path.join(state_path, "metadata.json"), "w") as f:
      json.dump(metadata, f)
    print(f"Saved full fine-tuning state to {state_path}")

  def save_model(self, alias: str | None = None) -> dict[str, Any]:
    raise NotImplementedError("The torchtitan trainer writes checkpoints with save_state")

  def generate(self, *args, **kwargs) -> dict[str, Any]:
    raise NotImplementedError("The torchtitan trainer does not sample; use a sampler")
