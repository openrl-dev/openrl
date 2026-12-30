# Shared trainer worker logic for causal-LM forward/backward and generation.

import contextlib
import math
import os
import sys
from array import array
from dataclasses import dataclass
from typing import Any

import torch
from torch.utils.checkpoint import checkpoint
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from server import telemetry
from server.sampling_store import TOPK_MASK_LOGPROB, unpack_topk_blob
from server.stability_store import StabilityStore, get_stability_store, validate_sequence_id
from training import losses
from training.device import resolve_device
from training.types import Datum

# Largest share of a training pass that may be padding. Every sequence in a
# pass is padded to the longest one, so a long sequence added to short ones
# multiplies the work.
MAX_PADDING_SHARE = 0.25


def shard_datum_indices(count: int, shard_rank: int, shard_count: int) -> list[int]:
  """Round-robin datum ownership for one data-parallel rank."""
  return list(range(shard_rank, count, shard_count))


@dataclass(frozen=True)
class TrainingPass:
  """One forward/backward pass of a rank. None for rows or a width means the pass's own (bucketed) size."""

  # Positions in the request's data, one per row of data.
  indices: list[int]
  data: list[Datum]
  rows: int | None = None
  input_width: int | None = None
  target_width: int | None = None
  # A zero-scaled pass that only keeps backward collectives in step across ranks.
  filler: bool = False


def validate_topk_token_ids(topk_token_ids: torch.Tensor, vocab_size: int) -> None:
  """Reject out-of-bounds top-K token IDs before `logits.gather` to avoid silent corruption or CUDA asserts."""
  if topk_token_ids.numel() == 0:
    return
  min_id = int(topk_token_ids.min().item())
  max_id = int(topk_token_ids.max().item())
  if min_id < 0 or max_id >= vocab_size:
    raise ValueError(f"topk_token_ids contains out-of-bounds token ID (min={min_id}, max={max_id}, vocab_size={vocab_size})")


class _LinearOutFP32(torch.autograd.Function):
  """BF16/FP16 linear projection emitting FP32 logits via ``torch.mm(..., out_dtype=float32)``.

  PyTorch's ``aten::mm.dtype`` has no built-in autograd derivative, so this custom
  function provides the exact backward pass with zero FP32 weight copies.
  """

  @staticmethod
  def forward(ctx, hidden: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    orig_shape = hidden.shape
    hidden_2d = hidden.reshape(-1, orig_shape[-1]).contiguous()
    ctx.save_for_backward(hidden_2d, weight)
    ctx.orig_shape = orig_shape
    ctx.bias_dtype = bias.dtype if bias is not None else None
    with torch.amp.autocast(device_type="cuda", enabled=False):
      logits = torch.mm(hidden_2d, weight.t(), out_dtype=torch.float32)
      if bias is not None:
        logits = logits + bias.float()
    return logits.reshape(*orig_shape[:-1], weight.shape[0])

  @staticmethod
  def backward(ctx, grad_output: torch.Tensor):
    hidden_2d, weight = ctx.saved_tensors
    grad_2d = grad_output.reshape(-1, weight.shape[0])
    with torch.amp.autocast(device_type="cuda", enabled=False):
      grad_low = grad_2d.to(hidden_2d.dtype).contiguous()
      grad_hidden = torch.mm(grad_low, weight).reshape(ctx.orig_shape) if ctx.needs_input_grad[0] else None
      grad_weight = torch.mm(grad_low.t(), hidden_2d) if ctx.needs_input_grad[1] else None
      grad_bias = grad_2d.float().sum(dim=0).to(ctx.bias_dtype) if (ctx.bias_dtype is not None and ctx.needs_input_grad[2]) else None
    return grad_hidden, grad_weight, grad_bias


def project_lm_head_weight_fp32(
  hidden: torch.Tensor,
  weight: torch.Tensor,
  bias: torch.Tensor | None = None,
) -> torch.Tensor:
  """Project ``hidden`` through ``weight`` into fp32 logits without bf16/fp16 output truncation.

  On CUDA with bf16/fp16 inputs, ``_LinearOutFP32`` keeps Tensor Core execution with zero extra
  weight memory (avoiding a multi-GiB fp32 copy of ``lm_head.weight``).
  On CPU (where ``aten::mm.dtype`` is unavailable), falls back to ``F.linear`` in fp32.
  """
  if hidden.dtype == torch.float32 and weight.dtype == torch.float32 and (bias is None or bias.dtype == torch.float32):
    with torch.amp.autocast(device_type=hidden.device.type, enabled=False) if hidden.device.type in ("cuda", "cpu") else contextlib.nullcontext():
      return torch.nn.functional.linear(hidden, weight, bias)
  if (
    hidden.is_cuda
    and weight.is_cuda
    and hidden.device == weight.device
    and (bias is None or bias.device == hidden.device)
    and not hasattr(hidden, "_local_tensor")
    and not hasattr(weight, "_local_tensor")
    and hidden.dtype == weight.dtype
    and hidden.dtype in (torch.bfloat16, torch.float16)
  ):
    return _LinearOutFP32.apply(hidden, weight, bias)
  amp_ctx = torch.amp.autocast(device_type=hidden.device.type, enabled=False) if hidden.device.type in ("cuda", "cpu") else contextlib.nullcontext()
  with amp_ctx:
    return torch.nn.functional.linear(hidden.float(), weight.float(), bias.float() if bias is not None else None)


def _has_module_hooks(module: torch.nn.Module) -> bool:
  return bool(
    module._forward_pre_hooks
    or module._forward_hooks
    or module._backward_pre_hooks
    or module._backward_hooks
    or getattr(module, "_hf_hook", None) is not None
  )


def _is_materialized_linear_on(module: torch.nn.Module, device: torch.device) -> bool:
  return (
    type(module) is torch.nn.Linear
    and not module.weight.is_meta
    and module.weight.device == device
    and (module.bias is None or (not module.bias.is_meta and module.bias.device == device))
  )


def project_lm_head_fp32(head: torch.nn.Module, hidden: torch.Tensor) -> torch.Tensor:
  """Run ``head(hidden)`` and return fp32 logits, avoiding bf16/fp16 truncation for plain or PEFT-LoRA Linear heads."""
  if not isinstance(hidden, torch.Tensor) or _has_module_hooks(head):
    return head(hidden).float()
  if (
    _is_materialized_linear_on(head, hidden.device)
    and hidden.dtype in (torch.bfloat16, torch.float16)
    and hidden.device.type in ("cuda", "cpu")
    and not hasattr(head.weight, "_local_tensor")
    and head.weight.dtype == hidden.dtype
  ):
    return project_lm_head_weight_fp32(hidden, head.weight, head.bias)
  # Handle PEFT LoRA-wrapped untied lm_head (train_unembed=True) without falling back to bf16 base truncation.
  base_layer = getattr(head, "base_layer", None)
  if (
    _is_materialized_linear_on(base_layer, hidden.device)
    and hidden.dtype in (torch.bfloat16, torch.float16)
    and hidden.device.type in ("cuda", "cpu")
    and hasattr(head, "lora_A")
    and hasattr(head, "lora_B")
    and not getattr(head, "merged", False)
    and not getattr(head, "lora_magnitude_vector", None)
    and not _has_module_hooks(base_layer)
  ):
    active_adapters = [] if getattr(head, "disable_adapters", False) else [a for a in getattr(head, "active_adapters", ()) if a in head.lora_A]
    if all(
      not _has_module_hooks(head.lora_A[a])
      and not _has_module_hooks(head.lora_B[a])
      and not head.lora_A[a].weight.is_meta
      and not head.lora_B[a].weight.is_meta
      and head.lora_A[a].weight.device == hidden.device
      and head.lora_B[a].weight.device == hidden.device
      for a in active_adapters
    ):
      logits = project_lm_head_fp32(base_layer, hidden)
      for active_adapter in active_adapters:
        lora_a = head.lora_A[active_adapter]
        lora_b = head.lora_B[active_adapter]
        dropout = head.lora_dropout[active_adapter]
        scaling = head.scaling[active_adapter]
        x = hidden.to(lora_a.weight.dtype)
        logits = logits + lora_b(lora_a(dropout(x))).float() * scaling
      return logits
  return head(hidden).float()


def chunk_target_logprobs(head: torch.nn.Module, softcap: float | None, hidden: torch.Tensor, target_token_ids: torch.Tensor) -> torch.Tensor:
  """logit[target] - logsumexp(logits) for one chunk of positions."""
  # torch_tpu's fused eager mode defers execution and would otherwise fuse every chunk into one program with all logits live.
  if hidden.device.type == "tpu":
    torch.accelerator.synchronize()
  # Project directly to fp32 (avoiding bf16 output truncation) and apply softcap in fp32.
  logits = project_lm_head_fp32(head, hidden)
  if softcap is not None:
    logits = torch.tanh(logits / softcap) * softcap
  return logits.gather(dim=-1, index=target_token_ids.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(logits, dim=-1)


def chunk_target_and_topk_logprobs(
  head: torch.nn.Module,
  softcap: float | None,
  hidden: torch.Tensor,
  target_token_ids: torch.Tensor,
  top_p: float,
  temperature: float,
  topk_token_ids: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor]:
  """Chunked target and optional top-K logprobs with fp32 top-p / temperature replay.

  Callers validate `topk_token_ids` once upfront before chunking so gradient
  checkpointing does not repeat `.item()` device syncs per chunk in forward
  and backward passes.
  """
  # Match chunk_target_logprobs: keep torch_tpu fused eager mode from fusing every chunk into one all-logits program.
  if hidden.device.type == "tpu":
    torch.accelerator.synchronize()
  logits = project_lm_head_fp32(head, hidden)
  if softcap is not None:
    logits = torch.tanh(logits / softcap) * softcap
  if top_p < 1.0 or temperature != 1.0:
    logits = losses.apply_top_p(logits, top_p=top_p, temperature=temperature)
  lse = torch.logsumexp(logits, dim=-1)
  target_lp = logits.gather(dim=-1, index=target_token_ids.unsqueeze(-1)).squeeze(-1) - lse
  if topk_token_ids is None:
    return target_lp, hidden.new_empty((0,))
  topk_lp = logits.gather(dim=-1, index=topk_token_ids) - lse.unsqueeze(-1)
  return target_lp, topk_lp


class BaseTrainerWorker:
  # Rows per output-head chunk in compute_target_logprobs. 1024 rows x a 262k
  # vocab x fp32 is 1 GiB per live copy.
  LOGPROB_CHUNK_TOKENS = 1024
  # Smallest padded sequence length on TPU, where every new shape compiles a new program.
  MIN_LENGTH_BUCKET = 64
  # Whether backward runs collectives that every data-parallel rank must join
  # (FSDP). Such backends need equal pass counts across ranks.
  backward_runs_collectives = False
  # Whether every data-parallel rank runs the same pass shapes (see aligned_passes).
  aligned_shapes = False

  def __init__(self, stability_store: StabilityStore | None = None):
    self.tokenizer: PreTrainedTokenizerBase | None = None
    self.device = resolve_device()
    self.last_token_budget: int | None = None
    # What the last save moved, for the op record: a sparse delta's density and size, or empty for a full checkpoint.
    self.last_save_metrics: dict[str, float] = {}
    self._stability_store: StabilityStore | None = stability_store

  def is_ready(self) -> bool:
    """Whether a model is loaded and the worker can serve requests. The
    request processor announces this to the API server, which shows it to
    clients as the worker's state."""
    return False

  def forward_backward(
    self,
    model: PreTrainedModel,
    data: list[Datum],
    loss_fn: str,
    loss_config: dict | None = None,
    forward_only: bool = False,
  ) -> dict[str, Any]:
    """Run a forward/backward pass on model and return Tinker-shaped loss outputs.

    With ``forward_only`` (TrainingClient.forward) the pass runs without
    autograd and in eval mode, and no gradient is accumulated: the cookbook's
    NLL evaluator calls it on held-out data right before a training step, so
    a backward here would fold the test set into the next optim_step.
    """
    loss_fn_outputs: list[dict[str, Any] | None] = [None] * len(data)

    if forward_only:
      model.eval()
    else:
      model.train()

    with torch.set_grad_enabled(not forward_only):
      total_loss = self._run_batches(model, data, loss_fn, loss_config, forward_only, loss_fn_outputs)
    return self._finish(data, loss_fn_outputs, total_loss)

  # Data-parallel sharding hooks. By default every rank runs every datum; a
  # backend that reduces gradients across a DP group overrides these with it.

  def shard_rank(self) -> int:
    return 0

  def shard_count(self) -> int:
    return 1

  def shard_all_reduce_max(self, value: int) -> int:
    return value

  def shard_all_reduce_sum(self, value: float) -> float:
    return value

  def shard_all_gather_object(self, value: Any) -> list[Any]:
    return [value]

  def loss_scale(self) -> float:
    """Factor on each real pass's loss before backward. The shard count undoes FSDP's gradient mean."""
    return float(self.shard_count())

  def plan_passes(self, data: list[Datum], token_budget: int) -> list[TrainingPass]:
    """This rank's passes over the request.

    By default each rank batches a round-robin shard of the datums on its own.
    When backward runs collectives, short ranks add filler passes so every rank
    makes the same number of backward calls.
    """
    if self.aligned_shapes:
      return self.aligned_passes(data, token_budget)
    shard_count = self.shard_count()
    local_indices = shard_datum_indices(len(data), self.shard_rank(), shard_count)
    local_data = [data[idx] for idx in local_indices]
    passes = [
      TrainingPass(indices=[local_indices[pos] for pos, _ in batch], data=[datum for _, datum in batch])
      for batch in self.make_training_batches(local_data, token_budget)
    ]
    if shard_count > 1 and self.backward_runs_collectives:
      filler_passes = self.shard_all_reduce_max(len(passes)) - len(passes)
      filler = local_data[0] if local_data else data[0]
      passes.extend([TrainingPass(indices=[], data=[filler], filler=True)] * filler_passes)
    return passes

  def aligned_passes(self, data: list[Datum], token_budget: int) -> list[TrainingPass]:
    """Passes cut from one plan over the whole request, the same on every rank.

    Every rank takes the smallest token budget across the shard group so per-device
    free memory differences on CUDA cannot diverge the plan. Each planned batch is
    split ``batch[rank::count]`` and padded to the same rows and widths on every
    rank, so all ranks run identical shapes.
    """
    count, rank = self.shard_count(), self.shard_rank()
    if count > 1:
      token_budget = min(self.shard_all_gather_object(token_budget))
    passes = []
    for batch in self.make_training_batches(data, token_budget * count):
      mine = batch[rank::count]
      inputs = [len(d.model_input) for _, d in batch]
      targets = [min(len(d.model_input), len(d.loss_fn_inputs["target_tokens"].data)) for _, d in batch]
      per_rank = -(-len(batch) // count)
      rows = self.bucket_size(per_rank) if self.shape_bucketing_enabled() else per_rank
      passes.append(
        TrainingPass(
          indices=[i for i, _ in mine],
          data=[d for _, d in mine],
          rows=rows,
          input_width=self.padded_length(inputs),
          target_width=self.padded_length(targets),
        )
      )
    return passes

  def _run_batches(
    self,
    model: PreTrainedModel,
    data: list[Datum],
    loss_fn: str,
    loss_config: dict | None,
    forward_only: bool,
    loss_fn_outputs: list[dict[str, Any] | None],
  ) -> float:
    """Run this rank's planned passes, fill ``loss_fn_outputs`` in place, and return the summed loss.

    Each pass is padded with zero-weight rows to its planned row count (by
    default its bucketed size) and to its planned widths. Filler passes run
    with a zero loss scale and add nothing to the loss.
    """
    off_policy_cfg = losses.parse_loss_config(loss_fn, loss_config)
    has_old_logprobs = False
    if loss_fn == "stable_reinforce" and data:
      with_lp = ["logprobs" in datum.loss_fn_inputs for datum in data]
      if any(with_lp) and not all(with_lp):
        raise ValueError("All datums in a stable_reinforce request must consistently include or omit 'logprobs'")
      has_old_logprobs = with_lp[0]
      if not has_old_logprobs and (off_policy_cfg.uses_mis or off_policy_cfg.tis_rho_max is not None or off_policy_cfg.kl_coeff > 0.0):
        raise ValueError("mis_rho_min, mis_rho_max, tis_rho_max, and kl_coeff require 'logprobs' in loss_fn_inputs")

    shard_count = self.shard_count()
    token_budget = self.train_token_budget(model)
    passes = self.plan_passes(data, token_budget)
    if token_budget != self.last_token_budget:
      real_passes = [p for p in passes if not p.filler]
      sequences = sum(len(p.indices) for p in real_passes)
      print(f"[trainer] token budget per pass: {token_budget or 'one sequence'}; {sequences} sequences in {len(real_passes)} passes")
      self.last_token_budget = token_budget

    total_loss = 0.0
    for training_pass in passes:
      rows = training_pass.rows
      if rows is None:
        rows = self.bucket_size(len(training_pass.data)) if self.shape_bucketing_enabled() else len(training_pass.data)
      real_rows = len(training_pass.data)
      batch_data = training_pass.data + [self.padding_datum() for _ in range(rows - real_rows)]

      input_ids, attention_mask, input_lengths = self.pad_model_inputs(batch_data, training_pass.input_width)
      target_token_ids, weights, lengths = self.pad_targets_and_weights(batch_data, input_lengths, training_pass.target_width)
      width = weights.shape[1]

      topk_token_ids: torch.Tensor | None = None
      sampler_topk_logprobs: torch.Tensor | None = None
      trainer_topk_logprobs: torch.Tensor | None = None
      if off_policy_cfg.score_centering:
        topk_token_ids, sampler_topk_logprobs = self.pad_topk_inputs(batch_data, lengths, weights, real_rows=real_rows)

      if off_policy_cfg.uses_logit_replay or off_policy_cfg.score_centering:
        target_logprobs, trainer_topk_logprobs = self.compute_target_and_topk_logprobs(
          model,
          input_ids,
          attention_mask,
          target_token_ids,
          top_p=off_policy_cfg.top_p,
          temperature=off_policy_cfg.temperature,
          topk_token_ids=topk_token_ids,
        )
      else:
        target_logprobs = self.compute_target_logprobs(model, input_ids, attention_mask, target_token_ids)

      match loss_fn:
        case "cross_entropy":
          elementwise_loss = losses.cross_entropy_loss(target_logprobs, weights)
        case "stable_reinforce":
          advantages = self.pad_sequences([datum.loss_fn_inputs["advantages"].data for datum in batch_data], lengths, torch.float32, width=width)
          old_logprobs = (
            self.pad_sequences([datum.loss_fn_inputs["logprobs"].data for datum in batch_data], lengths, torch.float32, width=width)
            if has_old_logprobs
            else None
          )
          elementwise_loss = losses.stable_reinforce_loss(
            target_logprobs,
            weights,
            advantages,
            off_policy_cfg,
            old_logprobs=old_logprobs,
            trainer_topk_logprobs=trainer_topk_logprobs,
            sampler_topk_logprobs=sampler_topk_logprobs,
          )
        case "importance_sampling":
          old_logprobs = self.pad_sequences([datum.loss_fn_inputs["logprobs"].data for datum in batch_data], lengths, torch.float32, width=width)
          advantages = self.pad_sequences([datum.loss_fn_inputs["advantages"].data for datum in batch_data], lengths, torch.float32, width=width)
          elementwise_loss = losses.importance_sampling_loss(
            target_logprobs,
            weights,
            old_logprobs,
            advantages,
            off_policy_cfg,
            trainer_topk_logprobs=trainer_topk_logprobs,
            sampler_topk_logprobs=sampler_topk_logprobs,
          )
        case "ppo":
          old_logprobs = self.pad_sequences([datum.loss_fn_inputs["logprobs"].data for datum in batch_data], lengths, torch.float32, width=width)
          advantages = self.pad_sequences([datum.loss_fn_inputs["advantages"].data for datum in batch_data], lengths, torch.float32, width=width)
          elementwise_loss = losses.ppo_loss(
            target_logprobs,
            weights,
            old_logprobs,
            advantages,
            off_policy_cfg,
          )
        case _:
          raise NotImplementedError(f"Loss {loss_fn} not supported")

      per_datum_loss = elementwise_loss.sum(dim=1)
      loss = per_datum_loss.sum()
      if not forward_only:
        (loss * (0.0 if training_pass.filler else self.loss_scale())).backward()
      if not training_pass.filler:
        total_loss += loss.item()

      detached_logprobs = target_logprobs.detach().cpu()
      for row, original_idx in enumerate(training_pass.indices):
        row_len = lengths[row]
        logprobs_list = detached_logprobs[row, :row_len].tolist()
        logprobs_list = [max(l, -9999.0) if not math.isinf(l) else (-9999.0 if l < 0 else 9999.0) for l in logprobs_list]
        loss_fn_outputs[original_idx] = {"logprobs": {"data": logprobs_list, "dtype": "float32", "shape": [len(logprobs_list)]}}

    if shard_count > 1:
      total_loss = self.shard_all_reduce_sum(total_loss)
      for part in self.shard_all_gather_object({idx: loss_fn_outputs[idx] for p in passes for idx in p.indices}):
        for idx, output in part.items():
          loss_fn_outputs[idx] = output
    return total_loss

  def _finish(self, data: list[Datum], loss_fn_outputs: list[dict[str, Any] | None], total_loss: float) -> dict[str, Any]:
    mean_loss = total_loss / max(1, len(data))
    completed_loss_fn_outputs = []
    for output in loss_fn_outputs:
      if output is None:
        raise RuntimeError("forward_backward did not produce one loss_fn_output per input datum")
      completed_loss_fn_outputs.append(output)

    return {
      "metrics": self.sanitize_metrics({"loss:mean": mean_loss, "loss:sum": total_loss}),
      "loss_fn_outputs": completed_loss_fn_outputs,
      "loss_fn_output_type": "ArrayRecord",
    }

  # Upper bound for the automatic budget. Past it, passes stop getting faster
  # and use more memory.
  AUTO_TOKEN_BUDGET_CEILING = 16384
  # Share of the free device memory the automatic budget may fill.
  AUTO_TOKEN_BUDGET_MEMORY_SHARE = 0.5
  # Activation bytes per token as a multiple of one hidden vector per layer,
  # which is what gradient checkpointing keeps. The rest covers the layer being
  # recomputed in backward, plus a margin.
  ACTIVATION_BYTES_FACTOR = 6

  def train_token_budget(self, model: PreTrainedModel) -> int:
    """Padded tokens per forward/backward pass. OPEN_RL_TRAIN_TOKEN_BUDGET is
    used as given when it is a number (0 = one sequence per pass); unset or
    `auto` takes the smaller of the ceiling and what fits in free memory."""
    raw = os.getenv("OPEN_RL_TRAIN_TOKEN_BUDGET", "auto").strip().lower()
    if raw not in ("", "auto"):
      return int(raw)
    return min(self.AUTO_TOKEN_BUDGET_CEILING, self.memory_token_cap(model))

  def memory_token_cap(self, model: PreTrainedModel) -> int:
    """Tokens whose activations fit in a share of the free device memory.

    Free memory is read at each call: a time-sliced worker holds the device
    while it trains, and its partner's memory is released by then. Memory the
    caching allocator holds but does not use counts as free.
    """
    if self.device.type != "cuda":
      return self.AUTO_TOKEN_BUDGET_CEILING
    text_config = model.config.get_text_config()
    token_bytes = text_config.num_hidden_layers * text_config.hidden_size * model.dtype.itemsize * self.ACTIVATION_BYTES_FACTOR
    free_bytes, _ = torch.cuda.mem_get_info(self.device)
    free_bytes += torch.cuda.memory_reserved(self.device) - torch.cuda.memory_allocated(self.device)
    return int(free_bytes * self.AUTO_TOKEN_BUDGET_MEMORY_SHARE / token_bytes)

  def make_training_batches(self, data: list[Datum], token_budget: int) -> list[list[tuple[int, Datum]]]:
    """Group examples for the single padded forward/backward path. A budget of
    0 runs one example per pass."""
    if len(data) <= 1:
      return [[(idx, datum)] for idx, datum in enumerate(data)]

    if token_budget <= 0:
      return [[(idx, datum)] for idx, datum in enumerate(data)]

    ordered_data = sorted(enumerate(data), key=lambda item: len(item[1].model_input))
    batches: list[list[tuple[int, Datum]]] = []
    batch: list[tuple[int, Datum]] = []
    batch_max_len = 0
    batch_tokens = 0
    bucketing = self.shape_bucketing_enabled()

    for item in ordered_data:
      length = len(item[1].model_input)
      next_max_len = max(batch_max_len, length)
      next_size = len(batch) + 1
      next_padded_tokens = next_max_len * next_size
      # The padding share is judged on the real shape; bucketing pads on top of it.
      over_padding = next_padded_tokens - (batch_tokens + length) > MAX_PADDING_SHARE * next_padded_tokens
      if bucketing:
        # Cost the padded shape the batch will run at.
        next_padded_tokens = self.bucket_size(next_max_len, self.MIN_LENGTH_BUCKET) * self.bucket_size(next_size)
      over_token_budget = next_padded_tokens > token_budget

      if batch and (over_token_budget or over_padding):
        batches.append(batch)
        batch = []
        batch_max_len = 0
        batch_tokens = 0

      batch.append(item)
      batch_max_len = max(batch_max_len, length)
      batch_tokens += length

    if batch:
      batches.append(batch)

    return batches

  def shape_bucketing_enabled(self) -> bool:
    """Pad batches to power-of-two shapes on TPU, so XLA compiles a bounded set of programs."""
    return self.device.type == "tpu"

  @staticmethod
  def bucket_size(value: int, minimum: int = 1) -> int:
    """Round value up to the next power-of-two multiple of minimum."""
    bucket = minimum
    while bucket < value:
      bucket *= 2
    return bucket

  @staticmethod
  def padding_datum() -> Datum:
    """Return a one-token datum with zero loss weight, used to pad a batch to its bucketed row count."""
    return Datum(
      model_input=[0],
      loss_fn_inputs={"target_tokens": {"data": [0]}, "weights": {"data": [0.0]}, "logprobs": {"data": [0.0]}, "advantages": {"data": [0.0]}},
    )

  def padded_length(self, lengths: list[int]) -> int:
    """Return max(lengths), rounded up to a length bucket when bucketing."""
    if self.shape_bucketing_enabled():
      return self.bucket_size(max(lengths), self.MIN_LENGTH_BUCKET)
    return max(lengths)

  def pad_sequences(
    self,
    sequences: list[list[int] | list[float]],
    lengths: list[int],
    dtype: torch.dtype,
    pad_value: int | float = 0,
    width: int | None = None,
  ) -> torch.Tensor:
    """Return padded values with shape [batch, width or max(lengths)].

    Padded on the host and moved in one copy. A per-row write into a device
    tensor is a device kernel shaped by that row's length, and on TPU every new
    shape compiles a program that stays in memory for the life of the process.
    """
    width = width or max(lengths)
    rows = [list(sequence[: lengths[row]]) + [pad_value] * (width - lengths[row]) for row, sequence in enumerate(sequences)]
    return torch.tensor(rows, dtype=dtype).to(self.device)

  def pad_model_inputs(
    self,
    data: list[Datum],
    width: int | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Return input_ids and attention_mask with shape [batch, width or the padded input length]."""
    pad_token_id = self.tokenizer.pad_token_id if self.tokenizer and self.tokenizer.pad_token_id is not None else 0
    input_lengths = [len(datum.model_input) for datum in data]
    max_input_len = width if width is not None else self.padded_length(input_lengths)

    input_ids = self.pad_sequences([datum.model_input for datum in data], input_lengths, torch.long, pad_token_id, width=max_input_len)
    mask_rows = [[1] * input_len + [0] * (max_input_len - input_len) for input_len in input_lengths]
    attention_mask = torch.tensor(mask_rows, dtype=torch.long).to(self.device)

    return input_ids, attention_mask, input_lengths

  def pad_targets_and_weights(
    self,
    data: list[Datum],
    input_lengths: list[int],
    width: int | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Return target_token_ids and weights with shape [batch, width or the padded target length]."""
    batch_size = len(data)
    target_lengths = [len(datum.loss_fn_inputs["target_tokens"].data) for datum in data]
    lengths = [min(input_lengths[row], target_lengths[row]) for row in range(batch_size)]
    if width is None:
      width = self.padded_length(lengths)
    target_token_ids = self.pad_sequences([datum.loss_fn_inputs["target_tokens"].data for datum in data], lengths, torch.long, width=width)
    weight_sequences = [
      datum.loss_fn_inputs["weights"].data if "weights" in datum.loss_fn_inputs else [1.0] * target_lengths[row] for row, datum in enumerate(data)
    ]
    weights = self.pad_sequences(weight_sequences, lengths, torch.float32, width=width)

    return target_token_ids, weights, lengths

  def _get_stability_store(self) -> StabilityStore:
    if self._stability_store is None:
      store = get_stability_store(require_remote=False)
      assert store is not None
      self._stability_store = store
    return self._stability_store

  def _load_topk_blobs(self, sequence_ids: list[str]) -> dict[str, bytes]:
    """Fetch top-K binary blobs from the configured stability store."""
    return self._get_stability_store().get(sequence_ids)

  def _unpack_blob_tensors(self, raw: bytes) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    """Unpack a binary top-K blob into CPU tensors so padding stays host-side."""
    ids_bytes, lps_bytes, k, length = unpack_topk_blob(raw)
    if length == 0 or k == 0:
      return (
        torch.zeros((0, k), dtype=torch.long),
        torch.full((0, k), TOPK_MASK_LOGPROB, dtype=torch.float32),
        k,
        0,
      )
    ids_arr = array("i")
    ids_arr.frombytes(ids_bytes)
    lps_arr = array("f")
    lps_arr.frombytes(lps_bytes)
    if sys.byteorder != "little":
      ids_arr.byteswap()
      lps_arr.byteswap()
    ids_t = torch.tensor(ids_arr, dtype=torch.long).reshape(length, k)
    lps_t = torch.tensor(lps_arr, dtype=torch.float32).reshape(length, k)
    return ids_t, lps_t, k, length

  def pad_topk_inputs(
    self,
    data: list[Datum],
    lengths: list[int],
    weights: torch.Tensor,
    real_rows: int | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(topk_token_ids [B, max_len, K], topk_logprobs [B, max_len, K])` for Score Centering.

    Supports inline `topk_token_ids`/`topk_logprobs` tensors as well as server-cached top-K blobs
    referenced via Tinker 0.41.0 `loss_fn_input_spans` or `topk_sequence_id`. Unpacks and assembles
    on the host and moves to ``self.device`` in one copy per tensor so TPU shape bucketing does not
    compile a kernel per row or span length. Trailing rows past ``real_rows`` (from
    ``padding_datum()``) are left zero-filled and masked.
    """
    batch_size = len(data)
    num_real = batch_size if real_rows is None else min(real_rows, batch_size)
    max_len = weights.shape[1]

    # Pass 1: validate every real datum and collect all cache sequence IDs upfront.
    inline_entries: dict[int, tuple[torch.Tensor, torch.Tensor, int]] = {}
    span_entries: dict[int, list[tuple[str, int, int, int]]] = {}
    seq_id_entries: dict[int, tuple[str, int]] = {}
    needed_seq_ids: list[str] = []
    max_k = 0

    for row in range(num_real):
      datum = data[row]
      length = lengths[row]
      ids_td = datum.loss_fn_inputs.get("topk_token_ids")
      lps_td = datum.loss_fn_inputs.get("topk_logprobs")
      if ids_td is not None or lps_td is not None:
        if ids_td is None or lps_td is None:
          raise ValueError("Score Centering requires both 'topk_token_ids' and 'topk_logprobs' in loss_fn_inputs")
        if ids_td.shape is not None:
          if len(ids_td.shape) != 2:
            raise ValueError(f"topk_token_ids must be 2D [T, K], got shape {ids_td.shape}")
          t_rows, k = int(ids_td.shape[0]), int(ids_td.shape[1])
        elif length > 0 and len(ids_td.data) % length == 0:
          t_rows, k = length, len(ids_td.data) // length
        else:
          raise ValueError(f"Cannot infer [T, K] shape for topk_token_ids with {len(ids_td.data)} elements and length {length}")
        if lps_td.shape is not None and (len(lps_td.shape) != 2 or int(lps_td.shape[0]) != t_rows or int(lps_td.shape[1]) != k):
          raise ValueError(f"topk_logprobs shape {lps_td.shape} does not match topk_token_ids shape [{t_rows}, {k}]")
        if len(ids_td.data) != t_rows * k or len(lps_td.data) != t_rows * k:
          raise ValueError(f"topk tensor element count mismatch for shape [{t_rows}, {k}]")
        if t_rows > length:
          raise ValueError(f"topk_token_ids has {t_rows} rows, exceeding sequence length {length}")
        ids_t = torch.tensor(ids_td.data, dtype=torch.long).reshape(t_rows, k)
        lps_t = torch.tensor(lps_td.data, dtype=torch.float32).reshape(t_rows, k)
        inline_entries[row] = (ids_t, lps_t, k)
        max_k = max(max_k, k)
      elif datum.loss_fn_input_spans is not None:
        if not isinstance(datum.loss_fn_input_spans, list) or not datum.loss_fn_input_spans:
          raise ValueError("loss_fn_input_spans must be a non-empty list of provenance spans")
        cursor = 0
        row_spans: list[tuple[str, int, int, int]] = []
        for span in datum.loss_fn_input_spans:
          if not isinstance(span, dict):
            raise ValueError(f"Invalid provenance span: {span!r}")
          span_type = span.get("type")
          if span_type not in ("sampled_tokens", "prompt_tokens"):
            raise ValueError(f"Unknown provenance span type: {span_type!r}")
          span_len = int(span.get("length", -1))
          span_off = int(span.get("offset", -1))
          if span_len < 0 or span_off < 0:
            raise ValueError(f"Provenance span offset ({span_off}) and length ({span_len}) must be >= 0")
          if cursor + span_len > length:
            raise ValueError(f"loss_fn_input_spans total length ({cursor + span_len}) exceeds sequence length ({length})")
          if span_type == "sampled_tokens" and span_len > 0:
            seq_id = span.get("sequence_id")
            if not isinstance(seq_id, str) or not seq_id:
              raise ValueError("sampled_tokens provenance span requires a non-empty sequence_id")
            validate_sequence_id(seq_id)
            row_spans.append((seq_id, span_off, span_len, cursor))
            needed_seq_ids.append(seq_id)
          cursor += span_len
        span_entries[row] = row_spans
      elif datum.topk_sequence_id is not None:
        seq_id = validate_sequence_id(datum.topk_sequence_id)
        if datum.topk_offset < 0:
          raise ValueError(f"topk_offset must be >= 0, got {datum.topk_offset}")
        seq_id_entries[row] = (seq_id, int(datum.topk_offset))
        needed_seq_ids.append(seq_id)
      else:
        raise ValueError("Score Centering requires inline 'topk_token_ids'/'topk_logprobs' or 'loss_fn_input_spans'/'topk_sequence_id'")

    # Fetch and unpack any cached blobs in one batched pass.
    unpacked_blobs: dict[str, tuple[torch.Tensor, torch.Tensor, int, int]] = {}
    if needed_seq_ids:
      raw_blobs = self._load_topk_blobs(needed_seq_ids)
      for seq_id in dict.fromkeys(needed_seq_ids):
        raw = raw_blobs.get(seq_id)
        if raw is None:
          raise ValueError(f"Missing top-K cache entry for sequence_id={seq_id!r}")
        ids_t, lps_t, k, blob_len = self._unpack_blob_tensors(raw)
        unpacked_blobs[seq_id] = (ids_t, lps_t, k, blob_len)
        max_k = max(max_k, k)

    if num_real > 0 and max_k == 0:
      raise ValueError("Score Centering requires top-K width K > 0")
    if max_k == 0:
      max_k = 1

    # Pass 2: assemble padded [B, max_len, max_k] tensors on the host and move once to self.device.
    padded_ids = torch.zeros((batch_size, max_len, max_k), dtype=torch.long)
    padded_lps = torch.full((batch_size, max_len, max_k), TOPK_MASK_LOGPROB, dtype=torch.float32)
    for row in range(num_real):
      length = lengths[row]
      if row in inline_entries:
        ids_t, lps_t, k = inline_entries[row]
        t_rows = ids_t.shape[0]
        if t_rows == 0 or k == 0:
          continue
        offset = length - t_rows if t_rows < length else 0
        padded_ids[row, offset : offset + t_rows, :k] = ids_t
        padded_lps[row, offset : offset + t_rows, :k] = lps_t
      elif row in span_entries:
        for seq_id, span_off, span_len, start_pos in span_entries[row]:
          ids_t, lps_t, k, blob_len = unpacked_blobs[seq_id]
          if span_off + span_len > blob_len:
            raise ValueError(f"Provenance span [{span_off}:{span_off + span_len}) exceeds cached top-K length {blob_len} for sequence_id={seq_id!r}")
          padded_ids[row, start_pos : start_pos + span_len, :k] = ids_t[span_off : span_off + span_len]
          padded_lps[row, start_pos : start_pos + span_len, :k] = lps_t[span_off : span_off + span_len]
      elif row in seq_id_entries:
        seq_id, seq_off = seq_id_entries[row]
        ids_t, lps_t, k, blob_len = unpacked_blobs[seq_id]
        if seq_off > blob_len:
          raise ValueError(f"topk_offset {seq_off} exceeds cached top-K length {blob_len} for sequence_id={seq_id!r}")
        t_rows = blob_len - seq_off
        if t_rows > length:
          raise ValueError(f"Cached top-K for {seq_id!r} has {t_rows} rows, exceeding sequence length {length}")
        if t_rows > 0 and k > 0:
          offset = length - t_rows if t_rows < length else 0
          padded_ids[row, offset : offset + t_rows, :k] = ids_t[seq_off:blob_len]
          padded_lps[row, offset : offset + t_rows, :k] = lps_t[seq_off:blob_len]
    return padded_ids.to(self.device), padded_lps.to(self.device)

  def compute_target_logprobs(
    self,
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    target_token_ids: torch.Tensor,
  ) -> torch.Tensor:
    """Return selected target logprobs with shape [batch, max_target_len].

    The model returns its final hidden states instead of logits for every
    position. The output head and logsumexp then run on LOGPROB_CHUNK_TOKENS
    positions at a time under activation checkpointing, so the full
    [tokens x vocab] logits are never held at once and loss memory scales with
    the chunk size instead of the batch.
    """
    batch_size, target_len = target_token_ids.shape
    outputs = model(input_ids, attention_mask=attention_mask, use_cache=False, logits_to_keep=1, output_hidden_states=True, return_dict=True)
    hidden = outputs.hidden_states[-1][:, :target_len].reshape(batch_size * target_len, -1)
    targets = target_token_ids.reshape(-1)
    head = model.get_output_embeddings()
    # Gemma caps its logits after the output head; other models leave this unset.
    softcap = getattr(model.config.get_text_config(), "final_logit_softcapping", None)
    size = self.LOGPROB_CHUNK_TOKENS
    chunks = [
      checkpoint(chunk_target_logprobs, head, softcap, hidden[start : start + size], targets[start : start + size], use_reentrant=False)
      for start in range(0, hidden.shape[0], size)
    ]
    return torch.cat(chunks).reshape(batch_size, target_len)

  def compute_target_and_topk_logprobs(
    self,
    model: PreTrainedModel,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    target_token_ids: torch.Tensor,
    *,
    top_p: float = 1.0,
    temperature: float = 1.0,
    topk_token_ids: torch.Tensor | None = None,
  ) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return `(target_logprobs [B, T], topk_logprobs [B, T, K] | None)` with fp32 top-p / temperature replay."""
    batch_size, target_len = target_token_ids.shape
    head = model.get_output_embeddings()
    if topk_token_ids is not None:
      weight = getattr(head, "weight", None)
      vocab_size = (
        int(weight.shape[0])
        if weight is not None
        else getattr(head, "out_features", None) or getattr(model.config.get_text_config(), "vocab_size", None)
      )
      if vocab_size is not None:
        validate_topk_token_ids(topk_token_ids, int(vocab_size))
    outputs = model(input_ids, attention_mask=attention_mask, use_cache=False, logits_to_keep=1, output_hidden_states=True, return_dict=True)
    hidden = outputs.hidden_states[-1][:, :target_len].reshape(batch_size * target_len, -1)
    targets = target_token_ids.reshape(-1)
    flat_topk = topk_token_ids.reshape(batch_size * target_len, -1) if topk_token_ids is not None else None
    softcap = getattr(model.config.get_text_config(), "final_logit_softcapping", None)
    size = self.LOGPROB_CHUNK_TOKENS
    target_chunks: list[torch.Tensor] = []
    topk_chunks: list[torch.Tensor] = []
    for start in range(0, hidden.shape[0], size):
      h_chunk = hidden[start : start + size]
      t_chunk = targets[start : start + size]
      k_chunk = flat_topk[start : start + size] if flat_topk is not None else None
      if torch.is_grad_enabled():
        t_lp, k_lp = checkpoint(chunk_target_and_topk_logprobs, head, softcap, h_chunk, t_chunk, top_p, temperature, k_chunk, use_reentrant=False)
      else:
        t_lp, k_lp = chunk_target_and_topk_logprobs(head, softcap, h_chunk, t_chunk, top_p, temperature, k_chunk)
      target_chunks.append(t_lp)
      if flat_topk is not None:
        topk_chunks.append(k_lp)
    target_logprobs = torch.cat(target_chunks).reshape(batch_size, target_len)
    if flat_topk is None:
      return target_logprobs, None
    return target_logprobs, torch.cat(topk_chunks).reshape(batch_size, target_len, topk_token_ids.shape[-1])

  def generate(
    self,
    model: PreTrainedModel,
    prompt_tokens: list[int],
    max_tokens: int,
    num_samples: int = 1,
    temperature: float = 0.0,
    include_prompt_logprobs: bool = False,
    top_p: float = 1.0,
    top_k: int = -1,
    topk_sample_logprobs: int = 0,
  ) -> dict[str, Any]:
    """Generate completions from model."""
    model.eval()

    input_tensor = torch.tensor([prompt_tokens], dtype=torch.long, device=self.device)
    do_sample = (num_samples > 1) or (temperature and temperature > 0.0)
    prompt_logprobs = self.prompt_logprobs(model, input_tensor) if include_prompt_logprobs else None

    with torch.no_grad():
      attention_mask = torch.ones_like(input_tensor)
      outputs = model.generate(
        input_tensor,
        attention_mask=attention_mask,
        max_new_tokens=max_tokens,
        pad_token_id=self.tokenizer.pad_token_id or self.tokenizer.eos_token_id,
        do_sample=do_sample,
        temperature=temperature if do_sample else None,
        top_p=top_p if (do_sample and 0.0 < top_p < 1.0) else None,
        top_k=top_k if (do_sample and top_k > 0) else None,
        num_return_sequences=num_samples,
        output_scores=True,
        return_dict_in_generate=True,
      )

    sequences_out = []
    for seq_idx in range(num_samples):
      gen_sequences = outputs.sequences[seq_idx]
      generated_tokens = gen_sequences[len(prompt_tokens) :].cpu().tolist()

      logprobs = []
      topk_logprobs: list[list[tuple[int, float]]] | None = [] if topk_sample_logprobs > 0 else None
      actual_topk_k = 0
      for token_step_idx in range(len(generated_tokens)):
        score_tensor = outputs.scores[token_step_idx]
        logprob_dist = torch.nn.functional.log_softmax(score_tensor[seq_idx].float(), dim=-1)
        token_id = generated_tokens[token_step_idx]
        logprob = logprob_dist[token_id].item()
        logprobs.append(self.sanitize_float(logprob))
        if topk_logprobs is not None:
          k = min(int(topk_sample_logprobs), int(logprob_dist.shape[-1]))
          actual_topk_k = k
          vals, idxs = torch.topk(logprob_dist, k=k, dim=-1)
          topk_logprobs.append([(int(tid), self.sanitize_float(float(lp))) for tid, lp in zip(idxs.cpu().tolist(), vals.cpu().tolist(), strict=True)])

      seq_entry: dict[str, Any] = {"tokens": generated_tokens, "logprobs": logprobs, "stop_reason": "stop"}
      if topk_logprobs is not None:
        seq_entry["topk_logprobs"] = topk_logprobs
        seq_entry["topk_k"] = actual_topk_k
      sequences_out.append(seq_entry)

    result = {"sequences": sequences_out}
    if prompt_logprobs is not None:
      result["prompt_logprobs"] = prompt_logprobs
    return result

  def prompt_logprobs(self, model: PreTrainedModel, input_tensor: torch.Tensor) -> list[float | None]:
    with torch.no_grad():
      attention_mask = torch.ones_like(input_tensor)
      outputs = model(input_tensor, attention_mask=attention_mask)
      logprob_dist = torch.nn.functional.log_softmax(outputs.logits[0, :-1].float(), dim=-1)

    prompt_tokens = input_tensor[0].tolist()
    prompt_logprobs: list[float | None] = [None]
    for token_idx, token_id in enumerate(prompt_tokens[1:]):
      logprob = logprob_dist[token_idx, token_id].item()
      prompt_logprobs.append(self.sanitize_float(logprob))

    return prompt_logprobs

  def sanitize_metrics(self, metrics: dict[str, float]) -> dict[str, float]:
    """The metrics with NaN and infinity replaced, for JSON. Telemetry gets the names of the replaced ones first."""
    telemetry.nonfinite(name for name, value in metrics.items() if not math.isfinite(value))
    return {name: self.sanitize_float(value) for name, value in metrics.items()}

  def sanitize_float(self, val: float) -> float:
    if math.isinf(val):
      return -9999.0 if val < 0 else 9999.0
    if math.isnan(val):
      return 0.0
    return val
