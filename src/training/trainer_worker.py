# Shared trainer worker logic for causal-LM forward/backward and generation.

import math
import os
from dataclasses import dataclass
from typing import Any

import torch
from torch.utils.checkpoint import checkpoint
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from server import telemetry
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


def chunk_target_logprobs(head: torch.nn.Module, softcap: float | None, hidden: torch.Tensor, target_token_ids: torch.Tensor) -> torch.Tensor:
  """logit[target] - logsumexp(logits) for one chunk of positions."""
  logits = head(hidden)
  if softcap is not None:
    logits = torch.tanh(logits / softcap) * softcap
  # fp32 for an accurate logsumexp over a large vocab; this copy is only chunk-sized.
  logits = logits.float()
  return logits.gather(dim=-1, index=target_token_ids.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(logits, dim=-1)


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

  def __init__(self):
    self.tokenizer: PreTrainedTokenizerBase | None = None
    self.device = resolve_device()
    self.last_token_budget: int | None = None
    # What the last save moved, for the op record: a sparse delta's density and size, or empty for a full checkpoint.
    self.last_save_metrics: dict[str, float] = {}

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

    Each planned batch is split ``batch[rank::count]`` and padded to the same
    rows and widths on every rank, so all ranks run identical shapes.
    """
    count, rank = self.shard_count(), self.shard_rank()
    passes = []
    for batch in self.make_training_batches(data, token_budget * count):
      mine = batch[rank::count]
      inputs = [len(d.model_input) for _, d in batch]
      targets = [min(len(d.model_input), len(d.loss_fn_inputs["target_tokens"].data)) for _, d in batch]
      passes.append(
        TrainingPass(
          indices=[i for i, _ in mine],
          data=[d for _, d in mine],
          rows=self.bucket_size(-(-len(batch) // count)),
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
      batch_data = training_pass.data + [self.padding_datum() for _ in range(rows - len(training_pass.data))]

      input_ids, attention_mask, input_lengths = self.pad_model_inputs(batch_data, training_pass.input_width)
      target_token_ids, weights, lengths = self.pad_targets_and_weights(batch_data, input_lengths, training_pass.target_width)
      width = weights.shape[1]
      target_logprobs = self.compute_target_logprobs(model, input_ids, attention_mask, target_token_ids)

      match loss_fn:
        case "cross_entropy":
          elementwise_loss = losses.cross_entropy_loss(target_logprobs, weights)
        case "importance_sampling":
          old_logprobs = self.pad_sequences([datum.loss_fn_inputs["logprobs"].data for datum in batch_data], lengths, torch.float32, width=width)
          advantages = self.pad_sequences([datum.loss_fn_inputs["advantages"].data for datum in batch_data], lengths, torch.float32, width=width)
          elementwise_loss = losses.importance_sampling_loss(
            target_logprobs,
            weights,
            old_logprobs,
            advantages,
          )
        case "ppo":
          old_logprobs = self.pad_sequences([datum.loss_fn_inputs["logprobs"].data for datum in batch_data], lengths, torch.float32, width=width)
          advantages = self.pad_sequences([datum.loss_fn_inputs["advantages"].data for datum in batch_data], lengths, torch.float32, width=width)
          elementwise_loss = losses.ppo_loss(
            target_logprobs,
            weights,
            old_logprobs,
            advantages,
            loss_config,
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

  def generate(
    self,
    model: PreTrainedModel,
    prompt_tokens: list[int],
    max_tokens: int,
    num_samples: int = 1,
    temperature: float = 0.0,
    include_prompt_logprobs: bool = False,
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
        top_p=None,
        top_k=None,
        num_return_sequences=num_samples,
        output_scores=True,
        return_dict_in_generate=True,
      )

    sequences_out = []
    for seq_idx in range(num_samples):
      gen_sequences = outputs.sequences[seq_idx]
      generated_tokens = gen_sequences[len(prompt_tokens) :].cpu().tolist()

      logprobs = []
      for token_step_idx in range(len(generated_tokens)):
        score_tensor = outputs.scores[token_step_idx]
        logprob_dist = torch.nn.functional.log_softmax(score_tensor[seq_idx], dim=-1)
        token_id = generated_tokens[token_step_idx]
        logprob = logprob_dist[token_id].item()
        logprobs.append(self.sanitize_float(logprob))

      sequences_out.append({"tokens": generated_tokens, "logprobs": logprobs, "stop_reason": "stop"})

    result = {"sequences": sequences_out}
    if prompt_logprobs is not None:
      result["prompt_logprobs"] = prompt_logprobs
    return result

  def prompt_logprobs(self, model: PreTrainedModel, input_tensor: torch.Tensor) -> list[float | None]:
    with torch.no_grad():
      attention_mask = torch.ones_like(input_tensor)
      outputs = model(input_tensor, attention_mask=attention_mask)
      logprob_dist = torch.nn.functional.log_softmax(outputs.logits[0, :-1], dim=-1)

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
