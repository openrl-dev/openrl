# Shared trainer worker logic for causal-LM forward/backward and generation.

import math
import os
import sys
from array import array
from typing import Any

import torch
from torch.utils.checkpoint import checkpoint
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from server import telemetry
from server.sampling_store import (
  TOPK_MASK_LOGPROB,
  TOPK_MGET_BATCH_SIZE,
  get_local_topk_blob,
  topk_cache_key,
  topk_delete_on_consume,
  topk_redis_url,
  unpack_topk_blob,
  validate_sequence_id,
)
from training import losses
from training.distributed import local_rank
from training.types import Datum

# Position marker for a filler pass, see _run_batches.
FILLER_DATUM_INDEX = -1
# Largest share of a training pass that may be padding. Every sequence in a
# pass is padded to the longest one, so a long sequence added to short ones
# multiplies the work.
MAX_PADDING_SHARE = 0.25


def shard_datum_indices(count: int, shard_rank: int, shard_count: int) -> list[int]:
  """Round-robin datum ownership for one data-parallel rank."""
  return list(range(shard_rank, count, shard_count))


def validate_topk_token_ids(topk_token_ids: torch.Tensor, vocab_size: int) -> None:
  """Reject out-of-bounds top-K token IDs before `logits.gather` to avoid silent corruption or CUDA asserts."""
  if topk_token_ids.numel() == 0:
    return
  min_id = int(topk_token_ids.min().item())
  max_id = int(topk_token_ids.max().item())
  if min_id < 0 or max_id >= vocab_size:
    raise ValueError(f"topk_token_ids contains out-of-bounds token ID (min={min_id}, max={max_id}, vocab_size={vocab_size})")


def chunk_target_logprobs(head: torch.nn.Module, softcap: float | None, hidden: torch.Tensor, target_token_ids: torch.Tensor) -> torch.Tensor:
  """logit[target] - logsumexp(logits) for one chunk of positions."""
  logits = head(hidden)
  if softcap is not None:
    logits = torch.tanh(logits / softcap) * softcap
  # fp32 for an accurate logsumexp over a large vocab; this copy is only chunk-sized.
  logits = logits.float()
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
  """Chunked target and optional top-K logprobs with fp32 top-p / temperature replay."""
  logits = head(hidden)
  if softcap is not None:
    logits = torch.tanh(logits / softcap) * softcap
  logits = logits.float()
  if top_p < 1.0 or temperature != 1.0:
    logits = losses.apply_top_p(logits, top_p=top_p, temperature=temperature)
  lse = torch.logsumexp(logits, dim=-1)
  target_lp = logits.gather(dim=-1, index=target_token_ids.unsqueeze(-1)).squeeze(-1) - lse
  if topk_token_ids is None:
    return target_lp, hidden.new_empty((0,))
  validate_topk_token_ids(topk_token_ids, logits.shape[-1])
  topk_lp = logits.gather(dim=-1, index=topk_token_ids) - lse.unsqueeze(-1)
  return target_lp, topk_lp


class BaseTrainerWorker:
  # Whether backward runs collectives that every data-parallel rank must join
  # (FSDP). Such backends need equal pass counts across ranks.
  backward_runs_collectives = False
  # Rows per output-head chunk in compute_target_logprobs. 1024 rows x a 262k
  # vocab x fp32 is 1 GiB per live copy.
  LOGPROB_CHUNK_TOKENS = 1024

  def __init__(self):
    self.tokenizer: PreTrainedTokenizerBase | None = None
    self.last_token_budget: int | None = None
    # What the last save moved, for the op record: a sparse delta's density and size, or empty for a full checkpoint.
    self.last_save_metrics: dict[str, float] = {}
    self._topk_redis: Any = None
    self._topk_blob_loader: Any = None

    if torch.cuda.is_available():
      self.device = torch.device("cuda", local_rank())
    elif torch.backends.mps.is_available():
      self.device = torch.device("mps")
    else:
      self.device = torch.device("cpu")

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

  def _run_batches(
    self,
    model: PreTrainedModel,
    data: list[Datum],
    loss_fn: str,
    loss_config: dict | None,
    forward_only: bool,
    loss_fn_outputs: list[dict[str, Any] | None],
  ) -> float:
    """Run every batch, fill ``loss_fn_outputs`` in place, and return the summed loss.

    Under data parallelism each rank runs a round-robin shard of the datums and
    scales its loss by the shard count, which undoes FSDP's gradient mean. When
    backward runs collectives, short ranks run zero-scaled filler passes so
    every rank makes the same number of backward calls.
    """
    shard_count = self.shard_count()
    local_indices = shard_datum_indices(len(data), self.shard_rank(), shard_count)
    local_data = [data[idx] for idx in local_indices]
    token_budget = self.train_token_budget(model)
    local_batches = self.make_training_batches(local_data, token_budget)
    if token_budget != self.last_token_budget:
      print(f"[trainer] token budget per pass: {token_budget or 'one sequence'}; {len(local_data)} sequences in {len(local_batches)} passes")
      self.last_token_budget = token_budget
    if shard_count > 1 and self.backward_runs_collectives:
      filler_passes = self.shard_all_reduce_max(len(local_batches)) - len(local_batches)
      filler = local_data[0] if local_data else data[0]
      local_batches.extend([[(FILLER_DATUM_INDEX, filler)]] * filler_passes)

    if loss_fn == "ppo":
      off_policy_cfg = losses.parse_off_policy_config(loss_config, allowed_extra_keys=losses._PPO_EXTRA_CONFIG_KEYS)
      if off_policy_cfg.score_centering:
        raise ValueError(
          "loss_fn_config['score_centering'] is not supported with loss_fn='ppo'; use loss_fn='stable_reinforce' or 'importance_sampling'"
        )
      if off_policy_cfg.tis_rho_max is not None:
        raise ValueError("loss_fn_config['tis_rho_max'] is not supported with loss_fn='ppo'; use loss_fn='stable_reinforce' or 'importance_sampling'")
    elif loss_fn == "stable_reinforce":
      off_policy_cfg = losses.parse_off_policy_config(
        loss_config,
        allowed_extra_keys=losses._STABLE_REINFORCE_EXTRA_CONFIG_KEYS,
        default_score_centering=True,
      )
    elif loss_fn == "importance_sampling":
      off_policy_cfg = losses.parse_off_policy_config(loss_config)
    else:
      off_policy_cfg = losses.OffPolicyConfig()

    total_loss = 0.0
    for batch in local_batches:
      batch_positions = [idx for idx, _ in batch]
      batch_data = [datum for _, datum in batch]
      is_filler = batch_positions == [FILLER_DATUM_INDEX]
      batch_indices = [] if is_filler else [local_indices[position] for position in batch_positions]

      input_ids, attention_mask, input_lengths = self.pad_model_inputs(batch_data)
      target_token_ids, weights, lengths = self.pad_targets_and_weights(batch_data, input_lengths)

      topk_token_ids: torch.Tensor | None = None
      sampler_topk_logprobs: torch.Tensor | None = None
      trainer_topk_logprobs: torch.Tensor | None = None
      if off_policy_cfg.score_centering:
        topk_token_ids, sampler_topk_logprobs = self.pad_topk_inputs(batch_data, lengths, weights)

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
          advantages = self.pad_sequences([datum.loss_fn_inputs["advantages"].data for datum in batch_data], lengths, torch.float32)
          has_old_lp = all("logprobs" in datum.loss_fn_inputs for datum in batch_data)
          if not has_old_lp and any("logprobs" in datum.loss_fn_inputs for datum in batch_data):
            raise ValueError("All datums in a stable_reinforce batch must consistently include or omit 'logprobs'")
          old_logprobs = (
            self.pad_sequences([datum.loss_fn_inputs["logprobs"].data for datum in batch_data], lengths, torch.float32) if has_old_lp else None
          )
          elementwise_loss = losses.stable_reinforce_loss(
            target_logprobs,
            weights,
            advantages,
            loss_config,
            old_logprobs=old_logprobs,
            trainer_topk_logprobs=trainer_topk_logprobs,
            sampler_topk_logprobs=sampler_topk_logprobs,
          )
        case "importance_sampling":
          old_logprobs = self.pad_sequences([datum.loss_fn_inputs["logprobs"].data for datum in batch_data], lengths, torch.float32)
          advantages = self.pad_sequences([datum.loss_fn_inputs["advantages"].data for datum in batch_data], lengths, torch.float32)
          elementwise_loss = losses.importance_sampling_loss(
            target_logprobs,
            weights,
            old_logprobs,
            advantages,
            loss_config,
            trainer_topk_logprobs=trainer_topk_logprobs,
            sampler_topk_logprobs=sampler_topk_logprobs,
          )
        case "ppo":
          old_logprobs = self.pad_sequences([datum.loss_fn_inputs["logprobs"].data for datum in batch_data], lengths, torch.float32)
          advantages = self.pad_sequences([datum.loss_fn_inputs["advantages"].data for datum in batch_data], lengths, torch.float32)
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
        (loss * (0.0 if is_filler else float(shard_count))).backward()
      if not is_filler:
        total_loss += loss.item()

      detached_logprobs = target_logprobs.detach().cpu()
      for row, original_idx in enumerate(batch_indices):
        row_len = lengths[row]
        logprobs_list = detached_logprobs[row, :row_len].tolist()
        logprobs_list = [max(l, -9999.0) if not math.isinf(l) else (-9999.0 if l < 0 else 9999.0) for l in logprobs_list]
        loss_fn_outputs[original_idx] = {"logprobs": {"data": logprobs_list, "dtype": "float32", "shape": [len(logprobs_list)]}}

    if shard_count > 1:
      total_loss = self.shard_all_reduce_sum(total_loss)
      for part in self.shard_all_gather_object({idx: loss_fn_outputs[idx] for idx in local_indices}):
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

    for item in ordered_data:
      length = len(item[1].model_input)
      next_max_len = max(batch_max_len, length)
      next_size = len(batch) + 1
      next_padded_tokens = next_max_len * next_size
      over_token_budget = next_padded_tokens > token_budget
      over_padding = next_padded_tokens - (batch_tokens + length) > MAX_PADDING_SHARE * next_padded_tokens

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

  def pad_sequences(
    self,
    sequences: list[list[int] | list[float]],
    lengths: list[int],
    dtype: torch.dtype,
    pad_value: int | float = 0,
  ) -> torch.Tensor:
    """Return padded values with shape [batch, max(lengths)]."""
    padded = torch.full((len(sequences), max(lengths)), pad_value, dtype=dtype, device=self.device)
    for row, sequence in enumerate(sequences):
      length = lengths[row]
      padded[row, :length] = padded.new_tensor(sequence[:length])
    return padded

  def pad_model_inputs(
    self,
    data: list[Datum],
  ) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Return input_ids and attention_mask with shape [batch, max_input_len]."""
    pad_token_id = self.tokenizer.pad_token_id if self.tokenizer and self.tokenizer.pad_token_id is not None else 0
    batch_size = len(data)
    input_lengths = [len(datum.model_input) for datum in data]
    max_input_len = max(input_lengths)

    input_ids = self.pad_sequences([datum.model_input for datum in data], input_lengths, torch.long, pad_token_id)
    attention_mask = input_ids.new_zeros((batch_size, max_input_len))
    for row, input_len in enumerate(input_lengths):
      attention_mask[row, :input_len] = 1

    return input_ids, attention_mask, input_lengths

  def pad_targets_and_weights(
    self,
    data: list[Datum],
    input_lengths: list[int],
  ) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Return target_token_ids and weights with shape [batch, max_target_len]."""
    batch_size = len(data)
    target_lengths = [len(datum.loss_fn_inputs["target_tokens"].data) for datum in data]
    lengths = [min(input_lengths[row], target_lengths[row]) for row in range(batch_size)]
    target_token_ids = self.pad_sequences([datum.loss_fn_inputs["target_tokens"].data for datum in data], lengths, torch.long)
    weight_sequences = [
      datum.loss_fn_inputs["weights"].data if "weights" in datum.loss_fn_inputs else [1.0] * target_lengths[row] for row, datum in enumerate(data)
    ]
    weights = self.pad_sequences(weight_sequences, lengths, torch.float32)

    return target_token_ids, weights, lengths

  def _load_topk_blobs(self, sequence_ids: list[str]) -> dict[str, bytes]:
    """Fetch top-K binary blobs from the dedicated cache Redis (OPEN_RL_TOPK_REDIS_URL) or local cache."""
    if not sequence_ids:
      return {}
    unique_ids = list(dict.fromkeys(validate_sequence_id(sid) for sid in sequence_ids))
    if self._topk_blob_loader is not None:
      return self._topk_blob_loader(unique_ids)

    consume = topk_delete_on_consume()
    cache_url = topk_redis_url()
    if cache_url:
      if self._topk_redis is None:
        import redis as sync_redis

        self._topk_redis = sync_redis.Redis.from_url(cache_url, decode_responses=False)
      batch_size = max(1, int(os.getenv("OPEN_RL_TOPK_MGET_BATCH_SIZE", str(TOPK_MGET_BATCH_SIZE))))
      out: dict[str, bytes] = {}
      fetched_keys: list[str] = []
      for start in range(0, len(unique_ids), batch_size):
        chunk_ids = unique_ids[start : start + batch_size]
        keys = [topk_cache_key(sid) for sid in chunk_ids]
        values = self._topk_redis.mget(keys)
        for sid, key, raw in zip(chunk_ids, keys, values, strict=True):
          if raw is not None:
            out[sid] = bytes(raw)
            fetched_keys.append(key)
      if consume and fetched_keys:
        for start in range(0, len(fetched_keys), batch_size):
          self._topk_redis.delete(*fetched_keys[start : start + batch_size])
      return out

    out = {}
    for sid in unique_ids:
      raw = get_local_topk_blob(sid, consume=consume)
      if raw is not None:
        out[sid] = raw
    return out

  def _unpack_blob_tensors(self, raw: bytes) -> tuple[torch.Tensor, torch.Tensor, int, int]:
    ids_bytes, lps_bytes, k, length = unpack_topk_blob(raw)
    if length == 0 or k == 0:
      return (
        torch.zeros((0, k), dtype=torch.long, device=self.device),
        torch.full((0, k), TOPK_MASK_LOGPROB, dtype=torch.float32, device=self.device),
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
    ids_t = torch.tensor(ids_arr, dtype=torch.long, device=self.device).reshape(length, k)
    lps_t = torch.tensor(lps_arr, dtype=torch.float32, device=self.device).reshape(length, k)
    return ids_t, lps_t, k, length

  def pad_topk_inputs(
    self,
    data: list[Datum],
    lengths: list[int],
    weights: torch.Tensor,
  ) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(topk_token_ids [B, max_len, K], topk_logprobs [B, max_len, K])` for Score Centering.

    Supports inline `topk_token_ids`/`topk_logprobs` tensors as well as server-cached top-K blobs
    referenced via Tinker 0.41.0 `loss_fn_input_spans` or `topk_sequence_id`.
    """
    batch_size = len(data)
    max_len = max(lengths)

    # Pass 1: validate every datum and collect all cache sequence IDs upfront.
    inline_entries: dict[int, tuple[torch.Tensor, torch.Tensor, int]] = {}
    span_entries: dict[int, list[tuple[str, int, int, int]]] = {}
    seq_id_entries: dict[int, tuple[str, int]] = {}
    needed_seq_ids: list[str] = []
    max_k = 0

    for row, datum in enumerate(data):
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
        ids_t = torch.tensor(ids_td.data, dtype=torch.long, device=self.device).reshape(t_rows, k)
        lps_t = torch.tensor(lps_td.data, dtype=torch.float32, device=self.device).reshape(t_rows, k)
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

    if max_k == 0:
      raise ValueError("Score Centering requires top-K width K > 0")

    # Pass 2: assemble padded [B, max_len, max_k] tensors.
    padded_ids = torch.zeros((batch_size, max_len, max_k), dtype=torch.long, device=self.device)
    padded_lps = torch.full((batch_size, max_len, max_k), TOPK_MASK_LOGPROB, dtype=torch.float32, device=self.device)
    for row in range(batch_size):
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
    return padded_ids, padded_lps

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
      if weight is not None:
        validate_topk_token_ids(topk_token_ids, int(weight.shape[0]))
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
        logprob_dist = torch.nn.functional.log_softmax(score_tensor[seq_idx], dim=-1)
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
