"""A sampling pool replica with vLLM in this process. It serves its pool's stream itself, with no router, and when its
job shares a GPU with the trainer it takes a time-slicer turn around each batch, the way the trainer does.

  python -m server.vllm_sampler --pool <pool>
"""

import argparse
import asyncio
import logging
import math
import os
import signal
import uuid
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from accel_timeslicer.time_slicer import TimeSlicerClient, TimeSlicerRefused, time_slicer_client_from_env, time_slicing_enabled, workload_from_env
from accel_timeslicer.workload import SAMPLER_CLAIM, WorkloadRef, local_workload_name
from server.lora_snapshots import snapshot_root
from server.sampling_dispatcher import Dispatcher, RevisionUnloadable, delta_applies, failed, redis_client
from server.sampling_store import TOPK_MASK_LOGPROB, SamplingStore, pack_topk_arrays
from server.telemetry import gpu_turn, serving, set_phase
from server.vllm_options import engine_args, sample_params, sample_result

logger = logging.getLogger(__name__)

# The readiness probe passes once vLLM is up, and asleep when it shares its GPU.
READY_FILE = os.getenv("OPEN_RL_SAMPLER_READY_FILE", "/tmp/open-rl-sampler-ready")
TOPK_SENTINEL_LOGPROB = TOPK_MASK_LOGPROB
_INF = math.inf


def _finite_sample_logprob(val: float) -> float:
  val = float(val)
  return max(val, -9999.0) if math.isfinite(val) else -9999.0


def _finite_topk_logprob(val: float) -> float:
  val = float(val)
  return val if (math.isfinite(val) and val > -9999.0) else TOPK_SENTINEL_LOGPROB


def _rank_sort_key(tid: int, rank: int | None, logprob: float) -> tuple[int, float, int]:
  lp = float(logprob)
  return (rank if (rank is not None and rank >= 1) else 10**9, -(lp if math.isfinite(lp) else -1e9), int(tid))


def _sort_step_topk(step: dict[int, Any], topk_k: int) -> list[tuple[int, float]]:
  ranked = sorted(
    step.items(),
    key=lambda item: _rank_sort_key(int(item[0]), getattr(item[1], "rank", None), item[1].logprob),
  )[:topk_k]
  return [(int(tid), _finite_topk_logprob(entry.logprob)) for tid, entry in ranked]


def _pack_vllm_topk(steps: Any, num_tokens: int, topk_k: int) -> dict[str, Any]:
  """Pack vLLM per-position top-K logprobs directly into flat int32/float32 little-endian base64 arrays.

  Fast path exploits vLLM's `Logprob.rank` (`1..k` on top-K entries) to place values directly in O(N*K)
  without calling `sorted()` or allocating millions of `(int, float)` tuples. Falls back to the exact
  `sorted()` tie-break for any step whose ranks are missing, duplicated, non-positive, non-contiguous,
  or contain duplicate token IDs across entries.
  """
  if not steps:
    length = num_tokens if num_tokens > 0 else 0
    total = length * topk_k
    return pack_topk_arrays([0] * total, [TOPK_SENTINEL_LOGPROB] * total, topk_k, length)

  inf = _INF
  mask = TOPK_SENTINEL_LOGPROB

  # Support vLLM's FlatLogprobs directly without materializing per-position dicts.
  if hasattr(steps, "start_indices") and hasattr(steps, "end_indices") and hasattr(steps, "token_ids") and hasattr(steps, "ranks"):
    starts = steps.start_indices
    ends = steps.end_indices
    flat_tids = steps.token_ids
    flat_lps = steps.logprobs
    flat_ranks = steps.ranks
    length = len(starts)
    total = length * topk_k
    ids = [0] * total
    lps = [mask] * total
    for pos in range(length):
      s, e = starts[pos], ends[pos]
      if s >= e:
        continue
      base = pos * topk_k
      count = 0
      unique_seen = 0
      seen_bits = 0
      seen_tids: set[int] = set()
      fallback = False
      for i in range(s, e):
        r = flat_ranks[i]
        if r is None or r < 1:
          fallback = True
          break
        tid = flat_tids[i]
        if r <= topk_k:
          bit = 1 << r
          idx = base + r - 1
          if seen_bits & bit:
            # vLLM V1 FlatLogprobs prepends sampled_token without deduplicating it from top_1..top_K.
            if ids[idx] == tid:
              continue
            fallback = True
            break
          if tid in seen_tids:
            fallback = True
            break
          seen_bits |= bit
          seen_tids.add(tid)
          lp = flat_lps[i]
          ids[idx] = tid
          lps[idx] = lp if (lp > -9999.0 and lp != inf) else mask
          count += 1
          unique_seen += 1
        else:
          if tid in seen_tids:
            fallback = True
            break
          seen_tids.add(tid)
          unique_seen += 1
      contiguous = seen_bits == (1 << (count + 1)) - 2
      if fallback or not (contiguous and count in (topk_k, unique_seen)):
        ids[base : base + topk_k] = [0] * topk_k
        lps[base : base + topk_k] = [mask] * topk_k
        dedup: dict[int, tuple[int | None, float]] = {}
        for i in range(s, e):
          tid = int(flat_tids[i])
          cand = (flat_ranks[i], flat_lps[i])
          prev = dedup.get(tid)
          if prev is None or _rank_sort_key(tid, cand[0], cand[1]) < _rank_sort_key(tid, prev[0], prev[1]):
            dedup[tid] = cand
        ranked = sorted(
          dedup.items(),
          key=lambda item: _rank_sort_key(item[0], item[1][0], item[1][1]),
        )[:topk_k]
        for j, (tid, (_, lp)) in enumerate(ranked):
          ids[base + j] = int(tid)
          lps[base + j] = _finite_topk_logprob(lp)
    return pack_topk_arrays(ids, lps, topk_k, length)

  length = len(steps)
  total = length * topk_k
  ids = [0] * total
  lps = [mask] * total
  for pos, step in enumerate(steps):
    if not step:
      continue
    base = pos * topk_k
    count = 0
    seen_bits = 0
    fallback = False
    try:
      for tid, entry in step.items():
        r = entry.rank
        if r is None or r < 1:
          fallback = True
          break
        if r <= topk_k:
          bit = 1 << r
          if seen_bits & bit:
            fallback = True
            break
          seen_bits |= bit
          idx = base + r - 1
          lp = entry.logprob
          ids[idx] = tid
          lps[idx] = lp if (lp > -9999.0 and lp != inf) else mask
          count += 1
    except AttributeError:
      fallback = True
    contiguous = seen_bits == (1 << (count + 1)) - 2
    if fallback or not (contiguous and (count == topk_k or count == len(step))):
      ids[base : base + topk_k] = [0] * topk_k
      lps[base : base + topk_k] = [mask] * topk_k
      for j, (tid, lp) in enumerate(_sort_step_topk(step, topk_k)):
        ids[base + j] = tid
        lps[base + j] = lp
  return pack_topk_arrays(ids, lps, topk_k, length)


class Sampler:
  """A vLLM engine that answers a pool's records and swaps its weights between batches. `revision` is the weights
  it holds, "" for the base model. A failed update leaves partial weights behind, so the sampler refuses work until
  the process is restarted."""

  def __init__(self, engine: Any, base_model: str) -> None:
    self.engine, self.base_model = engine, base_model
    self.lora_ids: dict[str, int] = {}
    self.revision = ""
    self.update_failed = False

  async def wake(self) -> None:
    """Wakes the weights alone. The KV cache follows in `wake_kv_cache` once the turn's weights are settled, since a
    delta update needs the headroom the cache would hold."""
    await self.engine.wake_up(tags=["weights"])

  async def wake_kv_cache(self) -> None:
    await self.engine.wake_up(tags=["kv_cache"])

  async def sleep(self) -> None:
    await self.engine.sleep(level=1)

  async def ensure_weights(self, revision: str) -> bool:
    """Whether the engine holds `revision` after this, loading it if it can. Raises RevisionUnloadable for a delta
    that does not apply on the weights it holds."""
    if self.update_failed:
      return False
    if revision == self.revision:
      return True
    if not revision:
      return False  # base weights cannot come back in place
    try:
      applies = delta_applies(revision, self.revision or "default")
    except FileNotFoundError:
      return False  # the dispatcher fails the revision's records
    if not applies:
      raise RevisionUnloadable(revision, [self.revision or "default"])
    from vllm.distributed.weight_transfer.base import WeightTransferUpdateRequest

    # No resume on failure: partially updated weights must not be served.
    try:
      await self.engine.pause_generation(mode="wait", clear_cache=True)
      await self.engine.start_weight_update()
      await self.engine.update_weights(WeightTransferUpdateRequest(update_info={"target_weights_path": revision}))
      await self.engine.finish_weight_update(weight_version=revision)
      await self.engine.reset_encoder_cache()
      await self.engine.resume_generation()
    except BaseException:
      self.update_failed = True
      raise
    self.revision = revision
    return True

  async def generate(self, r: dict[str, Any]) -> dict[str, Any]:
    """The result. A request vLLM refuses, such as a prompt past max_model_len or a token out of vocabulary, fails
    at once, since sending it again would only take another turn from the trainer. So does a request in flight when
    the engine dies, since a request that kills the engine would kill each restarted one too."""
    from vllm import SamplingParams
    from vllm.exceptions import VLLMClientError
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.exceptions import EngineDeadError, EngineGenerateError

    lora_request = self.adapter(r)
    if self.engine.errored:
      raise RuntimeError("The engine is dead")  # left pending for the restarted engine, since this one never saw it
    prompt = list(r["prompt_token_ids"])
    request_id = f"{r['request_id']}-{uuid.uuid4().hex[:8]}"
    topk_k = int(r.get("topk_sample_logprobs") or 0)
    final = None
    try:
      sp_kwargs = sample_params(r)
      if not sp_kwargs.get("stop"):
        sp_kwargs["detokenize"] = False
      if topk_k > 0 and hasattr(SamplingParams, "flat_logprobs"):
        sp_kwargs["flat_logprobs"] = True
      params = SamplingParams(**sp_kwargs, output_kind=RequestOutputKind.FINAL_ONLY)
      stream = self.engine.generate(prompt={"prompt_token_ids": prompt}, sampling_params=params, request_id=request_id, lora_request=lora_request)
      async for output in stream:
        final = output
    except (TypeError, ValueError, VLLMClientError) as exc:
      return failed(f"Sampler rejected the request: {exc}")
    except EngineDeadError:
      return failed("The sampler's vLLM engine died while serving this request")
    except EngineGenerateError as exc:
      return failed(f"Sampler failed the request: {exc.__cause__!r}")
    sequences = []
    topk_packed: list[dict[str, Any]] = []
    for choice in final.outputs:
      tokens = list(choice.token_ids)
      steps = choice.logprobs or []
      if hasattr(steps, "start_indices") and hasattr(steps, "end_indices") and hasattr(steps, "token_ids"):
        starts, ends, flat_tids, flat_lps = steps.start_indices, steps.end_indices, steps.token_ids, steps.logprobs
        logprobs = []
        for pos, token in enumerate(tokens):
          if pos < len(starts):
            s, e = starts[pos], ends[pos]
            found_lp = -9999.0
            for i in range(s, e):
              if flat_tids[i] == token:
                found_lp = _finite_sample_logprob(flat_lps[i])
                break
            logprobs.append(found_lp)
      else:
        logprobs = [_finite_sample_logprob(step[token].logprob) if (step and token in step) else -9999.0 for token, step in zip(tokens, steps)]
      if topk_k > 0:
        topk_packed.append(_pack_vllm_topk(steps, len(tokens), topk_k))
      sequences.append((tokens, logprobs, choice.finish_reason))
    prompt_logprobs = None
    if r["include_prompt_logprobs"]:
      prompt_logprobs = [
        None if (not step or token not in step) else _finite_sample_logprob(step[token].logprob) for token, step in zip(prompt, final.prompt_logprobs)
      ]
    result = sample_result(sequences, prompt_logprobs, topk_k=0)
    if topk_k > 0:
      for seq_entry, packed in zip(result["sequences"], topk_packed, strict=True):
        seq_entry.update(packed)
    return result

  def adapter(self, r: dict[str, Any]) -> Any:
    """The record's LoRA, or None for base weights. vLLM loads an adapter inside the engine step, where a missing one
    kills the engine, so a snapshot this pod's view of the shared volume does not show yet raises here instead, and
    the record is sent again."""
    if r["model"] == self.base_model:
      return None
    from vllm.lora.request import LoRARequest

    path = snapshot_root() / r["model"]
    if not (path / "adapter_config.json").is_file():
      os.listdir(path.parent)  # an NFS client keeps a failed lookup until it lists the directory
      if not (path / "adapter_config.json").is_file():
        raise FileNotFoundError(f"No LoRA snapshot at {path}")
    lora_id = self.lora_ids.setdefault(r["model"], len(self.lora_ids) + 1)
    return LoRARequest(r["model"], lora_id, str(path))


@asynccontextmanager
async def holding_gpu(time_slicer: TimeSlicerClient | None, workload: WorkloadRef | None, sampler: Sampler | None = None):
  """Hold the time-slicer turn for the body, waking the sampler inside it. Without a slicer the GPU is ours."""
  if time_slicer is None:
    yield
    return
  async with gpu_turn(time_slicer.acquire(workload)):
    if sampler is not None:
      await sampler.wake()
    try:
      yield
    finally:
      if sampler is not None:
        await sampler.sleep()


class TimeSlicedDispatcher(Dispatcher):
  """A pool's dispatcher when its sampler shares the GPU with the trainer. Each batch runs inside one time-slicer turn."""

  def __init__(
    self, store: SamplingStore, pool: str, sampler: Sampler, concurrency: int, time_slicer: TimeSlicerClient, workload: WorkloadRef
  ) -> None:
    super().__init__(store, pool, sampler, concurrency)
    self.time_slicer, self.workload = time_slicer, workload

  async def dispatch(self) -> None:
    await self.read()
    if not self.to_send():
      return
    async with holding_gpu(self.time_slicer, self.workload, self.sampler):
      await self.read()  # requests that arrived while the turn was pending join it
      if await self.ready():
        await self.sampler.wake_kv_cache()
        await asyncio.gather(*(self.send(r) for r in self.to_send()[: self.concurrency]))


def make_engine(sleep_mode: bool, is_lora: bool) -> Any:
  from vllm.config.weight_transfer import WeightTransferConfig
  from vllm.engine.arg_utils import AsyncEngineArgs
  from vllm.engine.async_llm_engine import AsyncLLMEngine

  # vLLM posts hardware, model and config details to stats.vllm.ai unless told not to; the engine subprocess
  # inherits this. Operators can set the variable to 0 to opt back in.
  os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
  args = engine_args(is_lora, sleep_mode=sleep_mode)
  if transfer := args.get("weight_transfer_config"):
    args["weight_transfer_config"] = WeightTransferConfig(**transfer)
  return AsyncLLMEngine.from_engine_args(AsyncEngineArgs(model=os.environ["BASE_MODEL"], **args))


async def run_sampling_worker(pool: str) -> None:
  """Boots vLLM, inside a turn when it shares its GPU, then serves the pool until the engine dies, a weight update
  breaks off, or the slicer cannot park this process. Each of those exits with an error, so the worker restarts."""
  time_slicer = time_slicer_client_from_env() if time_slicing_enabled() else None
  workload = workload_from_env(os.getpid(), name=local_workload_name("sampler", pool), claim=SAMPLER_CLAIM) if time_slicer else None
  store = SamplingStore(redis_client(os.environ["REDIS_URL"]))
  if time_slicer is not None:
    try:
      await time_slicer.register(workload)
    except TimeSlicerRefused as exc:
      # No process under this name can serve the pool again, so its requests fail now instead of at their deadline.
      for r in await store.pending(pool, limit=None):
        await store.set_result(r, failed(f"The sampler for pool {pool} cannot run: {exc}"))
      await store.redis.aclose()
      raise
  sampler = task = None
  try:
    async with holding_gpu(time_slicer, workload):
      is_lora = os.environ.get("OPEN_RL_FINE_TUNING_TYPE") == "lora"
      sampler = Sampler(make_engine(sleep_mode=time_slicer is not None, is_lora=is_lora), os.environ["BASE_MODEL"])
      if time_slicer is not None:
        await sampler.sleep()  # give the memory back before releasing the turn
    Path(READY_FILE).touch()
    set_phase("ready")
    concurrency = int(os.getenv("OPEN_RL_DISPATCH_CONCURRENCY", "256"))
    if time_slicer is not None:
      dispatcher = TimeSlicedDispatcher(store, pool, sampler, concurrency, time_slicer, workload)
    else:
      dispatcher = Dispatcher(store, pool, sampler, concurrency)
    task = asyncio.create_task(dispatcher.run())
    for sig in (signal.SIGTERM, signal.SIGINT):
      asyncio.get_running_loop().add_signal_handler(sig, task.cancel)
    while not task.done():
      sampler_failed = sampler.engine.errored or sampler.update_failed
      time_slicer_failed = time_slicer is not None and time_slicer.faulted
      if sampler_failed or time_slicer_failed:
        # Sends in flight save their failures first, so a request that killed the engine never reaches the next one.
        if dispatcher.in_flight:
          await asyncio.wait(list(dispatcher.in_flight.values()), timeout=10)
        task.cancel()
        raise RuntimeError(f"The sampler for pool {pool} cannot serve: {sampler_failed=} {time_slicer_failed=}")
      await asyncio.wait({task}, timeout=1)
  finally:
    if task is not None:
      # The dispatcher leaves its turn first, so the unregister follows the park on the slicer's connection.
      task.cancel()
      await asyncio.wait({task})
    if time_slicer is not None:
      # A faulted process stays registered: it still holds the GPU, and the turn moves on once it exits and its
      # connection closes.
      await time_slicer.unregister(workload)
    if sampler is not None:
      sampler.engine.shutdown()
    await store.redis.aclose()


async def serve_pool(pool: str) -> None:
  async with serving("sampler", pool):
    await run_sampling_worker(pool)


def main() -> None:
  parser = argparse.ArgumentParser(description="Open-RL sampling pool replica with vLLM in this process")
  parser.add_argument("--pool", required=True, help="The sampling pool whose stream this replica serves")
  args = parser.parse_args()
  logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
  asyncio.run(serve_pool(args.pool))


if __name__ == "__main__":
  main()
