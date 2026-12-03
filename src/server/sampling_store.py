"""Each sampling pool's pending requests are one Redis stream, read without removal.
Results land in the `open_rl:future:<id>` list that `retrieve_future` already reads."""

import base64
import json
import math
import os
import re
import struct
import sys
import threading
import time
from array import array
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from typing import Any

import redis.asyncio as redis

from server.telemetry import sample_answered

RESULT_TTL_SECONDS = 300
# An accepted request may never get a result, so its idempotency key expires instead of staying until Redis is full.
PENDING_TTL_SECONDS = 3 * 24 * 3600
# Dedicated top-K stability cache configuration (strictly isolated from control-plane AOF Redis).
TOPK_CACHE_ENV = (
  "OPEN_RL_TOPK_REDIS_URL",
  "OPEN_RL_TOPK_CACHE_TTL_SECONDS",
  "OPEN_RL_TOPK_CACHE_DELETE_ON_CONSUME",
  "OPEN_RL_TOPK_MGET_BATCH_SIZE",
)
TOPK_CACHE_TTL_SECONDS = int(os.getenv("OPEN_RL_TOPK_CACHE_TTL_SECONDS", "3600"))
LOCAL_TOPK_CACHE_MAX = int(os.getenv("OPEN_RL_LOCAL_TOPK_CACHE_MAX", "4096"))
TOPK_CACHE_MAX_BYTES = int(os.getenv("OPEN_RL_TOPK_CACHE_MAX_BYTES", str(512 * 1024 * 1024)))
TOPK_MGET_BATCH_SIZE = max(1, int(os.getenv("OPEN_RL_TOPK_MGET_BATCH_SIZE", "64")))
# The API server reads streams this many entries at a time, so a backlog of long prompts never sits in memory at once.
SWEEP_PAGE = 100

TOPK_MASK_LOGPROB = -99999.0
_LITTLE_ENDIAN = sys.byteorder == "little"
_INF = math.inf
_TOPK_BLOB_HEADER = struct.Struct("<II")
_SEQUENCE_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,256}$")
_LOCAL_TOPK_CACHE: OrderedDict[str, bytes] = OrderedDict()
_LOCAL_TOPK_BYTES = 0
_LOCAL_TOPK_LOCK = threading.Lock()


def topk_redis_url() -> str | None:
  """Return the dedicated volatile top-K cache Redis URL, or None if server-side caching is disabled."""
  return os.getenv("OPEN_RL_TOPK_REDIS_URL") or None


def topk_delete_on_consume() -> bool:
  """Whether top-K cache entries are deleted once consumed by a trainer batch."""
  return os.getenv("OPEN_RL_TOPK_CACHE_DELETE_ON_CONSUME", "1").strip().lower() not in ("0", "false", "no")


def validate_sequence_id(sequence_id: str) -> str:
  """Validate a sequence_id before constructing a top-K cache key."""
  if not isinstance(sequence_id, str) or not _SEQUENCE_ID_RE.match(sequence_id):
    raise ValueError(f"Invalid top-K sequence_id {sequence_id!r}")
  return sequence_id


def topk_cache_key(sequence_id: str) -> str:
  return f"open_rl:topk:{validate_sequence_id(sequence_id)}"


def pack_topk_blob(ids_bytes: bytes, lps_bytes: bytes, k: int, length: int) -> bytes:
  """Pack little-endian int32 token IDs and float32 logprobs into a single binary cache blob.

  Layout: `<II` header (`length`, `k`) followed by `length * k * 4` int32 bytes and
  `length * k * 4` float32 bytes.
  """
  k = int(k)
  length = int(length)
  if k < 0 or length < 0:
    raise ValueError(f"Invalid top-K blob dimensions: length={length}, k={k}")
  expected = length * k * 4
  if len(ids_bytes) != expected or len(lps_bytes) != expected:
    raise ValueError(f"Expected {expected} bytes each for length={length}, k={k}; got {len(ids_bytes)} and {len(lps_bytes)}")
  return _TOPK_BLOB_HEADER.pack(length, k) + ids_bytes + lps_bytes


def unpack_topk_blob(raw: bytes) -> tuple[bytes, bytes, int, int]:
  """Unpack a binary top-K blob into `(ids_bytes, lps_bytes, k, length)`."""
  if len(raw) < _TOPK_BLOB_HEADER.size:
    raise ValueError(f"Truncated top-K blob ({len(raw)} bytes)")
  length, k = _TOPK_BLOB_HEADER.unpack_from(raw, 0)
  expected = length * k * 4
  if len(raw) != _TOPK_BLOB_HEADER.size + 2 * expected:
    raise ValueError(f"Corrupted top-K blob: expected {_TOPK_BLOB_HEADER.size + 2 * expected} bytes for ({length}, {k}), got {len(raw)}")
  ids_start = _TOPK_BLOB_HEADER.size
  lps_start = ids_start + expected
  return raw[ids_start:lps_start], raw[lps_start:], k, length


def put_local_topk_blob(sequence_id: str, blob: bytes) -> None:
  """Store a top-K blob in the bounded process-local LRU cache (for single-process mode)."""
  global _LOCAL_TOPK_BYTES
  validate_sequence_id(sequence_id)
  if len(blob) > TOPK_CACHE_MAX_BYTES:
    return
  with _LOCAL_TOPK_LOCK:
    old = _LOCAL_TOPK_CACHE.pop(sequence_id, None)
    if old is not None:
      _LOCAL_TOPK_BYTES -= len(old)
    _LOCAL_TOPK_CACHE[sequence_id] = blob
    _LOCAL_TOPK_BYTES += len(blob)
    while len(_LOCAL_TOPK_CACHE) > LOCAL_TOPK_CACHE_MAX or _LOCAL_TOPK_BYTES > TOPK_CACHE_MAX_BYTES:
      _, evicted = _LOCAL_TOPK_CACHE.popitem(last=False)
      _LOCAL_TOPK_BYTES -= len(evicted)


def get_local_topk_blob(sequence_id: str, *, consume: bool = False) -> bytes | None:
  """Fetch a top-K blob from the process-local cache, or None on miss."""
  global _LOCAL_TOPK_BYTES
  validate_sequence_id(sequence_id)
  with _LOCAL_TOPK_LOCK:
    if consume:
      blob = _LOCAL_TOPK_CACHE.pop(sequence_id, None)
      if blob is not None:
        _LOCAL_TOPK_BYTES -= len(blob)
      return blob
    blob = _LOCAL_TOPK_CACHE.get(sequence_id)
    if blob is not None:
      _LOCAL_TOPK_CACHE.move_to_end(sequence_id)
    return blob


def extract_topk_blobs_for_redis(request_id: str, result: dict[str, Any]) -> tuple[dict[str, Any], list[tuple[str, bytes]]]:
  """Strip per-sequence top-K arrays from `result` and return `(stripped_result, [(sequence_id, blob), ...])`.

  Sequence IDs match `api_server.sample_sequence_ids(request_id, num_samples)` (`f"{request_id}:{index}"`).
  Empty sequences (`length <= 0` or `k <= 0`) do NOT get `topk_sequence_id` stamped and emit no blob.
  """
  compacted = compact_sample_result(result)
  sequences = compacted.get("sequences")
  if not isinstance(sequences, list):
    return compacted, []
  blobs: list[tuple[str, bytes]] = []
  new_seqs: list[Any] = []
  stripped_any = False
  for index, seq in enumerate(sequences):
    if isinstance(seq, dict):
      unpacked = unpack_topk_b64(seq)
      if unpacked is not None:
        ids_bytes, lps_bytes, k, length = unpacked
        entry = {key: val for key, val in seq.items() if key not in ("topk_token_ids_b64", "topk_logprobs_b64", "topk_logprobs")}
        if length > 0 and k > 0:
          seq_id = validate_sequence_id(f"{request_id}:{index}")
          blobs.append((seq_id, pack_topk_blob(ids_bytes, lps_bytes, k, length)))
          entry["topk_sequence_id"] = seq_id
          entry["topk_k"] = k
          entry["topk_length"] = length
        new_seqs.append(entry)
        stripped_any = True
        continue
    new_seqs.append(seq)
  if not stripped_any:
    return compacted, []
  out = dict(compacted)
  out["sequences"] = new_seqs
  return out, blobs


def _array_to_le_bytes(code: str, values: Sequence[Any]) -> bytes:
  arr = values if isinstance(values, array) and values.typecode == code else array(code, values)
  if not _LITTLE_ENDIAN:
    arr = array(code, arr)
    arr.byteswap()
  return arr.tobytes()


def _le_bytes_to_array(code: str, raw: bytes) -> array:
  arr = array(code)
  arr.frombytes(raw)
  if not _LITTLE_ENDIAN:
    arr.byteswap()
  return arr


def pack_topk_arrays(token_ids: Sequence[int], logprobs: Sequence[float], k: int, length: int) -> dict[str, Any]:
  """Pack flat `[length, k]` int32 token IDs and float32 logprobs as base64 little-endian strings.

  The byte layout matches `tinker_public_pb2.TopkLogprobs` directly so the API server can forward
  decoded bytes straight into the protobuf response without Python per-token loops.
  """
  k = int(k)
  length = int(length)
  if length <= 0 or k <= 0:
    return {"topk_token_ids_b64": "", "topk_logprobs_b64": "", "topk_k": k, "topk_length": length}
  expected = length * k
  if len(token_ids) != expected or len(logprobs) != expected:
    raise ValueError(f"Expected {expected} top-k entries for length={length}, k={k}; got {len(token_ids)} and {len(logprobs)}")
  return {
    "topk_token_ids_b64": base64.b64encode(_array_to_le_bytes("i", token_ids)).decode("ascii"),
    "topk_logprobs_b64": base64.b64encode(_array_to_le_bytes("f", logprobs)).decode("ascii"),
    "topk_k": k,
    "topk_length": length,
  }


def pack_topk_rows(rows: Sequence[Any], k: int = 0) -> dict[str, Any]:
  """Pack legacy per-position `[(token_id, logprob), ...]` rows into the flat binary base64 wire format."""
  length = len(rows)
  inferred_k = int(k) or max((len(row) for row in rows if row), default=0)
  if length == 0 or inferred_k <= 0:
    return {"topk_token_ids_b64": "", "topk_logprobs_b64": "", "topk_k": inferred_k, "topk_length": length}
  total = length * inferred_k
  ids = [0] * total
  lps = [TOPK_MASK_LOGPROB] * total
  inf = _INF
  mask = TOPK_MASK_LOGPROB
  for pos, row in enumerate(rows):
    if not row:
      continue
    base = pos * inferred_k
    limit = inferred_k if len(row) > inferred_k else len(row)
    for j in range(limit):
      tid, lp = row[j]
      ids[base + j] = int(tid)
      fval = float(lp)
      lps[base + j] = fval if (fval > -9999.0 and fval != inf) else mask
  return pack_topk_arrays(ids, lps, inferred_k, length)


def unpack_topk_b64(seq: Mapping[str, Any]) -> tuple[bytes, bytes, int, int] | None:
  """Return `(token_ids_le_bytes, logprobs_le_bytes, k, length)` if `seq` carries binary top-K fields."""
  ids_b64 = seq.get("topk_token_ids_b64")
  lps_b64 = seq.get("topk_logprobs_b64")
  if ids_b64 is None or lps_b64 is None:
    return None
  k = int(seq.get("topk_k") or 0)
  length = int(seq.get("topk_length") or 0)
  if length <= 0 or k <= 0:
    return b"", b"", k, length
  return base64.b64decode(ids_b64), base64.b64decode(lps_b64), k, length


def decode_topk_rows(seq: Mapping[str, Any]) -> list[list[list[int | float]]] | None:
  """Decode binary top-K fields back to legacy nested `[[tid, lp], ...]` rows for JSON HTTP clients."""
  unpacked = unpack_topk_b64(seq)
  if unpacked is None:
    return None
  ids_bytes, lps_bytes, k, length = unpacked
  if length <= 0 or k <= 0:
    return [[] for _ in range(max(0, length))]
  ids = _le_bytes_to_array("i", ids_bytes)
  lps = _le_bytes_to_array("f", lps_bytes)
  rows: list[list[list[int | float]]] = []
  for pos in range(length):
    base = pos * k
    end = k
    while end > 0 and ids[base + end - 1] == 0 and lps[base + end - 1] <= -99990.0:
      end -= 1
    rows.append([[int(ids[base + j]), float(lps[base + j])] for j in range(end)])
  return rows


def compact_sample_result(result: dict[str, Any]) -> dict[str, Any]:
  """Convert any legacy nested `topk_logprobs` lists in a sample result into compact binary base64 fields."""
  if result.get("type") not in ("sample", "sample_completed"):
    return result
  sequences = result.get("sequences")
  has_legacy_seq = isinstance(sequences, list) and any(
    isinstance(seq, dict) and seq.get("topk_logprobs") is not None and "topk_token_ids_b64" not in seq for seq in sequences
  )
  has_legacy_prompt = result.get("topk_prompt_logprobs") is not None and "topk_prompt_token_ids_b64" not in result
  if not has_legacy_seq and not has_legacy_prompt:
    return result
  out = dict(result)
  if has_legacy_seq:
    new_seqs = []
    for seq in sequences:
      if isinstance(seq, dict) and seq.get("topk_logprobs") is not None and "topk_token_ids_b64" not in seq:
        packed = pack_topk_rows(seq["topk_logprobs"], int(seq.get("topk_k") or 0))
        entry = {key: val for key, val in seq.items() if key != "topk_logprobs"}
        entry.update(packed)
        new_seqs.append(entry)
      else:
        new_seqs.append(seq)
    out["sequences"] = new_seqs
  if has_legacy_prompt:
    packed_prompt = pack_topk_rows(result["topk_prompt_logprobs"], int(result.get("topk_prompt_k") or 0))
    out.pop("topk_prompt_logprobs", None)
    out["topk_prompt_token_ids_b64"] = packed_prompt["topk_token_ids_b64"]
    out["topk_prompt_logprobs_b64"] = packed_prompt["topk_logprobs_b64"]
    out["topk_prompt_k"] = packed_prompt["topk_k"]
    out["topk_prompt_length"] = packed_prompt["topk_length"]
  return out


def stream_key(pool: str) -> str:
  return f"open_rl:sampling:{pool}"


def compact_prompt(record: dict[str, Any]) -> dict[str, Any]:
  """A json.loads object_hook that holds a prompt as array('I'), four bytes a token against about 36 as a list of ints,
  and drops each list as soon as its record is read. A prompt array('I') cannot hold stays the list, for vLLM to refuse."""
  if isinstance(tokens := record.get("prompt_token_ids"), list):
    try:
      record["prompt_token_ids"] = array("I", tokens)
    except (OverflowError, TypeError):
      pass
  return record


def idempotency_key(pool: str, key: str) -> str:
  return f"open_rl:sampling:{pool}:idem:{key}"


def future_key(request_id: str) -> str:
  return f"open_rl:future:{request_id}"


def job_of(r: dict[str, Any]) -> str:
  """The job that asked for the record. Records accepted before the API server named the job group under their model."""
  return r.get("job") or r["model"]


def job_and_revision(fields: dict[str, str]) -> tuple[str, str]:
  """An entry's job and revision without decoding its prompt. Entries accepted before the stream held both fields
  decode the record."""
  if "job" in fields:
    return fields["job"], fields["revision"]
  record = json.loads(fields["record"], object_hook=compact_prompt)
  return job_of(record), record["revision"]


def accepted_at(r: dict[str, Any]) -> float:
  """When the record's request was accepted. A stream id starts with that time in milliseconds."""
  return int(r["entry_id"].split("-")[0]) / 1000


def entry_record(entry_id: str, fields: dict[str, str]) -> dict[str, Any]:
  return {**json.loads(fields["record"], object_hook=compact_prompt), "entry_id": entry_id}


class SamplingStore:
  def __init__(self, client: redis.Redis, topk_redis: redis.Redis | None = None):
    self.redis = client
    self._topk_redis = topk_redis

  def _get_topk_redis(self) -> redis.Redis | None:
    if self._topk_redis is not None:
      return self._topk_redis
    url = topk_redis_url()
    if not url:
      return None
    self._topk_redis = redis.Redis.from_url(url, decode_responses=False)
    return self._topk_redis

  async def accept(self, record: dict[str, Any]) -> str:
    """The new request's id, or the id already stored under its idempotency key."""
    # The job and revision get fields of their own, so the API server reads them without decoding prompts.
    fields = {"record": json.dumps(record), "job": job_of(record), "revision": record["revision"]}
    stream = stream_key(record["pool"])
    if not record.get("idempotency_key"):
      await self.redis.xadd(stream, fields)
      return record["request_id"]
    key = idempotency_key(record["pool"], record["idempotency_key"])

    async def add(pipe) -> str:
      if existing := await pipe.get(key):
        return existing
      pipe.multi()
      pipe.set(key, record["request_id"], ex=PENDING_TTL_SECONDS)
      pipe.xadd(stream, fields)
      return record["request_id"]

    return await self.redis.transaction(add, key, value_from_callable=True)

  async def pending(self, pool: str, limit: int | None = 1000, after: str = "0-0") -> list[dict[str, Any]]:
    """Pending records in accept order. The dispatcher holds every one until its result is set, so prompts come back compact."""
    entries = await self.redis.xrange(stream_key(pool), min=f"({after}", count=limit)
    return [entry_record(entry_id, fields) for entry_id, fields in entries]

  async def wait_for_new(self, pool: str, after: str, timeout_ms: int) -> None:
    await self.redis.xread({stream_key(pool): after}, count=1, block=timeout_ms)

  async def set_result(self, record: dict[str, Any], result: dict[str, Any], started_at: float | None = None) -> bool:
    """Save the first final result and drop the pending entry. False if it already has one. A saved result is recorded
    as a sample its client got, started at started_at, or when the request was accepted."""
    stream, future, entry_id = stream_key(record["pool"]), future_key(record["request_id"]), record["entry_id"]
    topk_blobs: list[tuple[str, bytes]] = []
    if record.get("record_stability_info"):
      stripped, topk_blobs = extract_topk_blobs_for_redis(record["request_id"], result)
      payload = json.dumps(stripped)
    else:
      payload = json.dumps(compact_sample_result(result))

    if topk_blobs:
      cache = self._get_topk_redis()
      if cache is None:
        raise RuntimeError(
          "record_stability_info requires OPEN_RL_TOPK_REDIS_URL to be configured (refusing to write top-K blobs to control-plane Redis)"
        )
      ttl = int(os.getenv("OPEN_RL_TOPK_CACHE_TTL_SECONDS", str(TOPK_CACHE_TTL_SECONDS)))
      async with cache.pipeline(transaction=False) as topk_pipe:
        for seq_id, blob in topk_blobs:
          topk_pipe.set(topk_cache_key(seq_id), blob, ex=ttl)
        await topk_pipe.execute()

    async def save(pipe) -> bool:
      if not await pipe.xrange(stream, entry_id, entry_id):
        return False
      pipe.multi()
      pipe.rpush(future, payload)
      pipe.expire(future, RESULT_TTL_SECONDS)
      pipe.xdel(stream, entry_id)
      if key := record.get("idempotency_key"):
        pipe.expire(idempotency_key(record["pool"], key), RESULT_TTL_SECONDS)
      return True

    # Every set_result writes the result key, so watching it lets only one through.
    saved = await self.redis.transaction(save, future, value_from_callable=True)
    if saved:
      sample_answered(job_of(record), record["pool"], record["request_id"], result, started_at or accepted_at(record))
    return saved

  async def entries(self, stream: str, until: str = "+"):
    """The stream's entries up to `until`, a page at a time."""
    after = "-"
    while page := await self.redis.xrange(stream, min=after, max=until, count=SWEEP_PAGE):
      for entry in page:
        yield entry
      after = f"({page[-1][0]}"

  async def fail_older_than(self, seconds: float, result: dict[str, Any]) -> int:
    """Saves `result` for every pending request, in any pool, accepted more than `seconds` ago. Returns how many."""
    cutoff, failed = str(int((time.time() - seconds) * 1000)), 0
    async for stream in self.redis.scan_iter(match=stream_key("*"), _type="stream"):
      async for entry_id, fields in self.entries(stream, cutoff):
        failed += await self.set_result(entry_record(entry_id, fields), result)
    return failed

  async def answered(self, request_ids: list[str]) -> set[str]:
    """The requests among `request_ids` that have a result."""
    async with self.redis.pipeline(transaction=False) as pipe:
      for request_id in request_ids:
        pipe.exists(future_key(request_id))
      found = await pipe.execute()
    return {request_id for request_id, exists in zip(request_ids, found) if exists}

  async def pools(self) -> list[str]:
    """Every pool with a stream, whether or not it has pending requests."""
    return [stream.removeprefix(stream_key("")) async for stream in self.redis.scan_iter(match=stream_key("*"), _type="stream")]

  async def pending_jobs(self, pool: str) -> set[str]:
    """The jobs with a pending request in the pool."""
    return {job_and_revision(fields)[0] async for _, fields in self.entries(stream_key(pool))}

  async def fail_job(self, pool: str, job: str, result: dict[str, Any]) -> int:
    """Saves `result` for every pending request of `job` in `pool`. Returns how many."""
    failed = 0
    async for entry_id, fields in self.entries(stream_key(pool)):
      if job_and_revision(fields)[0] == job:
        failed += await self.set_result(entry_record(entry_id, fields), result)
    return failed

  async def delete_if_empty(self, pool: str) -> bool:
    """Deletes the pool's stream when nothing is pending in it, since set_result's XDEL leaves the empty stream behind
    and Redis never evicts it. Watching the stream keeps a request accepted meanwhile. Returns whether it deleted."""
    stream = stream_key(pool)

    async def delete(pipe) -> bool:
      if await pipe.xlen(stream):
        return False
      pipe.multi()
      pipe.delete(stream)
      return True

    return await self.redis.transaction(delete, stream, value_from_callable=True)

  async def pinned_revisions(self, pool: str) -> set[str]:
    """Revisions that pending requests still name, so their weights must stay."""
    return {job_and_revision(fields)[1] async for _, fields in self.entries(stream_key(pool))} - {""}
