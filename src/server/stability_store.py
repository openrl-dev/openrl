"""Key-value store interface and backends for per-sequence top-K stability blobs."""

import os
import re
import threading
import time
from abc import ABC, abstractmethod
from collections import OrderedDict
from collections.abc import Mapping, Sequence

import redis as sync_redis
import redis.asyncio as redis

STABILITY_REDIS_URL_ENV = "OPEN_RL_TOPK_REDIS_URL"
STABILITY_TTL_SECONDS = 3600
STABILITY_MGET_BATCH_SIZE = 64
LOCAL_STABILITY_MAX_ENTRIES = 4096
LOCAL_STABILITY_MAX_BYTES = 512 * 1024 * 1024

_SEQUENCE_ID_RE = re.compile(r"^[A-Za-z0-9_.:-]{1,256}$")


def stability_redis_url() -> str | None:
  """Return the dedicated volatile stability cache Redis URL, or None if unset."""
  return os.getenv(STABILITY_REDIS_URL_ENV) or None


def validate_sequence_id(sequence_id: str) -> str:
  """Validate a sequence_id before constructing a stability cache key."""
  if not isinstance(sequence_id, str) or not _SEQUENCE_ID_RE.match(sequence_id):
    raise ValueError(f"Invalid top-K sequence_id {sequence_id!r}")
  return sequence_id


def stability_key(sequence_id: str) -> str:
  return f"open_rl:topk:{validate_sequence_id(sequence_id)}"


class StabilityStore(ABC):
  """Minimal put/get store for per-sequence top-K stability blobs."""

  @abstractmethod
  async def put(
    self,
    entries: Mapping[str, bytes] | Sequence[tuple[str, bytes]],
    *,
    ttl_seconds: int = STABILITY_TTL_SECONDS,
  ) -> None:
    """Store `(sequence_id, blob)` entries with write-once (NX) and TTL expiry semantics."""

  @abstractmethod
  def get(self, sequence_ids: Sequence[str]) -> dict[str, bytes]:
    """Synchronously fetch blobs for `sequence_ids`, returning a mapping of found IDs to bytes."""


class RedisStabilityStore(StabilityStore):
  """Dedicated volatile Redis backend for top-K stability blobs."""

  def __init__(
    self,
    url: str | None = None,
    *,
    async_client: redis.Redis | None = None,
    sync_client: sync_redis.Redis | None = None,
    mget_batch_size: int = STABILITY_MGET_BATCH_SIZE,
  ):
    if url is None and async_client is None and sync_client is None:
      raise ValueError("RedisStabilityStore requires a Redis URL or client")
    self._url = url
    self._async_redis = async_client
    self._sync_redis = sync_client
    self._mget_batch_size = max(1, mget_batch_size)

  def _get_async_client(self) -> redis.Redis:
    if self._async_redis is None:
      assert self._url is not None
      self._async_redis = redis.Redis.from_url(self._url, decode_responses=False)
    return self._async_redis

  def _get_sync_client(self) -> sync_redis.Redis:
    if self._sync_redis is None:
      assert self._url is not None
      self._sync_redis = sync_redis.Redis.from_url(self._url, decode_responses=False)
    return self._sync_redis

  async def put(
    self,
    entries: Mapping[str, bytes] | Sequence[tuple[str, bytes]],
    *,
    ttl_seconds: int = STABILITY_TTL_SECONDS,
  ) -> None:
    pairs = list(entries.items()) if isinstance(entries, Mapping) else list(entries)
    if not pairs:
      return
    async with self._get_async_client().pipeline(transaction=False) as pipe:
      for seq_id, blob in pairs:
        pipe.set(stability_key(seq_id), blob, ex=ttl_seconds, nx=True)
      await pipe.execute()

  def get(self, sequence_ids: Sequence[str]) -> dict[str, bytes]:
    unique_ids = list(dict.fromkeys(validate_sequence_id(sid) for sid in sequence_ids))
    if not unique_ids:
      return {}
    client = self._get_sync_client()
    out: dict[str, bytes] = {}
    for start in range(0, len(unique_ids), self._mget_batch_size):
      chunk_ids = unique_ids[start : start + self._mget_batch_size]
      keys = [stability_key(sid) for sid in chunk_ids]
      values = client.mget(keys)
      for sid, raw in zip(chunk_ids, values, strict=True):
        if raw is not None:
          out[sid] = bytes(raw)
    return out


class InMemoryStabilityStore(StabilityStore):
  """Bounded process-local LRU store with NX and TTL expiry (for single-process mode and tests)."""

  def __init__(
    self,
    max_entries: int = LOCAL_STABILITY_MAX_ENTRIES,
    max_bytes: int = LOCAL_STABILITY_MAX_BYTES,
  ):
    self._max_entries = max_entries
    self._max_bytes = max_bytes
    self._entries: OrderedDict[str, tuple[bytes, float]] = OrderedDict()
    self._total_bytes = 0
    self._lock = threading.Lock()

  def _purge_expired(self, now: float) -> None:
    expired = [sid for sid, (_, exp) in self._entries.items() if now >= exp]
    for sid in expired:
      blob, _ = self._entries.pop(sid)
      self._total_bytes -= len(blob)

  async def put(
    self,
    entries: Mapping[str, bytes] | Sequence[tuple[str, bytes]],
    *,
    ttl_seconds: int = STABILITY_TTL_SECONDS,
  ) -> None:
    pairs = list(entries.items()) if isinstance(entries, Mapping) else list(entries)
    if not pairs:
      return
    now = time.monotonic()
    expires_at = now + ttl_seconds
    with self._lock:
      self._purge_expired(now)
      for seq_id, blob in pairs:
        validate_sequence_id(seq_id)
        if len(blob) > self._max_bytes:
          continue
        if seq_id in self._entries:
          continue
        self._entries[seq_id] = (blob, expires_at)
        self._total_bytes += len(blob)
        while len(self._entries) > self._max_entries or self._total_bytes > self._max_bytes:
          _, (evicted, _) = self._entries.popitem(last=False)
          self._total_bytes -= len(evicted)

  def get(self, sequence_ids: Sequence[str]) -> dict[str, bytes]:
    unique_ids = list(dict.fromkeys(validate_sequence_id(sid) for sid in sequence_ids))
    if not unique_ids:
      return {}
    now = time.monotonic()
    out: dict[str, bytes] = {}
    with self._lock:
      self._purge_expired(now)
      for sid in unique_ids:
        entry = self._entries.get(sid)
        if entry is not None:
          self._entries.move_to_end(sid)
          out[sid] = entry[0]
    return out


_LOCAL_STABILITY_STORE = InMemoryStabilityStore()


def get_local_stability_store() -> InMemoryStabilityStore:
  return _LOCAL_STABILITY_STORE


def get_stability_store(*, require_remote: bool = False) -> StabilityStore | None:
  """Return a RedisStabilityStore when OPEN_RL_TOPK_REDIS_URL is configured.

  When unset, returns None if `require_remote=True` (multi-process mode) or the
  shared process-local InMemoryStabilityStore otherwise.
  """
  url = stability_redis_url()
  if url:
    return RedisStabilityStore(url)
  return None if require_remote else _LOCAL_STABILITY_STORE
