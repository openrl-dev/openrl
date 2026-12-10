"""Shared E2E helpers: env config, metadata tags, and OpenRL client lifecycle."""

from __future__ import annotations

import json
import os
import re
import threading
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any, cast

try:
  import tinker
  from tinker import types
except ImportError:
  tinker = cast(Any, None)
  types = cast(Any, None)

MODEL_ID_RE = re.compile(r"(?:initialized for (?:model|session) |model_id=|tinker://)([a-f0-9-]+)")
_TAG_LOCK = threading.Lock()


def base_url() -> str:
  url = (os.getenv("BASE_URL") or os.getenv("OPEN_RL_BASE_URL", "")).rstrip("/")
  assert url, "Set BASE_URL=http://... or run via `./tests/e2e/run.sh test ...`"
  return url


def model_name() -> str:
  return os.getenv("MODEL", "Qwen/Qwen2.5-0.5B-Instruct")


def accel() -> str:
  return os.getenv("ACCEL", "gpu")


def steps() -> int:
  return int(os.getenv("STEPS", "5"))


def log_root() -> Path:
  return Path(os.getenv("E2E_LOG_DIR", "/tmp/open-rl-e2e"))


def http_json(path: str, payload: dict[str, Any] | None = None) -> Any:
  req = urllib.request.Request(
    f"{base_url()}{path}",
    data=json.dumps(payload).encode() if payload else None,
    headers={"Content-Type": "application/json"},
  )
  with urllib.request.urlopen(req, timeout=15) as r:
    return json.loads(r.read() or b"{}")


def delete_model(model_id: str) -> None:
  try:
    http_json("/api/v1/delete_model", {"model_id": model_id})
  except Exception as exc:
    print(f"[e2e] delete_model warning for {model_id}: {exc}")


def build_tags(*, mode: str = "lora", recipe: str = "rl", **metadata: str) -> dict[str, str]:
  tags: dict[str, str] = {"recipe": recipe}
  if mode == "full":
    tags["fine_tuning_type"] = "full"
    if ws := (os.getenv("WEIGHT_SYNC") or os.getenv("OPEN_RL_WEIGHT_SYNC_STRATEGY", "")):
      tags["weight_sync"] = ws
  if accel() != "gpu":
    tags["trainer_accel_prefs"] = tags["sampler_accel_prefs"] = accel()
  if mode == "full" and accel() == "tpu":
    tags.setdefault("exclusive", "true")
  for env_k, tag_k in (
    ("TRAINER_BACKEND", "trainer_backend"),
    ("TRAINER_DTYPE", "trainer_dtype"),
    ("SAMPLER_DTYPE", "sampler_dtype"),
    ("MASTER_DTYPE", "master_dtype"),
  ):
    if v := os.getenv(env_k):
      tags.setdefault(tag_k, v)
  tags.update(metadata)
  return tags


@contextmanager
def scoped_tags(tags: dict[str, str]) -> Iterator[None]:
  encoded = ",".join(f"openrl.{k}={v}" for k, v in sorted(tags.items()))
  with _TAG_LOCK:
    prev = os.environ.get("TINKER_TAGS")
    os.environ["TINKER_TAGS"] = encoded
    try:
      yield
    finally:
      os.environ.pop("TINKER_TAGS", None) if prev is None else os.environ.__setitem__("TINKER_TAGS", prev)


@contextmanager
def open_model(
  base_model: str | None = None,
  *,
  mode: str = "lora",
  recipe: str = "rl",
  from_state: str | None = None,
  **metadata: str,
) -> Iterator[tuple[Any, Any]]:
  assert tinker is not None, "Run E2E tests in the examples environment (`./tests/e2e/run.sh test ...`)"
  target_model = base_model or model_name()
  client = tinker.ServiceClient(api_key=os.getenv("TINKER_API_KEY", "tml-dummy-key"), base_url=base_url())
  with scoped_tags(build_tags(mode=mode, recipe=recipe, **metadata)):
    fut = (
      client.create_training_client_from_state(from_state, base_model=target_model)
      if from_state
      else client.create_lora_training_client(base_model=target_model, rank=16, seed=0, train_attn=True, train_mlp=True, train_unembed=False)
    )
  trainer, ok = fut.result(), False
  try:
    yield trainer, trainer.get_tokenizer()
    ok = True
  finally:
    delete_model(trainer.model_id)
    try:
      client.close("success" if ok else "errored").result()
    except Exception:
      pass
