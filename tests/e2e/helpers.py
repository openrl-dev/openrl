"""Shared E2E helpers: env config, metadata tags, OpenRL client lifecycle, and Tinker script runner."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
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

REPO_ROOT = Path(os.getenv("OPEN_RL_ROOT") or Path(__file__).resolve().parents[2])
MODEL_ID_RE = re.compile(r"(?:initialized for model |model_id=|tinker://)([a-z0-9-]+(?::train:\d+)?)")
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
  for env_k, tag_k in (("TRAINER_BACKEND", "trainer_backend"), ("SAMPLER_DTYPE", "sampler_dtype")):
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
  user_metadata = {f"openrl.{k}": v for k, v in build_tags(mode=mode, recipe=recipe, **metadata).items()}
  client = tinker.ServiceClient(user_metadata=user_metadata, api_key=os.getenv("TINKER_API_KEY", "tml-dummy-key"), base_url=base_url())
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


def run_script(name: str, args: list[str], *, mode: str = "lora", recipe: str = "rl", **metadata: str) -> list[dict[str, Any]]:
  """Run any Tinker script with OpenRL metadata tags, model cleanup on exit, and metrics.jsonl loading."""
  log_dir = log_root() / name
  shutil.rmtree(log_dir, ignore_errors=True)
  log_dir.mkdir(parents=True, exist_ok=True)
  tags = build_tags(mode=mode, recipe=recipe, **metadata)
  env = {
    **os.environ,
    "PYTHONUNBUFFERED": "1",
    "BASE_URL": base_url(),
    "OPEN_RL_BASE_URL": base_url(),
    "TINKER_BASE_URL": base_url(),
    "E2E_LOG_DIR": str(log_dir),
    "TINKER_API_KEY": os.getenv("TINKER_API_KEY", "tml-dummy-key"),
    "TINKER_TAGS": ",".join(f"openrl.{k}={v}" for k, v in sorted(tags.items())),
    "PYTHONPATH": f"{REPO_ROOT / 'examples'}:{os.environ['PYTHONPATH']}" if os.environ.get("PYTHONPATH") else str(REPO_ROOT / "examples"),
  }
  lines: list[str] = []
  try:
    with subprocess.Popen(
      [sys.executable, *args], cwd=REPO_ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1
    ) as proc:
      try:
        assert proc.stdout is not None
        for line in proc.stdout:
          sys.stdout.write(line)
          sys.stdout.flush()
          lines.append(line)
        rc = proc.wait()
      except BaseException:
        proc.terminate()
        try:
          proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
          proc.kill()
          proc.wait()
        raise
    assert rc == 0, f"{name} exited {rc}"
  finally:
    output = "".join(lines)
    mids = set(MODEL_ID_RE.findall(output))
    if (ckpt := log_dir / "checkpoints.jsonl").exists():
      mids.update(re.findall(r"tinker://([a-z0-9-]+(?::train:\d+)?)/", ckpt.read_text()))
    for mid in sorted(mids):
      delete_model(mid)
  metrics = log_dir / "metrics.jsonl"
  return [json.loads(line) for line in metrics.read_text().splitlines() if line.strip()] if metrics.exists() else []
