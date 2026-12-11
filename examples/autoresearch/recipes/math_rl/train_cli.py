"""CLI wrapper around tinker_cookbook.recipes.math_rl.train for OpenRL jobs."""

import asyncio
import json
import logging
import os
import re
import urllib.request
from pathlib import Path

import chz
from tinker.types import LossFnType
from tinker_cookbook import cli_utils
from tinker_cookbook.recipes.math_rl.train import CLIConfig, cli_main

MODEL_ID_RE = re.compile(r"(?:initialized for model |model_id=|tinker://)([a-z0-9-]+(?::train:\d+)?)")


def default_renderer(model_name: str) -> str:
  if "gemma" in model_name.lower():
    import recipes.math_rl.train_gemma  # noqa: F401  # registers the gemma4 renderer

    return "gemma4"
  if "Qwen3" in model_name and "Instruct" not in model_name:
    return "qwen3"
  if "Instruct" in model_name or "Qwen2.5" in model_name:
    return "qwen3_instruct"
  return "qwen3"


def delete_model(base_url: str, model_id: str) -> None:
  req = urllib.request.Request(
    f"{base_url.rstrip('/')}/api/v1/delete_model",
    data=json.dumps({"model_id": model_id}).encode(),
    headers={"Content-Type": "application/json"},
  )
  try:
    with urllib.request.urlopen(req, timeout=15):
      pass
  except Exception as exc:
    logging.warning("delete_model failed for %s: %s", model_id, exc)


@chz.chz
class OpenRLCLIConfig(CLIConfig):
  # tinker-cookbook 0.7.1 defaults to stable_reinforce, which OpenRL's trainer does not implement.
  loss_fn: LossFnType = "importance_sampling"
  behavior_if_log_dir_exists: cli_utils.LogdirBehavior = "delete"


if __name__ == "__main__":
  os.environ.setdefault("TINKER_API_KEY", "tml-dummy-key")
  cli_config = chz.entrypoint(OpenRLCLIConfig)
  if cli_config.renderer_name is None:
    cli_config = chz.replace(cli_config, renderer_name=default_renderer(cli_config.model_name))
  elif cli_config.renderer_name == "gemma4":
    import recipes.math_rl.train_gemma  # noqa: F401

  captured: set[str] = set()

  class Tracker(logging.Handler):
    def emit(self, record: logging.LogRecord) -> None:
      captured.update(MODEL_ID_RE.findall(record.getMessage()))

  tracker = Tracker()
  sdk_logger = logging.getLogger("tinker")
  sdk_logger.addHandler(tracker)
  try:
    asyncio.run(cli_main(cli_config))
  finally:
    sdk_logger.removeHandler(tracker)
    if cli_config.log_path and (log_file := Path(cli_config.log_path) / "logs.log").exists():
      captured.update(MODEL_ID_RE.findall(log_file.read_text(errors="replace")))
    if cli_config.base_url:
      for mid in sorted(captured):
        delete_model(cli_config.base_url, mid)
