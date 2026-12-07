"""Starts `vllm serve` for a routed pool replica, with the engine settings computed on this pod for its GPU."""

import json
import os

from server.vllm_options import SAMPLER_PORT, serve_args, tensor_parallel_size


def main() -> None:
  base_model = os.environ["BASE_MODEL"]
  # Pre-fetch once before vLLM spawns tensor-parallel workers so they do not race on shared HF cache lock files.
  if tensor_parallel_size() > 1 and not os.path.isdir(base_model):
    from huggingface_hub import snapshot_download

    snapshot_download(base_model)
  # The pool's EPP subscribes to these events at llm-d's default port and topic prefix; the topic names the pod and the served model.
  topic = f"kv@{os.environ['POD_IP']}:{SAMPLER_PORT}@{base_model}"
  kv_events = {"enable_kv_cache_events": True, "publisher": "zmq", "endpoint": "tcp://*:5557", "topic": topic}
  args = serve_args(base_model, os.environ.get("OPEN_RL_FINE_TUNING_TYPE") == "lora")
  os.execvp("vllm", ["vllm", "serve", *args, "--kv-events-config", json.dumps(kv_events)])


if __name__ == "__main__":
  main()
