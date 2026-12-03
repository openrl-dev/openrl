"""Starts a multi-chip TPU trainer: one torchrun rank per TPU chip of the node.

torch_tpu's ranks find each other through the slice settings that
`python -m torch.tpu.distributed` prints, so every rank must start with them in
its environment."""

import os
import shlex
import subprocess
import sys


def slice_env(output: str) -> dict[str, str]:
  """The NAME=value lines of the output, with an optional `export ` prefix and shell quotes."""
  env = {}
  for line in output.splitlines():
    name, sep, value = line.strip().removeprefix("export ").partition("=")
    if sep and name.isidentifier():
      env[name] = " ".join(shlex.split(value))
  return env


def check_world(env: dict[str, str], requested: int) -> int:
  """The node's TPU device count, which must be what the job asked for, since the trainer holds the whole node."""
  if "WORLD_SIZE" not in env:
    raise RuntimeError("python -m torch.tpu.distributed printed no WORLD_SIZE")
  world = int(env["WORLD_SIZE"])
  if world != requested:
    raise RuntimeError(f"openrl.trainer_device_count={requested} but this node has {world} TPU devices")
  return world


def launch_command(world: int, args: list[str]) -> list[str]:
  return [sys.executable, "-u", "-m", "torch.distributed.run", f"--nproc-per-node={world}", "-m", "server.training_requests_processor", *args]


def main() -> None:
  # Its logs go to stderr and stay visible in the pod log; stdout holds only the settings.
  found = subprocess.run([sys.executable, "-m", "torch.tpu.distributed"], check=True, stdout=subprocess.PIPE, text=True)
  found_env = slice_env(found.stdout)
  # The device count comes from the tool alone, never from a WORLD_SIZE the pod already had.
  requested = int(os.environ["OPEN_RL_TRAINER_DEVICE_COUNT"])
  world = check_world(found_env, requested)
  # The exec replaces this process, so this line is all the pod log shows of what the node reported.
  topology = found_env.get("TORCH_TPU_TOPOLOGY", "unknown")
  found_line = f"[tpu_launch] {world} TPU devices (topology {topology}), openrl.trainer_device_count={requested}"
  print(f"{found_line}; starting one trainer process per device", flush=True)
  command = launch_command(world, sys.argv[1:])
  os.execvpe(command[0], command, {**os.environ, **found_env})


if __name__ == "__main__":
  main()
