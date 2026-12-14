"""Countdown RL reproduction script for OpenRL + top-K stability cache (PR #503).

Reproduces the off-policy training-inference mismatch experiments supported by
OpenRL once PR #503 (`record_stability_info` + isolated top-K Redis cache) is
merged, comparing importance sampling (`is`), masked importance sampling (`mis`),
and score-centered MIS (`sc_mis`) on `Qwen/Qwen3-0.6B` Countdown:

  1. GPU Trainer + Varied Sampler:
     - H100 BF16:     --trainer-accel gpu --sampler-accel gpu --sampler-dtype bfloat16
     - H100 FP8:      --trainer-accel gpu --sampler-accel gpu --sampler-dtype fp8
     - TPU v6e BF16:  --trainer-accel gpu --sampler-accel tpu --sampler-dtype bfloat16
     - TPU v6e FP8:   --trainer-accel gpu --sampler-accel tpu --sampler-dtype fp8

  2. TPU Trainer (BF16) + GPU or TPU Sampler:
     - TPU + H100 BF16:    --trainer-accel tpu --sampler-accel gpu --sampler-dtype bfloat16
     - TPU + H100 FP8:     --trainer-accel tpu --sampler-accel gpu --sampler-dtype fp8
     - TPU + TPU v6e BF16: --trainer-accel tpu --sampler-accel tpu --sampler-dtype bfloat16
     - TPU + TPU v6e FP8:  --trainer-accel tpu --sampler-accel tpu --sampler-dtype fp8

Server prerequisites:
  - Full fine-tuning (`openrl.fine_tuning_type=full`): `OPEN_RL_ENABLE_FFT=true` on the API server.
  - Score Centering (`--method sc_mis`): `OPEN_RL_TOPK_REDIS_URL=<redis-url>` on the API server
    and workers (for `record_stability_info=True`).
  - TPU sampler with `--method sc_mis`: set `VLLM_MAX_LOGPROBS=33` (or `>= topk_k + 1`) on TPU
    sampler pods, because TPU samplers default `VLLM_MAX_LOGPROBS=0`.
  - Optimizer note: OpenRL trainers currently use AdamW (`MasterWeightAdamW` when
    `--master-dtype float32`, `torch.optim.AdamW` when `--master-dtype bfloat16`); SGD is not
    yet exposed on the trainer API.

Example invocations (from repo root):
  # Dry-run config check (no server required)
  uv run --project examples python examples/score_centering/countdown_repro.py \\
    --method sc_mis --trainer-accel gpu --sampler-accel tpu --sampler-dtype fp8 --dry-run

  # GPU Trainer (BF16 compute, FP32 master weights) + TPU v6e FP8 Sampler, SC-MIS
  uv run --project examples python examples/score_centering/countdown_repro.py \\
    --base-url http://127.0.0.1:23500 --method sc_mis \\
    --trainer-accel gpu --sampler-accel tpu --sampler-dtype fp8 --steps 600

  # TPU Trainer (BF16) + GPU FP8 Sampler, MIS vs SC-MIS
  uv run --project examples python examples/score_centering/countdown_repro.py \\
    --base-url http://127.0.0.1:23500 --method sc_mis \\
    --trainer-accel tpu --sampler-accel gpu --sampler-dtype fp8 --steps 600
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import operator
import os
import random
import re
import statistics
import urllib.request
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

DEFAULT_BASE_URL = "http://127.0.0.1:23500"
METHODS = ("is", "mis", "sc_mis")
ACCELS = ("gpu", "tpu")
SAMPLER_DTYPES = ("bfloat16", "fp8", "fp8_per_block", "fp8_per_tensor", "float32")
MASTER_DTYPES = ("float32", "bfloat16")

_ANSWER_RE = re.compile(r"<answer>\s*(.*?)\s*</answer>", re.DOTALL | re.IGNORECASE)
_BIN_OPS = {
  ast.Add: operator.add,
  ast.Sub: operator.sub,
  ast.Mult: operator.mul,
  ast.Div: operator.truediv,
}


@dataclass(frozen=True)
class ReproConfig:
  base_model: str = "Qwen/Qwen3-0.6B"
  base_url: str = DEFAULT_BASE_URL
  log_dir: str = "artifacts/countdown_repro"
  method: str = "sc_mis"
  trainer_accel: str = "gpu"
  sampler_accel: str = "gpu"
  sampler_dtype: str = "bfloat16"
  master_dtype: str = "float32"
  exclusive: bool = False
  steps: int = 600
  prompts_per_step: int = 64
  samples_per_prompt: int = 8
  max_tokens: int = 512
  temperature: float = 1.0
  top_p: float = 1.0
  learning_rate: float = 1e-5
  grad_clip_norm: float = 1.0
  mis_rho_min: float = 0.5
  mis_rho_max: float = 5.0
  topk_k: int = 32
  seed: int = 0
  dry_run: bool = False


def build_parser() -> argparse.ArgumentParser:
  parser = argparse.ArgumentParser(description="Countdown RL reproduction for IS / MIS / SC-MIS on OpenRL.")
  parser.add_argument("--base-model", default="Qwen/Qwen3-0.6B")
  parser.add_argument("--base-url", default=os.getenv("TINKER_BASE_URL", os.getenv("BASE_URL", DEFAULT_BASE_URL)))
  parser.add_argument("--log-dir", default="artifacts/countdown_repro")
  parser.add_argument("--method", choices=METHODS, default="sc_mis", help="Off-policy correction method.")
  parser.add_argument("--trainer-accel", choices=ACCELS, default="gpu")
  parser.add_argument("--sampler-accel", choices=ACCELS, default="gpu")
  parser.add_argument("--sampler-dtype", choices=SAMPLER_DTYPES, default="bfloat16")
  parser.add_argument("--master-dtype", choices=MASTER_DTYPES, default="float32", help="float32=FP32 master+BF16 compute; bfloat16=pure BF16.")
  parser.add_argument("--exclusive", action="store_true", help="Request dedicated pods (auto-enabled when TPU is selected).")
  parser.add_argument("--steps", type=int, default=600)
  parser.add_argument("--prompts-per-step", type=int, default=64)
  parser.add_argument("--samples-per-prompt", type=int, default=8)
  parser.add_argument("--max-tokens", type=int, default=512)
  parser.add_argument("--temperature", type=float, default=1.0)
  parser.add_argument("--top-p", type=float, default=1.0)
  parser.add_argument("--learning-rate", "--lr", dest="learning_rate", type=float, default=1e-5, help="AdamW learning rate.")
  parser.add_argument("--grad-clip-norm", type=float, default=1.0)
  parser.add_argument("--mis-rho-min", type=float, default=0.5)
  parser.add_argument("--mis-rho-max", type=float, default=5.0)
  parser.add_argument("--topk-k", type=int, default=32, help="Top-K width for SC-MIS stability cache.")
  parser.add_argument("--seed", type=int, default=0)
  parser.add_argument("--dry-run", action="store_true", help="Print resolved OpenRL config and exit without connecting.")
  return parser


def parse_config(argv: list[str] | None = None) -> ReproConfig:
  args = build_parser().parse_args(argv)
  cfg = ReproConfig(**vars(args))
  if cfg.steps < 1 or cfg.prompts_per_step < 1 or cfg.samples_per_prompt < 1:
    raise ValueError("steps, prompts_per_step, and samples_per_prompt must be >= 1")
  if cfg.sampler_accel == "tpu" and cfg.sampler_dtype in ("fp8_per_block", "fp8_per_tensor"):
    raise ValueError(f"sampler_dtype={cfg.sampler_dtype!r} is GPU-only; use --sampler-dtype fp8 for TPU")
  if cfg.method == "sc_mis" and cfg.topk_k < 1:
    raise ValueError("sc_mis requires --topk-k >= 1")
  return cfg


def build_user_metadata(cfg: ReproConfig) -> dict[str, str]:
  """Build OpenRL `openrl.*` metadata for full fine-tuning across GPU/TPU and BF16/FP8."""
  exclusive = cfg.exclusive or "tpu" in (cfg.trainer_accel, cfg.sampler_accel)
  meta = {
    "openrl.fine_tuning_type": "full",
    "openrl.recipe": "rl",
    "openrl.trainer_accel_prefs": cfg.trainer_accel,
    "openrl.sampler_accel_prefs": cfg.sampler_accel,
    "openrl.sampler_dtype": cfg.sampler_dtype,
    "openrl.master_dtype": cfg.master_dtype,
    "openrl.fft_seed": str(cfg.seed),
  }
  if exclusive:
    meta["openrl.exclusive"] = "true"
  return meta


def build_loss_spec(cfg: ReproConfig) -> tuple[str, dict[str, float]]:
  """Return `(loss_fn, loss_fn_config)` matching OpenRL's off-policy loss API."""
  if cfg.method == "is":
    return "importance_sampling", {}
  if cfg.method == "mis":
    return "importance_sampling", {"mis_rho_min": cfg.mis_rho_min, "mis_rho_max": cfg.mis_rho_max}
  if cfg.method == "sc_mis":
    return "importance_sampling", {
      "mis_rho_min": cfg.mis_rho_min,
      "mis_rho_max": cfg.mis_rho_max,
      "score_centering": 1.0,
    }
  raise ValueError(f"Unknown method: {cfg.method!r}")


# *** Countdown task generator & verifier ***


def generate_countdown_problem(rng: random.Random, num_operands: int = 4) -> tuple[list[int], int]:
  """Generate a solvable Countdown problem `(numbers, target)`."""
  for _ in range(128):
    nums = [rng.randint(1, 25) for _ in range(num_operands)]
    acc = nums[0]
    for nxt in nums[1:]:
      op = rng.choice(("+", "-", "*"))
      if op == "+":
        acc += nxt
      elif op == "-":
        acc -= nxt
      else:
        acc *= nxt
    if 10 <= acc <= 999:
      rng.shuffle(nums)
      return nums, acc
  return [2, 3, 5, 7], 38


def format_countdown_prompt(numbers: list[int], target: int) -> str:
  nums_str = ", ".join(str(n) for n in numbers)
  return (
    f"Using the numbers [{nums_str}], create an arithmetic expression using +, -, *, / "
    f"that equals {target}. Use each number at most once. "
    f"Show your reasoning briefly and put only the final expression inside <answer>...</answer>.\n"
  )


def _eval_expr(node: ast.AST, used: list[int]) -> float:
  if isinstance(node, ast.Expression):
    return _eval_expr(node.body, used)
  if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
    used.append(node.value)
    return float(node.value)
  if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
    val = _eval_expr(node.operand, used)
    return val if isinstance(node.op, ast.UAdd) else -val
  if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
    left = _eval_expr(node.left, used)
    right = _eval_expr(node.right, used)
    if isinstance(node.op, ast.Div) and abs(right) < 1e-12:
      raise ZeroDivisionError("division by zero")
    return float(_BIN_OPS[type(node.op)](left, right))
  raise ValueError("disallowed expression node")


def score_countdown(completion: str, numbers: list[int], target: int) -> float:
  """Return 1.0 for exact target using allowed numbers, 0.1 for valid <answer> tag, else 0.0."""
  match = _ANSWER_RE.search(completion)
  if not match:
    return 0.0
  expr = match.group(1).strip().split("=")[0].strip()
  if not expr:
    return 0.1
  try:
    used: list[int] = []
    value = _eval_expr(ast.parse(expr, mode="eval"), used)
  except (SyntaxError, ValueError, ZeroDivisionError):
    return 0.1
  if not used:
    return 0.1
  avail = Counter(numbers)
  if any(count > avail[n] for n, count in Counter(used).items()):
    return 0.1
  return 1.0 if abs(value - target) < 1e-6 else 0.1


def build_datum(
  prompt_tokens: list[int],
  completion_tokens: list[int],
  logprobs: list[float],
  advantage: float,
  sequence_id: str | None = None,
) -> Any:
  """Construct a Tinker `Datum`, attaching provenance spans when `sequence_id` is provided."""
  from tinker import types

  tokens = prompt_tokens + completion_tokens
  prompt_pad = [0.0] * (len(prompt_tokens) - 1)
  datum = types.Datum(
    model_input=types.ModelInput.from_ints(tokens=tokens[:-1]),
    loss_fn_inputs={
      "target_tokens": tokens[1:],
      "weights": prompt_pad + [1.0] * len(completion_tokens),
      "logprobs": prompt_pad + logprobs,
      "advantages": prompt_pad + [advantage] * len(completion_tokens),
    },
  )
  if sequence_id:
    model_spans: list[Any] = [types.PromptProvenanceSpan(sequence_id=sequence_id, offset=0, length=len(prompt_tokens))]
    if len(completion_tokens) > 1:
      model_spans.append(types.SampledProvenanceSpan(sequence_id=sequence_id, offset=0, length=len(completion_tokens) - 1))
    loss_spans: list[Any] = []
    if len(prompt_tokens) > 1:
      loss_spans.append(types.PromptProvenanceSpan(sequence_id=sequence_id, offset=1, length=len(prompt_tokens) - 1))
    loss_spans.append(types.SampledProvenanceSpan(sequence_id=sequence_id, offset=0, length=len(completion_tokens)))
    datum = datum.with_provenance(model_input=model_spans, loss_fn_inputs=loss_spans)
  return datum


def _delete_model(base_url: str, model_id: str) -> None:
  try:
    req = urllib.request.Request(
      f"{base_url}/api/v1/delete_model",
      data=json.dumps({"model_id": model_id}).encode("utf-8"),
      headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req) as resp:
      resp.read()
  except Exception as exc:
    print(f"[countdown-repro] warning: failed to delete model {model_id}: {exc}")


def run(cfg: ReproConfig) -> None:
  user_metadata = build_user_metadata(cfg)
  loss_fn, loss_fn_config = build_loss_spec(cfg)
  use_stability_cache = cfg.method == "sc_mis"

  if cfg.dry_run:
    rng = random.Random(cfg.seed)
    nums, target = generate_countdown_problem(rng)
    summary = {
      "config": asdict(cfg),
      "user_metadata": user_metadata,
      "loss_fn": loss_fn,
      "loss_fn_config": loss_fn_config,
      "record_stability_info": use_stability_cache,
      "topk_sample_logprobs": cfg.topk_k if use_stability_cache else 0,
      "sample_problem": {"numbers": nums, "target": target, "prompt": format_countdown_prompt(nums, target)},
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return

  import tinker
  from tinker import types

  os.environ.setdefault("TINKER_API_KEY", "tml-dummy-key")
  os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

  log_dir = Path(cfg.log_dir)
  log_dir.mkdir(parents=True, exist_ok=True)
  metrics_path = log_dir / "metrics.jsonl"

  client = tinker.ServiceClient(
    api_key=os.getenv("TINKER_API_KEY", "tml-dummy-key"),
    base_url=cfg.base_url,
    user_metadata=user_metadata,
  )
  trainer = client.create_lora_training_client(
    base_model=cfg.base_model,
    seed=cfg.seed,
    user_metadata=user_metadata,
  )
  print(f"[countdown-repro] model_id={trainer.model_id} method={cfg.method} metadata={user_metadata}")

  rng = random.Random(cfg.seed)
  sampling_params = types.SamplingParams(max_tokens=cfg.max_tokens, temperature=cfg.temperature, top_p=cfg.top_p)
  topk_k = cfg.topk_k if use_stability_cache else 0

  try:
    tokenizer = trainer.get_tokenizer()
    for step in range(1, cfg.steps + 1):
      sampler = trainer.save_weights_and_get_sampling_client(record_stability_info=use_stability_cache)
      problems = [generate_countdown_problem(rng) for _ in range(cfg.prompts_per_step)]
      prompt_token_lists = [tokenizer.encode(format_countdown_prompt(nums, target), add_special_tokens=True) for nums, target in problems]

      futures = [
        sampler.sample(
          prompt=types.ModelInput.from_ints(tokens=ptoks),
          num_samples=cfg.samples_per_prompt,
          sampling_params=sampling_params,
          topk_sample_logprobs=topk_k,
        )
        for ptoks in prompt_token_lists
      ]

      datums: list[Any] = []
      all_rewards: list[float] = []
      for (nums, target), ptoks, fut in zip(problems, prompt_token_lists, futures):
        sequences = fut.result().sequences
        group_rewards = [score_countdown(tokenizer.decode(list(seq.tokens)), nums, target) for seq in sequences]
        all_rewards.extend(group_rewards)
        mean_r = statistics.fmean(group_rewards)
        for seq, r in zip(sequences, group_rewards):
          adv = r - mean_r
          ctoks, lps = list(seq.tokens), list(seq.logprobs or [])
          if not ctoks or len(ctoks) != len(lps):
            continue
          seq_id = seq.sequence_id if use_stability_cache else None
          if use_stability_cache and not seq_id:
            raise RuntimeError("record_stability_info=True requires sequence_id on sampled sequences")
          datums.append(build_datum(ptoks, ctoks, lps, adv, sequence_id=seq_id))

      if not datums:
        raise RuntimeError(f"Step {step}: no valid datums produced")

      fwdbwd = trainer.forward_backward(datums, loss_fn, loss_fn_config=loss_fn_config or None).result()
      trainer.optim_step(types.AdamParams(learning_rate=cfg.learning_rate, grad_clip_norm=cfg.grad_clip_norm)).result()

      loss = float(fwdbwd.metrics.get("loss:mean", 0.0))
      if not math.isfinite(loss):
        raise RuntimeError(f"Step {step}: non-finite loss {loss!r}")
      mean_reward = statistics.fmean(all_rewards)
      exact_rate = sum(1 for r in all_rewards if r >= 0.99) / len(all_rewards)
      row = {
        "step": step,
        "loss": loss,
        "mean_reward": mean_reward,
        "exact_match_rate": exact_rate,
        "num_datums": len(datums),
        **{k: float(v) for k, v in fwdbwd.metrics.items() if isinstance(v, (int, float))},
      }
      with metrics_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
      print(f"[countdown-repro] step={step:04d}/{cfg.steps} loss={loss:.4f} reward={mean_reward:.3f} exact={exact_rate:.3f} datums={len(datums)}")
  finally:
    _delete_model(cfg.base_url, trainer._guaranteed_model_id())


def main(argv: list[str] | None = None) -> None:
  run(parse_config(argv))


if __name__ == "__main__":
  main()
