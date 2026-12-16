"""Knights & Knaves RL experiment script for cross-accelerator and cross-precision runs.

Uses the same OpenRL CLI interface as `run_countdown.py` (single-pool GPU/TPU,
BF16/FP8, cross-accelerator trainer/sampler, mid-run checkpoint switching,
IS / MIS / Score Centering + MIS, and AdamW vs. SGD with FP32 master weights).

Example:
  uv run --project examples python examples/cross_accelerator_rl/run_knights_knaves.py \
    --model Qwen/Qwen3-1.7B --trainer-accel gpu --sampler-accel gpu \
    --sampler-dtype fp8 --loss sc_mis --steps 600
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import random
import re
import statistics
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import tinker
from tinker import types

DEFAULT_BASE_URL = "http://127.0.0.1:23500"
MASK_LOGPROB = -99999.0
SGD_EPS = 1e8

_NAMES = ("Alice", "Bob", "Carol", "David", "Eve")
_ANSWER_RE = re.compile(r"<answer>(.*?)</answer>", re.DOTALL | re.IGNORECASE)


@dataclass(frozen=True)
class Statement:
  speaker: int
  text: str
  predicate: Callable[[tuple[bool, ...]], bool]


@dataclass(frozen=True)
class KKTask:
  names: tuple[str, ...]
  statements: tuple[Statement, ...]
  solution: tuple[bool, ...]


def _random_statement(rng: random.Random, speaker: int, names: tuple[str, ...]) -> Statement:
  others = [i for i in range(len(names)) if i != speaker]
  kind = rng.choice(("is_knight", "is_knave", "same", "diff", "both_knights", "at_least_one_knave"))
  if kind == "is_knight":
    t = rng.choice(others)
    return Statement(speaker, f"{names[t]} is a knight.", lambda a, t=t: a[t])
  if kind == "is_knave":
    t = rng.choice(others)
    return Statement(speaker, f"{names[t]} is a knave.", lambda a, t=t: not a[t])
  i, j = rng.sample(range(len(names)), 2)
  if kind == "same":
    return Statement(speaker, f"{names[i]} and {names[j]} are of the same type.", lambda a, i=i, j=j: a[i] == a[j])
  if kind == "diff":
    return Statement(speaker, f"{names[i]} and {names[j]} are of different types.", lambda a, i=i, j=j: a[i] != a[j])
  if kind == "both_knights":
    return Statement(speaker, f"{names[i]} and {names[j]} are both knights.", lambda a, i=i, j=j: a[i] and a[j])
  return Statement(speaker, f"At least one of {names[i]} or {names[j]} is a knave.", lambda a, i=i, j=j: (not a[i]) or (not a[j]))


def _make_kk_task(rng: random.Random, num_people: int) -> KKTask:
  """Generate a Knights & Knaves puzzle with a unique satisfying assignment."""
  names = _NAMES[:num_people]
  all_assignments = list(itertools.product((False, True), repeat=num_people))
  while True:
    truth = tuple(rng.choice((False, True)) for _ in range(num_people))
    statements: list[Statement] = []
    for speaker in range(num_people):
      # Retry until statement matches speaker's truthfulness under `truth`.
      for _ in range(16):
        stmt = _random_statement(rng, speaker, names)
        if stmt.predicate(truth) == truth[speaker]:
          statements.append(stmt)
          break
    if len(statements) != num_people:
      continue
    satisfying = [a for a in all_assignments if all(s.predicate(a) == a[s.speaker] for s in statements)]
    if len(satisfying) == 1:
      return KKTask(names=names, statements=tuple(statements), solution=satisfying[0])


def generate_dataset(size: int, num_people: int, seed: int) -> list[KKTask]:
  rng = random.Random(seed)
  return [_make_kk_task(rng, num_people) for _ in range(size)]


def format_prompt(task: KKTask, tokenizer: Any) -> list[int]:
  lines = [f'- {task.names[s.speaker]} says: "{s.text}"' for s in task.statements]
  example = ", ".join(f"{name}: Knight" for name in task.names)
  user_msg = (
    "On the island of Knights and Knaves, knights always tell the truth and knaves always lie.\n"
    f"You meet {', '.join(task.names)}:\n"
    + "\n".join(lines)
    + f"\nDetermine who is a knight and who is a knave. Put your final answer inside <answer>...</answer> tags, e.g. <answer>{example}</answer>."
  )
  if getattr(tokenizer, "chat_template", None):
    text = tokenizer.apply_chat_template(
      [{"role": "user", "content": user_msg}],
      tokenize=False,
      add_generation_prompt=True,
    )
    return list(tokenizer.encode(text, add_special_tokens=False))
  return list(tokenizer.encode(f"User: {user_msg}\nAssistant:", add_special_tokens=True))


def score_completion(text: str, task: KKTask) -> float:
  matches = _ANSWER_RE.findall(text)
  if not matches:
    return 0.0
  ans = matches[-1]
  parsed: dict[str, bool] = {}
  for name in task.names:
    m = re.search(rf"\b{re.escape(name)}\b\s*(?::|is(?:\s+a)?)\s*(knight|knave)\b", ans, re.IGNORECASE)
    if m:
      parsed[name] = m.group(1).lower() == "knight"
  if len(parsed) != len(task.names):
    return 0.0
  correct = all(parsed[name] == is_knight for name, is_knight in zip(task.names, task.solution))
  return 1.0 if correct else 0.1


def build_loss_spec(args: argparse.Namespace) -> tuple[str, dict[str, float | int]]:
  if args.loss == "is":
    return "importance_sampling", {}
  if args.loss == "mis":
    return "importance_sampling", {"mis_rho_min": args.mis_rho_min, "mis_rho_max": args.mis_rho_max}
  return "stable_reinforce", {
    "mis_rho_min": args.mis_rho_min,
    "mis_rho_max": args.mis_rho_max,
    "score_centering": 1,
  }


def build_optim_params(args: argparse.Namespace) -> types.AdamParams:
  if args.optimizer == "adamw":
    return types.AdamParams(
      learning_rate=args.lr,
      beta1=0.9,
      beta2=0.95,
      eps=1e-12,
      weight_decay=0.0,
      grad_clip_norm=args.grad_clip_norm,
    )
  # Unpreconditioned SGD via AdamParams (beta1=0, beta2=0, eps=1e8, lr scaled by eps).
  return types.AdamParams(
    learning_rate=args.lr * SGD_EPS,
    beta1=0.0,
    beta2=0.0,
    eps=SGD_EPS,
    weight_decay=0.0,
    grad_clip_norm=args.grad_clip_norm,
  )


def build_datum(
  prompt_tokens: list[int],
  completion_tokens: list[int],
  logprobs: list[float],
  advantage: float,
  topk_logprobs: list[list[tuple[int, float]] | None] | None,
  topk: int,
) -> types.Datum:
  tokens = prompt_tokens + completion_tokens
  prompt_pad_len = len(prompt_tokens) - 1
  seq_len = len(tokens) - 1
  loss_fn_inputs: dict[str, Any] = {
    "target_tokens": tokens[1:],
    "weights": [0.0] * prompt_pad_len + [1.0] * len(completion_tokens),
    "logprobs": [0.0] * prompt_pad_len + logprobs,
    "advantages": [0.0] * prompt_pad_len + [advantage] * len(completion_tokens),
  }
  if topk_logprobs is not None:
    topk_ids = np.zeros((seq_len, topk), dtype=np.int64)
    topk_lps = np.full((seq_len, topk), MASK_LOGPROB, dtype=np.float32)
    for pos, row in enumerate(topk_logprobs):
      if not row:
        continue
      row_idx = prompt_pad_len + pos
      for slot, (tok_id, lp) in enumerate(row[:topk]):
        topk_ids[row_idx, slot] = int(tok_id)
        topk_lps[row_idx, slot] = float(lp)
    loss_fn_inputs["topk_token_ids"] = types.TensorData.from_numpy(topk_ids)
    loss_fn_inputs["topk_logprobs"] = types.TensorData.from_numpy(topk_lps)
  return types.Datum(
    model_input=types.ModelInput.from_ints(tokens=tokens[:-1]),
    loss_fn_inputs=cast(Any, loss_fn_inputs),
  )


def evaluate(
  sampler: tinker.SamplingClient,
  tokenizer: Any,
  eval_tasks: list[KKTask],
  max_tokens: int,
) -> float:
  params = types.SamplingParams(max_tokens=max_tokens, temperature=0.0)
  futures = [
    sampler.sample(
      prompt=types.ModelInput.from_ints(tokens=format_prompt(task, tokenizer)),
      num_samples=1,
      sampling_params=params,
    )
    for task in eval_tasks
  ]
  exact = 0
  for task, fut in zip(eval_tasks, futures):
    seq = fut.result().sequences[0]
    text = tokenizer.decode(list(seq.tokens), skip_special_tokens=True)
    if score_completion(text, task) >= 1.0:
      exact += 1
  return exact / max(1, len(eval_tasks))


def delete_model(base_url: str, model_id: str) -> None:
  try:
    req = urllib.request.Request(
      f"{base_url.rstrip('/')}/api/v1/delete_model",
      data=json.dumps({"model_id": model_id}).encode("utf-8"),
      headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req) as resp:
      resp.read()
  except Exception as exc:
    print(f"[knights-knaves] warning: failed to delete model {model_id}: {exc}")


def parse_args() -> argparse.Namespace:
  parser = argparse.ArgumentParser(description="Knights & Knaves RL experiment runner for OpenRL.")
  parser.add_argument("--model", default="Qwen/Qwen3-1.7B")
  parser.add_argument("--trainer-accel", choices=("gpu", "tpu"), default="gpu")
  parser.add_argument("--sampler-accel", choices=("gpu", "tpu"), default="gpu")
  parser.add_argument("--sampler-dtype", choices=("bfloat16", "float32", "fp8", "fp8_per_block", "fp8_per_tensor"), default="bfloat16")
  parser.add_argument("--master-dtype", choices=("bfloat16", "float32"), default="bfloat16")
  parser.add_argument("--loss", choices=("is", "mis", "sc_mis"), default="sc_mis")
  parser.add_argument("--optimizer", choices=("sgd", "adamw"), default="adamw")
  parser.add_argument("--lr", type=float, default=1e-5)
  parser.add_argument("--steps", type=int, default=600)
  parser.add_argument("--batch-size", type=int, default=32)
  parser.add_argument("--group-size", type=int, default=8)
  parser.add_argument("--topk", type=int, default=32)
  parser.add_argument("--save-every", type=int, default=200)
  parser.add_argument("--resume-from", default=None)
  parser.add_argument("--eval-every", type=int, default=100)
  parser.add_argument("--seed", type=int, default=42)
  parser.add_argument("--num-people", type=int, choices=(3, 4, 5), default=3)
  parser.add_argument("--base-url", default=os.getenv("TINKER_BASE_URL", os.getenv("BASE_URL", DEFAULT_BASE_URL)))
  parser.add_argument("--max-tokens", type=int, default=1024)
  parser.add_argument("--temperature", type=float, default=1.0)
  parser.add_argument("--mis-rho-min", type=float, default=0.5)
  parser.add_argument("--mis-rho-max", type=float, default=5.0)
  parser.add_argument("--grad-clip-norm", type=float, default=1.0)
  parser.add_argument("--eval-size", type=int, default=64)
  parser.add_argument("--exclusive", action="store_true")
  parser.add_argument("--log-dir", default=None)
  return parser.parse_args()


def main() -> None:
  args = parse_args()
  os.environ.setdefault("TINKER_API_KEY", "tml-dummy-key")
  os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

  user_metadata: dict[str, str] = {
    "openrl.fine_tuning_type": "full",
    "openrl.trainer_accel_prefs": args.trainer_accel,
    "openrl.sampler_accel_prefs": args.sampler_accel,
    "openrl.sampler_dtype": args.sampler_dtype,
    "openrl.master_dtype": args.master_dtype,
    "openrl.recipe": "rl",
    "openrl.fft_seed": str(args.seed),
  }
  if "tpu" in (args.trainer_accel, args.sampler_accel) or args.exclusive:
    user_metadata["openrl.exclusive"] = "true"

  client = tinker.ServiceClient(api_key=os.environ["TINKER_API_KEY"], base_url=args.base_url)
  if args.resume_from:
    trainer = client.create_training_client_from_state(path=args.resume_from, user_metadata=user_metadata)
  else:
    trainer = client.create_lora_training_client(base_model=args.model, seed=args.seed, user_metadata=user_metadata)

  model_id = trainer.model_id
  print(f"[knights-knaves] model_id={model_id} metadata={user_metadata}")
  log_path = Path(args.log_dir) / "metrics.jsonl" if args.log_dir else None
  if log_path is not None:
    log_path.parent.mkdir(parents=True, exist_ok=True)

  try:
    tokenizer = trainer.get_tokenizer()
    loss_fn, loss_fn_config = build_loss_spec(args)
    optim_params = build_optim_params(args)
    use_sc = args.loss == "sc_mis"
    sampling_params = types.SamplingParams(max_tokens=args.max_tokens, temperature=args.temperature)

    train_rng = random.Random(args.seed)
    eval_tasks = generate_dataset(args.eval_size, args.num_people, seed=args.seed + 1_000_000)

    for step in range(1, args.steps + 1):
      sampler = trainer.save_weights_and_get_sampling_client()
      batch = [_make_kk_task(train_rng, args.num_people) for _ in range(args.batch_size)]
      prompt_tokens_list = [format_prompt(task, tokenizer) for task in batch]

      sample_futures = [
        sampler.sample(
          prompt=types.ModelInput.from_ints(tokens=ptokens),
          num_samples=args.group_size,
          sampling_params=sampling_params,
          topk_sample_logprobs=args.topk if use_sc else 0,
        )
        for ptokens in prompt_tokens_list
      ]

      datums: list[types.Datum] = []
      all_rewards: list[float] = []
      exact_hits = 0
      for task, ptokens, fut in zip(batch, prompt_tokens_list, sample_futures):
        sequences = fut.result().sequences
        group_rewards: list[float] = []
        for seq in sequences:
          text = tokenizer.decode(list(seq.tokens), skip_special_tokens=True)
          reward = score_completion(text, task)
          group_rewards.append(reward)
          all_rewards.append(reward)
          if reward >= 1.0:
            exact_hits += 1
        mean_r = statistics.fmean(group_rewards)
        advantages = [r - mean_r for r in group_rewards]
        if all(abs(a) < 1e-8 for a in advantages):
          continue
        for seq, adv in zip(sequences, advantages):
          ctokens = list(seq.tokens)
          lps = list(seq.logprobs or [])
          if not ctokens or len(ctokens) != len(lps):
            continue
          topk_lp = seq.topk_logprobs if use_sc else None
          datums.append(build_datum(ptokens, ctokens, lps, adv, topk_lp, args.topk))

      loss_val = 0.0
      if datums:
        fwdbwd = trainer.forward_backward(datums, loss_fn, loss_fn_config=loss_fn_config).result()
        trainer.optim_step(optim_params).result()
        loss_val = float(fwdbwd.metrics.get("loss:mean", 0.0))
        if not math.isfinite(loss_val):
          raise RuntimeError(f"Non-finite loss at step {step}: {loss_val}")

      row: dict[str, Any] = {
        "step": step,
        "loss": loss_val,
        "mean_reward": statistics.fmean(all_rewards) if all_rewards else 0.0,
        "train_acc": exact_hits / max(1, len(all_rewards)),
        "num_datums": len(datums),
      }
      if args.eval_every > 0 and step % args.eval_every == 0:
        row["eval_acc"] = evaluate(sampler, tokenizer, eval_tasks, args.max_tokens)
      if args.save_every > 0 and step % args.save_every == 0:
        ckpt_path = trainer.save_state(f"step-{step:06d}").result().path
        row["checkpoint"] = ckpt_path
        print(f"[knights-knaves] step={step} saved checkpoint: {ckpt_path}")

      if log_path is not None:
        with log_path.open("a", encoding="utf-8") as f:
          f.write(json.dumps(row, sort_keys=True) + "\n")
      print(
        f"[knights-knaves] step={step:04d}/{args.steps} loss={row['loss']:.4f} "
        f"reward={row['mean_reward']:.3f} train_acc={row['train_acc']:.3f} datums={row['num_datums']}"
        + (f" eval_acc={row['eval_acc']:.3f}" if "eval_acc" in row else "")
      )
  finally:
    delete_model(args.base_url, model_id)


if __name__ == "__main__":
  main()
