# Training–Inference Mismatch (TIM) Corrections (IS, MIS, TIS, Score Centering, and Top-p Replay)

In disaggregated RL, even in zero-staleness (on-policy weight) setups, the trainer policy `pi_trainer` and the sampler policy `pi_sampler` can diverge due to **Training–Inference Mismatch (TIM)** (cross-precision training/sampling such as BF16 vs. FP8/INT8, cross-accelerator or inference-engine kernel differences, or nucleus truncation). The same corrections also apply if rollouts are stale. Left uncorrected, token-level probability ratios `rho_t = pi_trainer(y_t) / pi_sampler(y_t)` exhibit heavy tails and introduce gradient drift.

OpenRL supports three composable TIM correction toggles through the standard `tinker==0.41.0` `loss_fn_config` dictionary:

1. **Masked / Truncated Importance Sampling (MIS / TIS)**: rejects tokens whose probability ratio falls outside `[mis_rho_min, mis_rho_max]` (`importance_sampling`, `stable_reinforce`, and `ppo`) and/or caps ratios at `tis_rho_max` (`importance_sampling` and `stable_reinforce`).
2. **Score Centering (SC)** ([Marek & Ryabinin, 2026, *Score Centering Stabilizes Off-policy Reinforcement Learning*](https://arxiv.org/abs/2609.20807)): estimates and subtracts the sampler-expected score using per-position top-K sampler logprobs so a constant advantage does not accumulate policy drift. Applies to `loss_fn="stable_reinforce"` (enabled by default) and `loss_fn="importance_sampling"` (via `score_centering=1`). **Rejected on clipped `loss_fn="ppo"`.**
3. **Top-p / Temperature Replay**: replays the sampler's `top_p` nucleus truncation and `temperature` scaling on trainer logits before `log_softmax` (`importance_sampling`, `stable_reinforce`, and `ppo`).

## Configuration Reference

### `loss_fn_config` Keys

Unknown `loss_fn_config` keys are rejected with `ValueError`.

| Key | Type | Default | Supported Losses | Description |
| --- | --- | --- | --- | --- |
| `mis_rho_min` | `float` (`>= 0`) | `None` | `importance_sampling`, `stable_reinforce`, `ppo` | Lower bound for the detached MIS mask `1[mis_rho_min <= rho_t <= mis_rho_max]`. On `ppo`, the mask applies to the clipped surrogate before the KL penalty. |
| `mis_rho_max` | `float` (`> 0`) | `None` | `importance_sampling`, `stable_reinforce`, `ppo` | Upper bound for the detached MIS mask. Must satisfy `mis_rho_min <= mis_rho_max` when both are set. |
| `tis_rho_max` | `float` (`> 0`) | `None` | `importance_sampling`, `stable_reinforce` | Truncated Importance Sampling upper cap `min(rho_t, tis_rho_max)`. Rejected on `ppo`. |
| `score_centering` | `0`/`1` or `bool`/`str` | `0` (`1` on `stable_reinforce`) | `importance_sampling`, `stable_reinforce` | Enables Score Centering. Requires inline `topk_token_ids`/`topk_logprobs` in `loss_fn_inputs`. Rejected on `ppo`. |
| `top_p` | `float` in `(0.0, 1.0]` | `1.0` | `importance_sampling`, `stable_reinforce`, `ppo` | Re-applies top-p nucleus truncation to trainer logits before `log_softmax`. |
| `temperature` | `float` (`> 0`) | `1.0` | `importance_sampling`, `stable_reinforce`, `ppo` | Scales trainer logits by `1 / temperature` before top-p truncation and `log_softmax`. |
| `kl_coeff` | `float` (`>= 0`) | `0.0` | `stable_reinforce`, `ppo` | Optional reverse-KL regularization weight. |

### Sampler Environment Variables

| Variable | Values | Description |
| --- | --- | --- |
| `VLLM_LOGPROBS_MODE` | `raw_logprobs`, `processed_logprobs` | Selects whether vLLM reports pre-sampling (`raw_logprobs`) or post-temperature/top-p (`processed_logprobs`) logprobs. Use `processed_logprobs` when pairing with Top-p Replay. |
| `VLLM_MAX_LOGPROBS` | `int` (e.g. `64`) | Sets vLLM's `max_logprobs` cap so `topk_sample_logprobs=32` (or larger `K`) is accepted by the sampler. |

## Usage with `tinker==0.41.0`

### 1. Masked Importance Sampling (MIS)

```python
result = await training_client.forward_backward_async(
  datums,
  loss_fn="importance_sampling",
  loss_fn_config={
    "mis_rho_min": 0.5,
    "mis_rho_max": 5.0,
  },
)
```

### 2. Score Centering with `loss_fn="stable_reinforce"`

Step 1: Request top-K sampler logprobs with `topk_sample_logprobs`:

```python
response = await sampling_client.sample_async(
  prompt=types.ModelInput.from_ints(tokens=prompt_tokens),
  num_samples=8,
  sampling_params=types.SamplingParams(max_tokens=512, temperature=1.0),
  topk_sample_logprobs=32,
)
```

Step 2: Attach `topk_token_ids` and `topk_logprobs` to `loss_fn_inputs` and call `forward_backward_async` with `loss_fn="stable_reinforce"` (Score Centering is enabled by default; optionally add `mis_rho_min`, `mis_rho_max`, `tis_rho_max`, or `kl_coeff`):

```python
result = await training_client.forward_backward_async(
  datums,
  loss_fn="stable_reinforce",
  loss_fn_config={
    "mis_rho_min": 0.5,
    "mis_rho_max": 5.0,
    "tis_rho_max": 4.0,
    "kl_coeff": 0.01,
  },
)
```

### 3. Top-p / Temperature Replay

Start the sampler with `VLLM_LOGPROBS_MODE=processed_logprobs` and pass matching `top_p` and `temperature` in `loss_fn_config`:

```python
result = await training_client.forward_backward_async(
  datums,
  loss_fn="stable_reinforce",
  loss_fn_config={
    "top_p": 0.95,
    "temperature": 0.8,
  },
)
```
