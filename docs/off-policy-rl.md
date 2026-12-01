# Training–Inference Mismatch (TIM) Corrections (IS, MIS, Score Centering, and Top-p Replay)

In disaggregated RL, even in zero-staleness (on-policy weight) setups, the trainer policy `pi_trainer` and the sampler policy `pi_sampler` can diverge due to **Training–Inference Mismatch (TIM)** (cross-precision training/sampling such as BF16 vs. FP8/INT8, cross-accelerator or inference-engine kernel differences, or nucleus truncation). The same corrections also apply if rollouts are stale. Left uncorrected, token-level probability ratios `rho_t = pi_trainer(y_t) / pi_sampler(y_t)` exhibit heavy tails and introduce gradient drift.

OpenRL supports three composable TIM correction toggles through the standard `tinker==0.29.0` `loss_fn_config` dictionary across `loss_fn="reinforce"`, `loss_fn="importance_sampling"`, and `loss_fn="ppo"`:

1. **Masked Importance Sampling (MIS)**: rejects tokens whose probability ratio falls outside `[mis_rho_min, mis_rho_max]`.
2. **Score Centering (SC)** ([Marek & Ryabinin, 2026, *Score Centering Stabilizes Off-policy Reinforcement Learning*](https://arxiv.org/abs/2609.20807)): estimates and subtracts the sampler-expected MIS-weighted score using per-position top-K sampler logprobs so a constant advantage does not accumulate policy drift.
3. **Top-p Replay**: replays the sampler's `top_p` nucleus truncation and `temperature` scaling on trainer logits before `log_softmax`.

## Configuration Reference

### `loss_fn_config` Keys

| Key | Type | Default | Description |
| --- | --- | --- | --- |
| `mis_rho_min` | `float` (`>= 0`) | `None` | Lower bound for the detached MIS mask `1[mis_rho_min <= rho_t <= mis_rho_max]`. |
| `mis_rho_max` | `float` (`> 0`) | `None` | Upper bound for the detached MIS mask. Must satisfy `mis_rho_min <= mis_rho_max` when both are set. |
| `score_centering` | `0`/`1` or `float`/`str` | `0` | Enables Score Centering (`1`, `1.0`, or `"true"`). Requires inline `topk_token_ids`/`topk_logprobs`, or `topk_sequence_id` / `loss_fn_input_spans` referencing Redis-cached top-K blobs. Supported on `reinforce` and `importance_sampling`. |
| `top_p` | `float` in `(0.0, 1.0]` | `1.0` | Re-applies top-p nucleus truncation to trainer logits before `log_softmax`. |
| `temperature` | `float` (`> 0`) | `1.0` | Scales trainer logits by `1 / temperature` before top-p truncation and `log_softmax`. |

`mis_rho_min`, `mis_rho_max`, `top_p`, and `temperature` are supported on `importance_sampling` and `ppo`; `score_centering` is supported on `reinforce` (unweighted) and `importance_sampling` (IS/MIS-weighted).

### Sampler Environment Variables

| Variable | Values | Description |
| --- | --- | --- |
| `VLLM_LOGPROBS_MODE` | `raw_logprobs`, `processed_logprobs` | Selects whether vLLM reports pre-sampling (`raw_logprobs`) or post-temperature/top-p (`processed_logprobs`) logprobs. Use `processed_logprobs` when pairing with Top-p Replay. |
| `VLLM_MAX_LOGPROBS` | `int` (e.g. `64`) | Sets vLLM's `max_logprobs` cap so `topk_sample_logprobs=32` (or larger `K`) is accepted by the sampler. |

## Usage with `tinker==0.29.0`

All examples below use the stock `tinker==0.29.0` Python SDK with no client patches.

### 1. Importance Sampling (IS)

Standard importance sampling weights each token by `rho_t = exp(clamp(log pi_trainer(y_t) - log pi_sampler(y_t), -20, 20))`:

```python
import numpy as np
from tinker import types

# Build a datum from a sampled sequence (prompt_tokens + completion_tokens)
full_tokens = prompt_tokens + list(seq.tokens)
input_tokens = full_tokens[:-1]
target_tokens = full_tokens[1:]
prompt_pad = len(prompt_tokens) - 1

weights = [0.0] * prompt_pad + [1.0] * len(seq.tokens)
old_logprobs = [0.0] * prompt_pad + list(seq.logprobs)
advantages = [0.0] * prompt_pad + [advantage] * len(seq.tokens)

datum = types.Datum(
  model_input=types.ModelInput.from_ints(tokens=input_tokens),
  loss_fn_inputs={
    "target_tokens": types.TensorData.from_numpy(np.asarray(target_tokens, dtype=np.int64)),
    "weights": types.TensorData.from_numpy(np.asarray(weights, dtype=np.float32)),
    "logprobs": types.TensorData.from_numpy(np.asarray(old_logprobs, dtype=np.float32)),
    "advantages": types.TensorData.from_numpy(np.asarray(advantages, dtype=np.float32)),
  },
)

result = await training_client.forward_backward_async(
  [datum],
  loss_fn="importance_sampling",
)
```

### 2. Masked Importance Sampling (MIS)

Pass `mis_rho_min` and/or `mis_rho_max` in `loss_fn_config` to zero out loss and gradients for tokens whose importance ratio falls outside the window:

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

### 3. Score Centering + MIS (SC + MIS)

MIS rejects extreme ratios, which reduces variance but reintroduces a non-zero expected score under `pi_sampler` when advantages have a non-zero mean. Score Centering reduces that drift by subtracting an estimate of the sampler-expected MIS-weighted score computed from the sampler's top-K logprobs plus an analytical tail-bucket approximation for tokens outside top-K. (Because the tail bucket evaluates a single aggregate ratio `p_tail / q_tail`, it is an approximation and may not reflect mixed per-token MIS decisions inside the tail.)

Step 1: Request top-K sampler logprobs with `topk_sample_logprobs`:

```python
response = await sampling_client.sample_async(
  prompt=types.ModelInput.from_ints(tokens=prompt_tokens),
  num_samples=8,
  sampling_params=types.SamplingParams(max_tokens=512, temperature=1.0),
  topk_sample_logprobs=32,
)
```

Step 2: Select a rollout from `response.sequences`, build all datum arrays from that same sequence, attach its `topk_token_ids` and `topk_logprobs`, and enable `score_centering`:

```python
seq = response.sequences[0]
full_tokens = prompt_tokens + list(seq.tokens)
input_tokens = full_tokens[:-1]
target_tokens = full_tokens[1:]
prompt_pad = len(prompt_tokens) - 1

weights = [0.0] * prompt_pad + [1.0] * len(seq.tokens)
old_logprobs = [0.0] * prompt_pad + list(seq.logprobs)
advantages = [0.0] * prompt_pad + [advantage] * len(seq.tokens)
topk = seq.topk_logprobs_np  # shape [T_comp, K] (token_ids: int32, logprobs: float32)

datum = types.Datum(
  model_input=types.ModelInput.from_ints(tokens=input_tokens),
  loss_fn_inputs={
    "target_tokens": types.TensorData.from_numpy(np.asarray(target_tokens, dtype=np.int64)),
    "weights": types.TensorData.from_numpy(np.asarray(weights, dtype=np.float32)),
    "logprobs": types.TensorData.from_numpy(np.asarray(old_logprobs, dtype=np.float32)),
    "advantages": types.TensorData.from_numpy(np.asarray(advantages, dtype=np.float32)),
    "topk_token_ids": types.TensorData.from_numpy(topk.token_ids.astype(np.int64)),
    "topk_logprobs": types.TensorData.from_numpy(topk.logprobs.astype(np.float32)),
  },
)

result = await training_client.forward_backward_async(
  [datum],
  loss_fn="importance_sampling",
  loss_fn_config={
    "mis_rho_min": 0.5,
    "mis_rho_max": 5.0,
    "score_centering": 1.0,
  },
)
```

Notes on `topk_token_ids` and `topk_logprobs`:

- **Completion-only alignment**: You can pass completion-only arrays of shape `[T_comp, K]` directly from `seq.topk_logprobs_np`. The trainer automatically right-aligns them to the last `T_comp` target positions after verifying that all leading prompt positions have `weights == 0.0`. Full-length `[T_total, K]` arrays are also accepted.
- **Sentinel padding**: Positions or slots padded with `-99999.0` (or any logprob `<= -9999.0`) are ignored by Score Centering.
- **Forward value invariance**: Score Centering uses a stop-gradient surrogate `S_t - stop_grad(S_t)`, so reported forward loss values match MIS while gradients are drift-corrected.

### 4. Optional Top-p Replay

When sampling with `top_p < 1.0` (or `temperature != 1.0`) and `VLLM_LOGPROBS_MODE=processed_logprobs`, pass the matching `"top_p"` and `"temperature"` in `loss_fn_config` so the trainer applies the same truncation and scaling in fp32 before `log_softmax`:

```python
response = await sampling_client.sample_async(
  prompt=types.ModelInput.from_ints(tokens=prompt_tokens),
  num_samples=8,
  sampling_params=types.SamplingParams(max_tokens=512, temperature=0.8, top_p=0.95),
  topk_sample_logprobs=32,
)

result = await training_client.forward_backward_async(
  datums,
  loss_fn="importance_sampling",
  loss_fn_config={
    "top_p": 0.95,
    "temperature": 0.8,
    "mis_rho_min": 0.5,
    "mis_rho_max": 5.0,
    "score_centering": 1.0,
  },
)
```

### 5. Standalone Score Centering (`loss_fn="reinforce"`)

To use standalone unweighted Score Centering without importance sampling or MIS (matching Marek & Ryabinin, 2026), pass `loss_fn="reinforce"` with `"score_centering": 1.0` (and optional `"top_p"` / `"temperature"` replay):

```python
result = await training_client.forward_backward_async(
  datums,
  loss_fn="reinforce",
  loss_fn_config={
    "score_centering": 1.0,
  },
)
```

### 6. Using MIS and Top-p Replay with PPO (`loss_fn="ppo"`)

`mis_rho_min`, `mis_rho_max`, `top_p`, and `temperature` compose with `loss_fn="ppo"` alongside `clip_range` and `kl_coeff`. (`score_centering` is rejected on `loss_fn="ppo"` because PPO's sign-dependent objective clipping is not accounted for by symmetric score centering; use `loss_fn="reinforce"` or `loss_fn="importance_sampling"` for Score Centering.)

```python
result = await training_client.forward_backward_async(
  datums,
  loss_fn="ppo",
  loss_fn_config={
    "clip_range": 0.2,
    "kl_coeff": 0.0,
    "mis_rho_min": 0.5,
    "mis_rho_max": 5.0,
    "top_p": 0.95,
    "temperature": 1.0,
  },
)
```

## Binary Top-K Wire Transport

To avoid JSON and Python object overhead when transporting `topk_sample_logprobs` (for example, 512 sequences x 250 tokens x `K=32` = 4M entries per step), OpenRL packs top-K token IDs (`int32`) and logprobs (`float32`) directly into little-endian base64 buffers in the sampler (`vllm_sampler.py` / `sampling_dispatcher.py` / `sampling_store.py`). When the Tinker SDK polls `/api/v1/retrieve_future` with `Accept: application/x-protobuf`, the API server forwards the decoded binary buffers straight into `SampleResponse.sequences[].topk_sampled_logprobs` without per-token Python loops. Legacy JSON clients still receive expanded nested `topk_logprobs` lists automatically.

### Direct Redis Top-K Bypass (`sequence_id`)

To eliminate round-tripping top-K arrays through the client and API server altogether, set `topk_transport="redis"` on `/api/v1/asample` (or set `OPEN_RL_TOPK_TRANSPORT=redis` on the API server):

1. The sampler writes each sequence's raw binary top-K blob (`<II` header + `int32` token IDs + `float32` logprobs) directly to Redis under `open_rl:topk:<request_id>:<index>` (matching the `sample_sequence_ids` returned by `/api/v1/asample`, with TTL controlled by `OPEN_RL_TOPK_CACHE_TTL_SECONDS`, default `3600`s) and strips the bulky top-K payload from the client response (~32x smaller client payload at `K=32`).
2. On `/api/v1/forward_backward`, each `Datum` references its cached top-K via either Tinker protobuf `loss_fn_input_spans` (`SampledProvenanceSpan(sequence_id, offset, length)`) or `topk_sequence_id` (with optional `topk_offset`).
3. The trainer worker fetches all blobs for the microbatch in one batched Redis `MGET` and decodes them directly into PyTorch tensors with `torch.frombuffer` (zero JSON parsing, zero Python nested-list loops). Inline `topk_token_ids`/`topk_logprobs` remain fully supported and can even be mixed in the same batch.
