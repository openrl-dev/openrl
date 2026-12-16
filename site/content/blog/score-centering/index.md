---
title: "Introducing Score Centering in OpenRL"
date: 2026-12-16T00:00:00Z
authors: ["Sandeep Bajamahal", "Sunil Arora"]
summary: "How OpenRL eliminates the sampling, transport, and trainer bottlenecks of Score Centering to bring end-to-end overhead down to 2.3% on Qwen3-30B-A3B."
tags: ["engineering", "off-policy-rl", "score-centering"]
draft: false
---

<p class="lede">Trainer-inference mismatch (TIM) occurs whenever the sampler and trainer assign different probabilities to the same tokens due to precision, hardware, or engine differences, causing policy drift or collapse. <a href="https://arxiv.org/abs/2609.20807">Score Centering</a><sup><a href="#ref-1">[1]</a></sup> cancels this drift by using the sampler's top-K probabilities at each token to subtract the expected bias from the update. Recently, we introduced support for Score Centering and importance sampling methods in OpenRL; this post details how we implemented Score Centering without stalling sampling, transport, or training.</p>

## Overview

Score Centering corrects the bias in an RL policy gradient update caused by probability differences between the trainer policy *p* and the sampler policy *q*. At each generated token position, the algorithm needs three steps:

<ol class="steps">
<li><strong>Collect sampler top-K statistics.</strong> Record the top-K token IDs and log-probabilities from the inference engine at every generated token.</li>
<li><strong>Approximate the sampler distribution.</strong> Use those top-K entries plus the leftover probability mass to represent the sampler's output distribution.</li>
<li><strong>Subtract the zero-reward expected update.</strong> Subtract the update the trainer would make on average with no reward signal, so trainer-sampler mismatch does not cause policy drift.</li>
</ol>

From a systems perspective, moving top-K distributions across long chain-of-thought (CoT) rollouts raises an immediate question: **what overhead does this add to sampling, network transport, and training?**

Naive implementations pay a heavy tax at all three stages. Below, we walk through each stage in OpenRL, show where naive code breaks down, and report the measured timings after optimization.

From the user side, enabling Score Centering takes two API calls:

```python {hl_lines=[6,12]}
# Stage 1 & 2: Sample and cache top-K logprobs server-side
resp = await sampling_client.sample_async(
  prompt=prompt, num_samples=8,
  sampling_params=SamplingParams(max_tokens=4096),
  topk_sample_logprobs=32,
  record_stability_info=True,  # caches top-K server-side
)
# Stage 2 & 3: Send provenance spans to trainer
datums = [d.with_provenance(spans) for d, spans in rollouts]
await training_client.forward_backward_async(
  datums,
  loss_fn="stable_reinforce",  # enables Score Centering
)
```

## Stage 1: Top-K probabilities

Standard vLLM logprob collection is designed for small API responses, not RL rollouts with thousands of tokens. Requesting `logprobs=32` through the default vLLM path allocates a Python `Logprob` object for every candidate token, packs them into a per-position dictionary, and detokenizes each candidate ID into a decoded string.

At long-CoT RL scale, that path allocates **millions of Python objects and unused string detokenizations per step, stalling GPU generation** on CPU serialization.

OpenRL avoids this overhead using stock upstream vLLM (no vLLM fork or patches required) through two changes in OpenRL PRs #500 and #503:

**Flat vLLM output:** The sampler disables logprob detokenization and requests vLLM's flat logprobs format, returning contiguous arrays of token IDs, log-probabilities, and ranks instead of per-token Python dicts.

**Direct binary packing:** OpenRL packs those contiguous 1D arrays directly into raw `int32` ID and `float32` log-probability buffers in a single pass, keeping only one copy when vLLM's V1 engine prepends a sampled token that is already in the top-K.

```python
sp_kwargs = sample_params(record)
if not sp_kwargs.get("stop"):
  sp_kwargs["detokenize"] = False
if topk_k > 0 and hasattr(SamplingParams, "flat_logprobs"):
  sp_kwargs["flat_logprobs"] = True
params = SamplingParams(
  **sp_kwargs, output_kind=RequestOutputKind.FINAL_ONLY
)
```

Switching to vLLM's flat logprobs format eliminates the CPU serialization bottleneck and restores generation latency to within 2% of the no-SC baseline:

<figure style="margin:1.6em 0">
<img src="stage1-sampling-latency.svg" alt="Sampling latency on Qwen3-30B-A3B (K = 32): Naive SC 270-283s, Optimized SC 71.6s, No SC 70.4s" style="width:100%;border-radius:8px;margin:0">
<figcaption style="font-size:.92rem;color:var(--ink-faint);margin-top:.6em"><b style="color:var(--ink)">Figure 1.</b> Sampling latency on Qwen3-30B-A3B (2x H100 FP8, 256 seqs x 4,096 tokens, K = 32). Optimized FlatLogprobs is 3.9x faster than Naive SC and within 1.7% of No SC.</figcaption>
</figure>

## Stage 2: Transport

Moving top-K data across the cluster is a bandwidth problem. Each token with K = 32 requires 32 `int32` token IDs plus 32 `float32` log-probabilities, totaling **256 bytes per token**.

Across a 4,096-token rollout, that is **1.05 MB per sequence**, or **268.4 MB per step** for a 256-sequence batch in raw binary. Serialized as nested JSON lists of floats and ints, the same payload balloons to **1.2 GB per step**. Routing this from the sampler to the API server, to the RL client, and into the trainer wastes network bandwidth and stalls the client loop.

OpenRL solves this in PR #503 with compact binary framing and a dedicated server-side stability cache (`sampling_store.py`, `proto_codec.py`, and `trainer_worker.py`):

<figure style="margin:1.6em 0">
<img src="stage2-topk-flow.svg" alt="OpenRL Stage 2 top-K control plane (sequence IDs and provenance spans) and data plane (268.4 MB/step binary blobs via dedicated Redis cache)" style="width:100%;border-radius:8px;margin:0">
<figcaption style="font-size:.92rem;color:var(--ink-faint);margin-top:.6em"><b style="color:var(--ink)">Figure 2.</b> Control plane vs. top-K data plane in OpenRL. Lightweight sequence IDs and provenance spans flow through the RL client while binary top-K blobs flow server-side through a dedicated Redis cache.</figcaption>
</figure>

Under Tinker's `stable_reinforce` API (`record_stability_info`), the sampler writes those same packed binary top-K blobs directly to a dedicated in-memory Redis cache (with TTL and delete-on-consume) keyed by `sequence_id`.

The client receives only lightweight `sequence_id` handles and passes compact provenance spans via `Datum.with_provenance(...)` instead of raw tensors. The trainer then fetches the blobs via batched Redis `MGET`, unpacks them on CPU, and transfers them to the accelerator in two single-tensor copies to minimize host-to-device transfers.

Per-step transport for a 256-sequence x 4,096-token batch at K = 32:

| Regime | Payload | Client traffic | Latency |
| --- | --- | --- | --- |
| No SC | 8.4 MB | 8.4 MB | 0.08s |
| Naive SC | 1.2 GB | 2.4 GB | Bundled in 270-283s gen |
| Optimized SC | 268.4 MB | 0 MB | 0.69s |

## Stage 3: Trainer-side compute overhead

Score Centering requires computing this term:

<div style="text-align:center;font-size:1.08rem;margin:1.1em 0;padding:12px 16px;background:var(--tint);border-radius:8px;color:var(--ink);">&sum;<sub><i>v</i></sub> <i>q</i>(<i>v</i>) log <i>p</i>(<i>v</i>)</div>

and subtracting it from the loss (without an extra forward pass through the transformer backbone).

Materializing full `[T, V]` logits in `float32` for long CoT sequences and large vocabularies (152k to 262k tokens) would consume multiple gigabytes per microbatch. Because OpenRL already computes log-probabilities in chunked, gradient-checkpointed passes over the output head, we gather the trainer's top-K log-probabilities inside the same pass and reuse the `logsumexp` normalizer:

```python
logits = head(hidden).float()
if top_p < 1.0 or temperature != 1.0:
  logits = losses.apply_top_p(
    logits, top_p=top_p, temperature=temperature
  )
lse = torch.logsumexp(logits, dim=-1)
target_lp = (
  logits.gather(dim=-1, index=target_token_ids.unsqueeze(-1))
  .squeeze(-1)
  - lse
)
topk_lp = (
  logits.gather(dim=-1, index=topk_token_ids) - lse.unsqueeze(-1)
)
```

With the trainer's top-K log-probabilities in hand, `compute_score_center` computes the detached weights over the top-K tokens and the remaining tail probability mass, then subtracts the zero-value centering term from the loss:

```python
p = torch.where(valid, torch.exp(safe_trainer_lp.detach()), 0.0)
q = torch.where(sampler_valid, torch.exp(safe_sampler_lp), 0.0)
p_tail = (1.0 - p.sum(dim=-1)).clamp_min(0.0)
q_tail = (1.0 - q.sum(dim=-1)).clamp_min(0.0)
...
coef = q_weighted - tail_weight_over_p.unsqueeze(-1) * p
score_center = (coef.detach() * masked_trainer_lp).sum(dim=-1)
effective_ratio = effective_ratio - (
  score_center - score_center.detach()
)
```

Because we detach the Score Centering coefficients, this adds only *O*(*T* &middot; *K*) operations to the overall step.

How much wall-clock time this adds depends on how large the output head is relative to the transformer backbone. In the next section, we benchmark two regimes at K = 32:

- **Small dense model (Qwen3-0.6B, Countdown):** Benchmarked on 1x H100 FP8, where the vocabulary projection is a large fraction of total model FLOPs.
- **Large MoE model (Qwen3-30B-A3B, 256 seqs x 4,096 tokens):** Benchmarked with `sync_every=16` and binary `FlatLogprobs` (MoE support is incoming on OpenRL main), where backbone compute dominates.

## Summary

The table below compares end-to-end performance across our three implementations on small dense (Qwen3-0.6B) and large MoE (Qwen3-30B-A3B) workloads at K = 32.

| Metric / Workload | No SC | Naive SC | Optimized SC |
| --- | --- | --- | --- |
| Per-step top-K payload, 256 seqs x 4,096 tokens | 0 MB | 1.2 GB | 268.4 MB |
| Qwen3-30B-A3B generation | 70.4s | 270-283s | 71.6s |
| Qwen3-30B-A3B RL total step | 95.2s | 310.7s | 97.4s |
| Qwen3-0.6B sampling, 1x H100 FP8 | 5.7s | 49.8s | 8.2s |
| Qwen3-0.6B RL trainer step, 1x H100 FP8 | 20.3s | 28.1s | 28.1s |

Across both dense and MoE workloads, moving top-K extraction to flat buffers, bypassing the client via Redis, and reusing the chunked output-head pass brings Score Centering overhead down to 2.3% on Qwen3-30B-A3B and a fixed output-head cost on Qwen3-0.6B.

## Future work

Three directions can reduce Score Centering's remaining memory traffic and bandwidth footprint further:

**Monte Carlo Score Centering:** Instead of transporting top-K distributions for every token, future variants can estimate the expected sampler bias by drawing Monte Carlo token samples (or resampling multiple times from the sampler), trading exact top-K coverage for zero top-K transport.

**Smaller K and adaptive K:** Using a smaller K where distributions are sharp, or choosing K adaptively per token, could further cut transport bandwidth and cache memory.

**Fused output-head kernels:** Fusing the output linear projection, `log_softmax`, and top-K gather into a single Triton kernel would avoid intermediate HBM traffic on small models.

## References

<ol class="refs">
<li id="ref-1">Marek &amp; Ryabinin (2026). <a href="https://arxiv.org/abs/2609.20807">Score Centering Stabilizes Off-policy Reinforcement Learning</a>.</li>
<li id="ref-2">Thinking Machines. <a href="https://tinker-docs.thinkingmachines.ai/">Tinker API Documentation (<code>stable_reinforce</code>)</a>.</li>
<li id="ref-3">vLLM Project. <a href="https://github.com/vllm-project/vllm">vLLM Inference Engine (<code>FlatLogprobs</code>)</a>.</li>
<li id="ref-4">OpenRL. <a href="https://github.com/openrl-dev/openrl">OpenRL Repository</a> (PRs #500 and #503).</li>
</ol>
