"""Training loss functions and off-policy RL corrections.

When the trainer and sampler policies diverge (for example across different
floating-point precisions, different inference/training engines, or off-policy
steps), the sampler policy ``pi_sampler`` and trainer policy ``pi_trainer``
differ even at identical step weights. Two independent toggles in
``loss_fn_config`` correct for this off-policy mismatch on
``importance_sampling`` and ``ppo`` losses:

1. **Top-p / Temperature Replay** (``loss_fn_config["top_p"]``, plus optional
   ``"temperature"``): re-applies temperature scaling and top-p nucleus
   truncation to the trainer's vocabulary logits before ``log_softmax`` so
   ``pi_trainer`` normalizes over the truncated nucleus support, matching
   ``SamplingParams(top_p=..., temperature=...)`` on the sampler.
2. **Masked Importance Sampling (MIS)** (``loss_fn_config["mis_rho_min"]`` and/or
   ``loss_fn_config["mis_rho_max"]``): multiplies each token's surrogate
   objective by a detached binary indicator
   ``1[mis_rho_min <= rho_t <= mis_rho_max]`` where ``rho_t = pi_trainer(y_t) /
   pi_sampler(y_t)``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch

_OFF_POLICY_CONFIG_KEYS = frozenset({"top_p", "temperature", "mis_rho_min", "mis_rho_max"})
_PPO_EXTRA_CONFIG_KEYS = frozenset({"clip_range", "kl_coeff"})


@dataclass(frozen=True)
class OffPolicyConfig:
  """Parsed off-policy RL correction toggles from ``loss_fn_config``."""

  top_p: float = 1.0
  temperature: float = 1.0
  mis_rho_min: float | None = None
  mis_rho_max: float | None = None

  @property
  def uses_logit_replay(self) -> bool:
    return self.top_p < 1.0 or self.temperature != 1.0

  @property
  def uses_mis(self) -> bool:
    return self.mis_rho_min is not None or self.mis_rho_max is not None


def parse_off_policy_config(
  loss_config: dict[str, Any] | None,
  *,
  allowed_extra_keys: frozenset[str] = frozenset(),
) -> OffPolicyConfig:
  """Validate and extract off-policy correction toggles, rejecting unknown keys."""
  if not loss_config:
    return OffPolicyConfig()

  unknown = set(loss_config) - (_OFF_POLICY_CONFIG_KEYS | allowed_extra_keys)
  if unknown:
    raise ValueError(f"Unknown loss_fn_config key(s): {', '.join(sorted(unknown))}")

  top_p_raw = loss_config.get("top_p")
  top_p = 1.0 if top_p_raw is None else float(top_p_raw)
  if not math.isfinite(top_p) or not (0.0 < top_p <= 1.0):
    raise ValueError(f"loss_fn_config['top_p'] must be a finite float in (0.0, 1.0], got {top_p}")

  temp_raw = loss_config.get("temperature")
  temperature = 1.0 if temp_raw is None else float(temp_raw)
  if not math.isfinite(temperature) or temperature <= 0.0:
    raise ValueError(f"loss_fn_config['temperature'] must be a finite float > 0, got {temperature}")

  rho_min_raw = loss_config.get("mis_rho_min")
  mis_rho_min = None if rho_min_raw is None else float(rho_min_raw)
  if mis_rho_min is not None and (not math.isfinite(mis_rho_min) or mis_rho_min < 0.0):
    raise ValueError(f"loss_fn_config['mis_rho_min'] must be a finite float >= 0, got {mis_rho_min}")

  rho_max_raw = loss_config.get("mis_rho_max")
  mis_rho_max = None if rho_max_raw is None else float(rho_max_raw)
  if mis_rho_max is not None and (not math.isfinite(mis_rho_max) or mis_rho_max <= 0.0):
    raise ValueError(f"loss_fn_config['mis_rho_max'] must be a finite float > 0, got {mis_rho_max}")

  if mis_rho_min is not None and mis_rho_max is not None and mis_rho_min > mis_rho_max:
    raise ValueError(f"loss_fn_config['mis_rho_min'] ({mis_rho_min}) must be <= loss_fn_config['mis_rho_max'] ({mis_rho_max})")

  return OffPolicyConfig(
    top_p=top_p,
    temperature=temperature,
    mis_rho_min=mis_rho_min,
    mis_rho_max=mis_rho_max,
  )


def apply_top_p(logits: torch.Tensor, top_p: float = 1.0, temperature: float = 1.0) -> torch.Tensor:
  """Toggle 1 (Top-p Replay): scale logits by temperature and mask tokens outside the top-p nucleus to -inf.

  The boolean keep/drop mask is computed inside ``torch.no_grad()`` so autograd does not retain an
  extra ``[chunk, V]`` sorted-logits tensor during backward.
  """
  if temperature <= 0.0:
    raise ValueError(f"temperature must be > 0, got {temperature}")
  if not (0.0 < top_p <= 1.0):
    raise ValueError(f"top_p must be in (0.0, 1.0], got {top_p}")
  if temperature != 1.0:
    logits = logits / temperature
  if top_p >= 1.0:
    return logits

  with torch.no_grad():
    logits_sort, logits_idx = logits.sort(dim=-1, descending=False)
    probs_sort = logits_sort.softmax(dim=-1)
    probs_sum = torch.cumsum(probs_sort, dim=-1)
    top_p_mask = probs_sum <= (1.0 - top_p)
    top_p_mask[..., -1] = False
    drop_mask = torch.zeros_like(top_p_mask).scatter(dim=-1, index=logits_idx, src=top_p_mask)
  return logits.masked_fill(drop_mask, -float("inf"))


def compute_mis_mask(
  ratio: torch.Tensor,
  rho_min: float | None = None,
  rho_max: float | None = None,
) -> torch.Tensor:
  """Toggle 2 (Masked Importance Sampling): detached binary mask ``1[rho_min <= ratio <= rho_max]``."""
  mask = torch.ones_like(ratio)
  detached = ratio.detach()
  if rho_min is not None:
    mask = mask * (detached >= rho_min).to(mask.dtype)
  if rho_max is not None:
    mask = mask * (detached <= rho_max).to(mask.dtype)
  return mask


def cross_entropy_loss(target_logprobs: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
  return -target_logprobs * weights


def importance_sampling_loss(
  target_logprobs: torch.Tensor,
  weights: torch.Tensor,
  old_logprobs: torch.Tensor,
  advantages: torch.Tensor,
  loss_config: dict[str, Any] | None = None,
) -> torch.Tensor:
  cfg = parse_off_policy_config(loss_config)
  ratio = policy_ratio(target_logprobs, old_logprobs)
  effective_ratio = ratio
  if cfg.uses_mis:
    effective_ratio = effective_ratio * compute_mis_mask(ratio, cfg.mis_rho_min, cfg.mis_rho_max)
  elementwise_loss = -(effective_ratio * advantages) * weights
  return torch.nan_to_num(elementwise_loss, nan=0.0, posinf=0.0, neginf=0.0)


def ppo_loss(
  target_logprobs: torch.Tensor,
  weights: torch.Tensor,
  old_logprobs: torch.Tensor,
  advantages: torch.Tensor,
  loss_config: dict[str, Any] | None,
) -> torch.Tensor:
  cfg = parse_off_policy_config(loss_config, allowed_extra_keys=_PPO_EXTRA_CONFIG_KEYS)
  diff = torch.clamp(target_logprobs - old_logprobs, min=-20.0, max=20.0)
  ratio = torch.exp(diff)
  epsilon = loss_config.get("clip_range", 0.2) if loss_config else 0.2
  surr1 = ratio * advantages
  surr2 = torch.clamp(ratio, 1.0 - epsilon, 1.0 + epsilon) * advantages
  elementwise_objective = torch.min(surr1, surr2)
  if cfg.uses_mis:
    mis_mask = compute_mis_mask(ratio, cfg.mis_rho_min, cfg.mis_rho_max)
    elementwise_objective = elementwise_objective * mis_mask
  kl_coeff = loss_config.get("kl_coeff", 0.0) if loss_config else 0.0
  if kl_coeff > 0:
    kl = (ratio - 1) - diff
    elementwise_objective = elementwise_objective - kl_coeff * kl
  return -(elementwise_objective * weights)


def policy_ratio(target_logprobs: torch.Tensor, ref_logprobs: torch.Tensor) -> torch.Tensor:
  return torch.exp(torch.clamp(target_logprobs - ref_logprobs, min=-20.0, max=20.0))
