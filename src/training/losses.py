"""Training loss functions and off-policy RL corrections.

When the trainer and sampler policies diverge (for example across different
floating-point precisions, different inference/training engines, or off-policy
steps), the sampler policy ``pi_sampler`` and trainer policy ``pi_trainer``
differ even at identical step weights. Three independent toggles in
``loss_fn_config`` correct for this off-policy mismatch:

1. **Top-p / Temperature Replay** (``loss_fn_config["top_p"]``, plus optional
   ``"temperature"``): applies to ``importance_sampling``, ``stable_reinforce``,
   and ``ppo``. Re-applies temperature scaling and top-p nucleus truncation to
   the trainer's vocabulary logits before ``log_softmax`` so ``pi_trainer``
   normalizes over the truncated nucleus support, matching
   ``SamplingParams(top_p=..., temperature=...)`` on the sampler. Requires a
   sampler returning ``processed_logprobs`` (for example GPU vLLM with
   ``VLLM_LOGPROBS_MODE=processed_logprobs``); ``vllm-torchtpu`` currently
   returns raw logprobs, so do not enable replay with a TPU sampler (MIS/TIS
   and Score Centering work with raw logprobs).
2. **Masked / Truncated Importance Sampling (MIS / TIS)**
   (``loss_fn_config["mis_rho_min"]``, ``"mis_rho_max"``, ``"tis_rho_max"``):
   masks tokens outside ``[mis_rho_min, mis_rho_max]`` and/or caps ratios at
   ``tis_rho_max``.
3. **Score Centering (SC)** (``loss_fn="stable_reinforce"`` or
   ``loss_fn_config["score_centering"] = 1`` on ``importance_sampling``):
   subtracts the sampler-expectation of the per-token score term,
   ``E_{v~q}[w(v) grad log pi_trainer(v)]``, so a constant advantage no longer
   moves the policy. Score Centering is rejected on clipped ``ppo``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch

MASK_LOGPROB_THRESHOLD = -9999.0
TAIL_MASS_EPS = 1e-12

_OFF_POLICY_CONFIG_KEYS = frozenset({"top_p", "temperature", "mis_rho_min", "mis_rho_max", "tis_rho_max", "score_centering"})
_PPO_EXTRA_CONFIG_KEYS = frozenset({"clip_range", "kl_coeff"})
_STABLE_REINFORCE_EXTRA_CONFIG_KEYS = frozenset({"kl_coeff"})


@dataclass(frozen=True)
class OffPolicyConfig:
  """Parsed off-policy RL correction toggles from ``loss_fn_config``."""

  top_p: float = 1.0
  temperature: float = 1.0
  mis_rho_min: float | None = None
  mis_rho_max: float | None = None
  tis_rho_max: float | None = None
  score_centering: bool = False

  @property
  def uses_logit_replay(self) -> bool:
    return self.top_p < 1.0 or self.temperature != 1.0

  @property
  def uses_mis(self) -> bool:
    return self.mis_rho_min is not None or self.mis_rho_max is not None


def _parse_bool_toggle(value: Any, name: str, *, default: bool = False) -> bool:
  if value is None:
    return default
  if value in (False, 0, 0.0):
    return False
  if value in (True, 1, 1.0):
    return True
  if isinstance(value, str):
    lowered = value.strip().lower()
    if lowered in ("", "0", "false"):
      return False
    if lowered in ("1", "true"):
      return True
  raise ValueError(f"loss_fn_config[{name!r}] must be a boolean (0/1 or 'true'/'false'), got {value!r}")


def parse_off_policy_config(
  loss_config: dict[str, Any] | None,
  *,
  allowed_extra_keys: frozenset[str] = frozenset(),
  default_score_centering: bool = False,
) -> OffPolicyConfig:
  """Validate and extract off-policy correction toggles, rejecting unknown keys."""
  if not loss_config:
    return OffPolicyConfig(score_centering=default_score_centering)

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

  tis_max_raw = loss_config.get("tis_rho_max")
  tis_rho_max = None if tis_max_raw is None else float(tis_max_raw)
  if tis_rho_max is not None and (not math.isfinite(tis_rho_max) or tis_rho_max <= 0.0):
    raise ValueError(f"loss_fn_config['tis_rho_max'] must be a finite float > 0, got {tis_rho_max}")

  score_centering = _parse_bool_toggle(loss_config.get("score_centering"), "score_centering", default=default_score_centering)

  return OffPolicyConfig(
    top_p=top_p,
    temperature=temperature,
    mis_rho_min=mis_rho_min,
    mis_rho_max=mis_rho_max,
    tis_rho_max=tis_rho_max,
    score_centering=score_centering,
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


def _in_range(ratio: torch.Tensor, rho_min: float | None, rho_max: float | None) -> torch.Tensor:
  keep = torch.ones_like(ratio, dtype=torch.bool)
  if rho_min is not None:
    keep = keep & (ratio >= rho_min)
  if rho_max is not None:
    keep = keep & (ratio <= rho_max)
  return keep


def compute_score_center(
  trainer_topk_logprobs: torch.Tensor,
  sampler_topk_logprobs: torch.Tensor,
  rho_min: float | None = None,
  rho_max: float | None = None,
  *,
  tis_rho_max: float | None = None,
  weighted: bool = True,
) -> torch.Tensor:
  """Toggle 3 (Score Centering): surrogate ``S_t`` whose gradient is the expected score under the sampler.

  - ``weighted=True`` (MIS/TIS-weighted IS): ``E_{v~q}[m(v) * min(rho(v), tis_rho_max) * grad log p(v)]``
  - ``weighted=False`` (unweighted REINFORCE): ``E_{v~q}[grad log p(v)]``
  """
  sampler_valid = (sampler_topk_logprobs > MASK_LOGPROB_THRESHOLD) & torch.isfinite(sampler_topk_logprobs)
  trainer_valid = torch.isfinite(trainer_topk_logprobs)
  valid = sampler_valid & trainer_valid
  safe_trainer_lp = torch.where(trainer_valid, trainer_topk_logprobs, torch.zeros_like(trainer_topk_logprobs))
  p = torch.where(valid, torch.exp(safe_trainer_lp.detach()), torch.zeros_like(safe_trainer_lp))
  safe_sampler_lp = torch.where(sampler_valid, sampler_topk_logprobs, torch.zeros_like(sampler_topk_logprobs))
  q = torch.where(sampler_valid, torch.exp(safe_sampler_lp), torch.zeros_like(p))

  # Tail bucket: everything outside the recorded top-K (or masked out by top-p).
  p_tail = (1.0 - p.sum(dim=-1)).clamp_min(0.0)
  q_tail = (1.0 - q.sum(dim=-1)).clamp_min(0.0)

  if not weighted:
    rho_tail = torch.where(
      q_tail <= 0.0,
      torch.zeros_like(p_tail),
      torch.where(p_tail > TAIL_MASS_EPS, q_tail / p_tail.clamp_min(TAIL_MASS_EPS), torch.ones_like(p_tail)),
    )
    coef = q - rho_tail.unsqueeze(-1) * p
  else:
    ratio = p / q.clamp_min(1e-30)
    kept = valid & _in_range(ratio, rho_min, rho_max)
    eff_ratio = ratio.clamp_max(tis_rho_max) if tis_rho_max is not None else ratio
    q_weighted = torch.where(kept, q * eff_ratio, torch.zeros_like(p))

    tail_ratio = torch.where(q_tail > 0.0, p_tail / q_tail.clamp_min(TAIL_MASS_EPS), torch.zeros_like(p_tail))
    tail_kept = (q_tail > 0.0) & (p_tail > TAIL_MASS_EPS) & _in_range(tail_ratio, rho_min, rho_max)
    tail_eff_ratio = tail_ratio.clamp_max(tis_rho_max) if tis_rho_max is not None else tail_ratio
    tail_weight_over_p = torch.where(
      tail_kept,
      (q_tail * tail_eff_ratio) / p_tail.clamp_min(TAIL_MASS_EPS),
      torch.zeros_like(p_tail),
    )
    coef = q_weighted - tail_weight_over_p.unsqueeze(-1) * p

  return (coef.detach() * torch.where(valid, safe_trainer_lp, torch.zeros_like(safe_trainer_lp))).sum(dim=-1)


def apply_score_centering(
  weighted_term: torch.Tensor,
  trainer_topk_logprobs: torch.Tensor,
  sampler_topk_logprobs: torch.Tensor,
  rho_min: float | None = None,
  rho_max: float | None = None,
  *,
  tis_rho_max: float | None = None,
  weighted: bool = True,
) -> torch.Tensor:
  """Return ``weighted_term - (S_t - stop_grad(S_t))``."""
  score_center = compute_score_center(
    trainer_topk_logprobs,
    sampler_topk_logprobs,
    rho_min,
    rho_max,
    tis_rho_max=tis_rho_max,
    weighted=weighted,
  )
  return weighted_term - (score_center - score_center.detach())


def cross_entropy_loss(target_logprobs: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
  return -target_logprobs * weights


def _effective_is_ratio(
  target_logprobs: torch.Tensor,
  old_logprobs: torch.Tensor,
  cfg: OffPolicyConfig,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
  """Compute `(raw_ratio, effective_ratio, diff)` safely handling non-finite `target_logprobs`."""
  finite_target = torch.isfinite(target_logprobs)
  safe_target_lp = torch.where(finite_target, target_logprobs, torch.zeros_like(target_logprobs))
  diff = torch.clamp(safe_target_lp - old_logprobs, min=-20.0, max=20.0)
  raw_ratio = torch.where(finite_target, torch.exp(diff), torch.zeros_like(target_logprobs))
  effective_ratio = raw_ratio
  if cfg.uses_mis:
    effective_ratio = effective_ratio * compute_mis_mask(raw_ratio, cfg.mis_rho_min, cfg.mis_rho_max)
  if cfg.tis_rho_max is not None:
    # Truncated Importance Sampling: detached scale min(rho, C) / rho so value is min(rho, C)
    # and gradient is min(rho, C) * grad log p(y), matching Score Centering's E_q[min(rho, C) grad log p].
    detached = raw_ratio.detach()
    tis_scale = torch.where(detached > cfg.tis_rho_max, cfg.tis_rho_max / detached.clamp_min(1e-30), torch.ones_like(detached))
    effective_ratio = effective_ratio * tis_scale
  return raw_ratio, effective_ratio, diff


def stable_reinforce_loss(
  target_logprobs: torch.Tensor,
  weights: torch.Tensor,
  advantages: torch.Tensor,
  loss_config: dict[str, Any] | None = None,
  *,
  old_logprobs: torch.Tensor | None = None,
  trainer_topk_logprobs: torch.Tensor | None = None,
  sampler_topk_logprobs: torch.Tensor | None = None,
) -> torch.Tensor:
  """Tinker 0.41.0 ``stable_reinforce`` loss: Score Centering with optional IS/MIS/TIS and KL penalty.

  Sanitizes non-finite ``target_logprobs`` (e.g. ``-inf`` when ``top_p`` masks a sampled token so
  ``p(y) = 0, q(y) > 0``) *before* subtracting ``(sc - sc.detach())`` so the ``-sc`` centering
  gradient is preserved instead of being zeroed out by ``nan_to_num``.
  """
  cfg = parse_off_policy_config(
    loss_config,
    allowed_extra_keys=_STABLE_REINFORCE_EXTRA_CONFIG_KEYS,
    default_score_centering=True,
  )
  kl_coeff = float(loss_config.get("kl_coeff", 0.0)) if loss_config else 0.0
  if old_logprobs is None:
    if cfg.uses_mis or cfg.tis_rho_max is not None or kl_coeff > 0.0:
      raise ValueError("mis_rho_min, mis_rho_max, tis_rho_max, and kl_coeff require 'logprobs' in loss_fn_inputs")
    # Sanitize -inf BEFORE subtracting (sc - sc.detach()) so the centering gradient survives.
    effective_term = torch.where(torch.isfinite(target_logprobs), target_logprobs, torch.zeros_like(target_logprobs))
    if cfg.score_centering:
      if trainer_topk_logprobs is None or sampler_topk_logprobs is None:
        raise ValueError("loss_fn='stable_reinforce' with score_centering requires topk_token_ids and topk_logprobs")
      effective_term = apply_score_centering(effective_term, trainer_topk_logprobs, sampler_topk_logprobs, weighted=False)
    elementwise_loss = -(effective_term * advantages) * weights
    return torch.nan_to_num(elementwise_loss, nan=0.0, posinf=0.0, neginf=0.0)

  raw_ratio, effective_ratio, diff = _effective_is_ratio(target_logprobs, old_logprobs, cfg)
  if cfg.score_centering:
    if trainer_topk_logprobs is None or sampler_topk_logprobs is None:
      raise ValueError("loss_fn='stable_reinforce' with score_centering requires topk_token_ids and topk_logprobs")
    effective_ratio = apply_score_centering(
      effective_ratio,
      trainer_topk_logprobs,
      sampler_topk_logprobs,
      cfg.mis_rho_min,
      cfg.mis_rho_max,
      tis_rho_max=cfg.tis_rho_max,
      weighted=True,
    )
  elementwise_objective = effective_ratio * advantages
  if kl_coeff > 0.0:
    finite_target = torch.isfinite(target_logprobs)
    kl = torch.where(finite_target, (raw_ratio - 1.0) - diff, torch.zeros_like(raw_ratio))
    elementwise_objective = elementwise_objective - kl_coeff * kl
  elementwise_loss = -(elementwise_objective * weights)
  return torch.nan_to_num(elementwise_loss, nan=0.0, posinf=0.0, neginf=0.0)


def importance_sampling_loss(
  target_logprobs: torch.Tensor,
  weights: torch.Tensor,
  old_logprobs: torch.Tensor,
  advantages: torch.Tensor,
  loss_config: dict[str, Any] | None = None,
  trainer_topk_logprobs: torch.Tensor | None = None,
  sampler_topk_logprobs: torch.Tensor | None = None,
) -> torch.Tensor:
  cfg = parse_off_policy_config(loss_config)
  _, effective_ratio, _ = _effective_is_ratio(target_logprobs, old_logprobs, cfg)
  if cfg.score_centering:
    if trainer_topk_logprobs is None or sampler_topk_logprobs is None:
      raise ValueError("loss_fn_config['score_centering'] requires topk_token_ids and topk_logprobs")
    effective_ratio = apply_score_centering(
      effective_ratio,
      trainer_topk_logprobs,
      sampler_topk_logprobs,
      cfg.mis_rho_min,
      cfg.mis_rho_max,
      tis_rho_max=cfg.tis_rho_max,
      weighted=True,
    )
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
  if cfg.score_centering:
    raise ValueError("loss_fn_config['score_centering'] is not supported with loss_fn='ppo'; use loss_fn='stable_reinforce' or 'importance_sampling'")
  if cfg.tis_rho_max is not None:
    raise ValueError("loss_fn_config['tis_rho_max'] is not supported with loss_fn='ppo'; use loss_fn='stable_reinforce' or 'importance_sampling'")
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
