"""AdamW over fp32 master copies of low-precision parameters.

The model keeps its parameters in the compute dtype (bf16), so the forward and
backward are the same bf16 modules the sampler runs. The optimizer keeps an
fp32 master copy of each parameter next to its fp32 moments, applies the update
to the master, and writes the master back, rounded, into the parameter. Small
updates accumulate in the master until they move the bf16 value, instead of
being rounded away on every step.

Everything the optimizer owns is a tensor in optimizer.state[param], keyed by
the model's parameter like torch.optim.AdamW's state. The FFT trainer's CPU
offload, which moves every tensor in the optimizer state, and state_dict /
load_state_dict carry the masters with no special case.
"""

import math
from collections import defaultdict
from collections.abc import Iterable
from copy import deepcopy
from itertools import chain
from typing import Any

import torch


class MasterWeightAdamW(torch.optim.Optimizer):
  """torch.optim.AdamW (decoupled weight decay, no amsgrad) with the update
  computed on an fp32 master copy of each parameter."""

  def __init__(
    self,
    params: Iterable[torch.nn.Parameter],
    lr: float = 1e-3,
    betas: tuple[float, float] = (0.9, 0.999),
    eps: float = 1e-8,
    weight_decay: float = 1e-2,
    master_dtype: torch.dtype = torch.float32,
  ):
    if lr < 0.0 or eps < 0.0 or weight_decay < 0.0 or not (0.0 <= betas[0] < 1.0 and 0.0 <= betas[1] < 1.0):
      raise ValueError(f"Invalid AdamW hyperparameters: lr={lr}, betas={betas}, eps={eps}, weight_decay={weight_decay}")
    super().__init__(params, {"lr": lr, "betas": betas, "eps": eps, "weight_decay": weight_decay})
    self.master_dtype = master_dtype

  def load_state_dict(self, state_dict: dict[str, Any]) -> None:
    """Restore optimizer state directly into ``master_dtype`` on each param's device.

    Skips ``super().load_state_dict()`` so floating-point masters and moments are
    never transiently cast down to the parameter's compute dtype (e.g. bf16) or
    allocated twice on the accelerator. Keeps ``step`` on CPU to avoid per-param
    device syncs, maps keys via ``state_dict["param_groups"]``, and backfills
    missing ``"master"`` tensors when loading a plain ``torch.optim.AdamW`` state.
    """
    state_dict = state_dict.copy()
    for pre_hook in self._optimizer_load_state_dict_pre_hooks.values():
      hook_result = pre_hook(self, state_dict)
      if hook_result is not None:
        state_dict = hook_result

    groups = self.param_groups
    saved_groups = deepcopy(state_dict["param_groups"])
    if len(groups) != len(saved_groups):
      raise ValueError("loaded state dict has a different number of parameter groups")
    if any(len(g["params"]) != len(sg["params"]) for g, sg in zip(groups, saved_groups, strict=True)):
      raise ValueError("loaded state dict contains a parameter group that doesn't match the size of optimizer's group")

    id_map = dict(
      zip(
        chain.from_iterable(g["params"] for g in saved_groups),
        chain.from_iterable(g["params"] for g in groups),
        strict=True,
      )
    )

    new_state: defaultdict[torch.nn.Parameter, dict[str, Any]] = defaultdict(dict)
    for key, saved in state_dict["state"].items():
      if key not in id_map:
        new_state[key] = deepcopy(saved)
        continue
      param = id_map[key]
      if not saved:
        continue
      restored: dict[str, Any] = {}
      if "step" in saved:
        step_val = saved["step"]
        step_scalar = float(step_val.item()) if isinstance(step_val, torch.Tensor) else float(step_val)
        restored["step"] = torch.tensor(step_scalar, dtype=torch.float32, device="cpu")
      else:
        restored["step"] = torch.tensor(0.0, dtype=torch.float32, device="cpu")

      if "master" in saved:
        restored["master"] = saved["master"].to(device=param.device, dtype=self.master_dtype, copy=True)
      else:
        restored["master"] = param.detach().to(device=param.device, dtype=self.master_dtype, copy=True)

      for moment_key in ("exp_avg", "exp_avg_sq"):
        if moment_key in saved:
          restored[moment_key] = saved[moment_key].to(device=param.device, dtype=self.master_dtype, copy=True)
        else:
          restored[moment_key] = torch.zeros_like(restored["master"])

      for extra_key, extra_val in saved.items():
        if extra_key not in restored:
          restored[extra_key] = extra_val.to(device=param.device, copy=True) if isinstance(extra_val, torch.Tensor) else deepcopy(extra_val)
      new_state[param] = restored

    param_groups = []
    for group, saved_group in zip(groups, saved_groups, strict=True):
      saved_group["params"] = group["params"]
      if "param_names" in group and "param_names" not in saved_group:
        saved_group["param_names"] = group["param_names"]
      param_groups.append(saved_group)

    self.__setstate__({"state": new_state, "param_groups": param_groups})
    for post_hook in self._optimizer_load_state_dict_post_hooks.values():
      post_hook(self)

  def init_state(self, param: torch.nn.Parameter) -> dict:
    state = self.state[param]
    if not state:
      state["step"] = torch.tensor(0.0)
      state["master"] = param.detach().to(device=param.device, dtype=self.master_dtype, copy=True)
      state["exp_avg"] = torch.zeros_like(state["master"])
      state["exp_avg_sq"] = torch.zeros_like(state["master"])
    return state

  @torch.no_grad()
  def step(self, closure=None):
    loss = None
    if closure is not None:
      with torch.enable_grad():
        loss = closure()
    for group in self.param_groups:
      lr, (beta1, beta2), eps, weight_decay = group["lr"], group["betas"], group["eps"], group["weight_decay"]
      for param in group["params"]:
        if param.grad is None:
          continue
        if param.grad.is_sparse:
          raise RuntimeError("MasterWeightAdamW does not support sparse gradients")
        state = self.init_state(param)
        master, exp_avg, exp_avg_sq = state["master"], state["exp_avg"], state["exp_avg_sq"]
        grad = param.grad.to(device=master.device, dtype=master.dtype)
        state["step"] += 1
        step = state["step"].item()

        # The same arithmetic as torch.optim.AdamW's single-tensor path.
        if weight_decay != 0.0:
          master.mul_(1 - lr * weight_decay)
        exp_avg.lerp_(grad, 1 - beta1)
        exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
        bias_correction1 = 1 - beta1**step
        bias_correction2_sqrt = math.sqrt(1 - beta2**step)
        denom = exp_avg_sq.sqrt().div_(bias_correction2_sqrt).add_(eps)
        master.addcdiv_(exp_avg, denom, value=-lr / bias_correction1)

        param.copy_(master)
    return loss
