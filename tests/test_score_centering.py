"""Unit tests for Exact Score Centering, tis_rho_max, and Tinker 0.41.0 stable_reinforce alignment."""

from __future__ import annotations

import math
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode

from training import losses
from training.trainer_worker import BaseTrainerWorker
from training.types import Datum, TensorData


class _TinyLM(torch.nn.Module):
  def __init__(self, vocab_size: int = 8, hidden_size: int = 6) -> None:
    super().__init__()
    self.embed = torch.nn.Embedding(vocab_size, hidden_size)
    self.lm_head = torch.nn.Linear(hidden_size, vocab_size, bias=False)
    self._text_cfg = SimpleNamespace(final_logit_softcapping=None, vocab_size=vocab_size)
    self.config = SimpleNamespace(get_text_config=lambda: self._text_cfg)

  def get_output_embeddings(self) -> torch.nn.Module:
    return self.lm_head

  def forward(self, input_ids: torch.Tensor, **kwargs) -> SimpleNamespace:
    return SimpleNamespace(hidden_states=(self.embed(input_ids),))


class TestScoreCenteringMath(unittest.TestCase):
  def test_exact_zero_expected_gradient_unweighted_mis_and_tis(self) -> None:
    # Full vocabulary (K == V) => E_{y~q}[grad_logits loss(y)] must be identically 0 for constant advantage!
    trainer_logits = torch.tensor([2.0, 1.0, 0.2, -0.5, -1.2], dtype=torch.float32)
    sampler_logits = torch.tensor([1.2, 1.5, 0.0, -0.3, -2.0], dtype=torch.float32)
    q_lp = torch.log_softmax(sampler_logits, dim=-1)
    q = torch.exp(q_lp)
    vocab = len(trainer_logits)

    for mode, cfg in (
      ("unweighted", {"score_centering": 1}),
      ("mis", {"mis_rho_min": 0.5, "mis_rho_max": 1.8, "score_centering": 1}),
      ("tis", {"tis_rho_max": 1.4, "score_centering": 1}),
      ("mis_tis", {"mis_rho_min": 0.5, "mis_rho_max": 2.5, "tis_rho_max": 1.4, "score_centering": 1}),
    ):
      expected_grad = torch.zeros_like(trainer_logits)
      for y in range(vocab):
        logits = trainer_logits.clone().detach().requires_grad_(True)
        p_lp = torch.log_softmax(logits, dim=-1)
        target_lp = p_lp[y].reshape(1, 1)
        old_lp = q_lp[y].reshape(1, 1)
        weights = torch.ones((1, 1))
        adv = torch.tensor([[3.5]])
        if mode == "unweighted":
          loss = losses.stable_reinforce_loss(
            target_lp,
            weights,
            adv,
            cfg,
            old_logprobs=None,
            trainer_topk_logprobs=p_lp.reshape(1, 1, vocab),
            sampler_topk_logprobs=q_lp.reshape(1, 1, vocab),
          )
        else:
          loss = losses.stable_reinforce_loss(
            target_lp,
            weights,
            adv,
            cfg,
            old_logprobs=old_lp,
            trainer_topk_logprobs=p_lp.reshape(1, 1, vocab),
            sampler_topk_logprobs=q_lp.reshape(1, 1, vocab),
          )
        loss.sum().backward()
        expected_grad += q[y] * logits.grad
      self.assertLess(expected_grad.abs().max().item(), 1e-5, f"Non-zero expected gradient for mode={mode}: {expected_grad}")

  def test_nonfinite_target_logprob_preserves_score_centering_gradient(self) -> None:
    # Fix #8 (part 2): when top_p masks the sampled token so p(y)=0 (target_logprobs = -inf), q(y) > 0,
    # the -sc centering gradient MUST survive instead of being zeroed by nan_to_num.
    trainer_topk_lp = torch.tensor([[[-0.2, -1.8]]], requires_grad=True)
    sampler_topk_lp = torch.tensor([[[-0.5, -1.2]]])
    target_lp = torch.tensor([[-float("inf")]], requires_grad=True)
    old_lp = torch.tensor([[-3.0]])
    weights = torch.ones((1, 1))
    adv = torch.tensor([[2.0]])

    # Unweighted stable_reinforce:
    loss_u = losses.stable_reinforce_loss(
      target_lp,
      weights,
      adv,
      {"score_centering": 1},
      old_logprobs=None,
      trainer_topk_logprobs=trainer_topk_lp,
      sampler_topk_logprobs=sampler_topk_lp,
    )
    loss_u.sum().backward()
    self.assertTrue(torch.isfinite(trainer_topk_lp.grad).all())
    self.assertGreater(trainer_topk_lp.grad.abs().sum().item(), 1e-4)

    # IS-weighted importance_sampling + SC:
    trainer_topk_lp2 = torch.tensor([[[-0.2, -1.8]]], requires_grad=True)
    loss_is = losses.importance_sampling_loss(
      target_lp.detach(),
      weights,
      old_lp,
      adv,
      {"mis_rho_max": 1.2, "score_centering": 1},
      trainer_topk_logprobs=trainer_topk_lp2,
      sampler_topk_logprobs=sampler_topk_lp,
    )
    loss_is.sum().backward()
    self.assertTrue(torch.isfinite(trainer_topk_lp2.grad).all())
    self.assertGreater(trainer_topk_lp2.grad.abs().sum().item(), 1e-4)

  def test_sharp_trainer_p_tail_5e_7_and_zero_q_tail(self) -> None:
    # Fix #10: p_tail = 5e-7 (between 1e-12 and 1e-6) must NOT drop to rho_tail = 1.
    p_in = 1.0 - 5e-7
    q_in = 0.99  # q_tail = 0.01
    trainer_topk_lp = torch.tensor([[[math.log(p_in)]]], dtype=torch.float64, requires_grad=True)
    sampler_topk_lp = torch.tensor([[[math.log(q_in)]]], dtype=torch.float64)
    sc = losses.compute_score_center(trainer_topk_lp, sampler_topk_lp, weighted=False)
    sc.sum().backward()
    # coef = q_in - (q_tail / p_tail) * p_in = 0.99 - (0.01 / 5e-7) * (1 - 5e-7) ~ -19999.0
    expected_coef = q_in - ((1.0 - q_in) / (1.0 - p_in)) * p_in
    self.assertAlmostEqual(trainer_topk_lp.grad[0, 0, 0].item(), expected_coef, delta=10.0)

    # q_tail == 0 => rho_tail == 0 => coef == q_in (not q_in - 1 * p_in).
    trainer_topk_lp_zero = torch.tensor([[[math.log(0.8)]]], dtype=torch.float64, requires_grad=True)
    sampler_topk_lp_zero = torch.tensor([[[0.0]]], dtype=torch.float64)  # q_in = 1.0, q_tail = 0.0
    sc_zero = losses.compute_score_center(trainer_topk_lp_zero, sampler_topk_lp_zero, weighted=False)
    sc_zero.sum().backward()
    self.assertAlmostEqual(trainer_topk_lp_zero.grad[0, 0, 0].item(), 1.0, places=5)

  def test_ppo_rejects_score_centering_and_tis_rho_max(self) -> None:
    t = torch.tensor([[-1.0]])
    w = torch.ones((1, 1))
    with self.assertRaises(ValueError):
      losses.ppo_loss(t, w, t, w, {"score_centering": 1})
    with self.assertRaises(ValueError):
      losses.ppo_loss(t, w, t, w, {"tis_rho_max": 2.0})
    with self.assertRaises(ValueError):
      losses.parse_loss_config("ppo", losses.OffPolicyConfig(score_centering=True))
    with self.assertRaises(ValueError):
      losses.parse_loss_config("ppo", losses.OffPolicyConfig(tis_rho_max=2.0))

  def test_kl_coeff_validation_rejects_negative_and_nonfinite(self) -> None:
    t = torch.tensor([[-1.0]])
    w = torch.ones((1, 1))
    for bad in (-0.01, -1.0, float("nan"), float("inf"), -float("inf")):
      with self.subTest(bad=bad):
        with self.assertRaises(ValueError):
          losses.parse_loss_config("stable_reinforce", {"kl_coeff": bad})
        with self.assertRaises(ValueError):
          losses.parse_loss_config("ppo", {"kl_coeff": bad})
        with self.assertRaises(ValueError):
          losses.stable_reinforce_loss(t, w, w, {"kl_coeff": bad, "score_centering": 0}, old_logprobs=t)
        with self.assertRaises(ValueError):
          losses.ppo_loss(t, w, t, w, {"kl_coeff": bad})

    self.assertEqual(losses.parse_loss_config("stable_reinforce", {"kl_coeff": 0.0}).kl_coeff, 0.0)
    self.assertEqual(losses.parse_loss_config("stable_reinforce", {"kl_coeff": 0.05}).kl_coeff, 0.05)
    self.assertEqual(losses.parse_loss_config("ppo", {"kl_coeff": 0.02}).kl_coeff, 0.02)
    with self.assertRaises(ValueError):
      losses.parse_loss_config("importance_sampling", {"kl_coeff": 0.01})
    with self.assertRaises(ValueError):
      losses.parse_loss_config("importance_sampling", losses.OffPolicyConfig(kl_coeff=0.01))

  def test_compute_mis_mask_merged_float_and_bool(self) -> None:
    self.assertFalse(hasattr(losses, "_in_range"))
    ratio = torch.tensor([0.2, 0.5, 1.5, 2.0, 2.5], requires_grad=True)
    float_mask = losses.compute_mis_mask(ratio, rho_min=0.5, rho_max=2.0)
    self.assertEqual(float_mask.dtype, ratio.dtype)
    self.assertFalse(float_mask.requires_grad)
    torch.testing.assert_close(float_mask, torch.tensor([0.0, 1.0, 1.0, 1.0, 0.0]))

    bool_mask = losses.compute_mis_mask(ratio, rho_min=0.5, rho_max=2.0, dtype=torch.bool)
    self.assertEqual(bool_mask.dtype, torch.bool)
    self.assertEqual(bool_mask.tolist(), [False, True, True, True, False])

  def test_shared_weighted_is_path_matches_between_stable_reinforce_and_importance_sampling(self) -> None:
    old_lp = torch.tensor([[-1.0, -0.8]])
    weights = torch.tensor([[1.0, 1.0]])
    adv = torch.tensor([[1.5, -0.7]])
    sampler_topk = torch.tensor([[[-0.4, -1.2], [-0.5, -1.1]]])

    t1 = torch.tensor([[-0.9, -1.3]], requires_grad=True)
    k1 = torch.tensor([[[-0.3, -1.4], [-0.6, -1.0]]], requires_grad=True)
    loss_sr = losses.stable_reinforce_loss(
      t1,
      weights,
      adv,
      {"mis_rho_min": 0.4, "mis_rho_max": 2.0, "tis_rho_max": 1.5},
      old_logprobs=old_lp,
      trainer_topk_logprobs=k1,
      sampler_topk_logprobs=sampler_topk,
    )
    loss_sr.sum().backward()

    t2 = t1.detach().clone().requires_grad_(True)
    k2 = k1.detach().clone().requires_grad_(True)
    loss_is = losses.importance_sampling_loss(
      t2,
      weights,
      old_lp,
      adv,
      {"mis_rho_min": 0.4, "mis_rho_max": 2.0, "tis_rho_max": 1.5, "score_centering": 1},
      trainer_topk_logprobs=k2,
      sampler_topk_logprobs=sampler_topk,
    )
    loss_is.sum().backward()

    torch.testing.assert_close(loss_sr, loss_is)
    torch.testing.assert_close(t1.grad, t2.grad)
    torch.testing.assert_close(k1.grad, k2.grad)

    # Defaults preserved: stable_reinforce defaults score_centering=True; importance_sampling defaults False.
    self.assertTrue(losses.parse_loss_config("stable_reinforce", None).score_centering)
    self.assertFalse(losses.parse_loss_config("importance_sampling", None).score_centering)


class TestStableReinforceEndToEnd(unittest.TestCase):
  def test_datum_2d_flattening_and_ragged_rejection(self) -> None:
    d = Datum.model_validate(
      {
        "model_input": {"chunks": [{"tokens": [1, 2]}]},
        "loss_fn_inputs": {
          "target_tokens": [2, 3],
          "topk_token_ids": [[0, 1], [2, 3]],
          "topk_logprobs": [[-0.2, -1.5], [-0.3, -1.2]],
        },
      }
    )
    self.assertEqual(d.loss_fn_inputs["topk_token_ids"].shape, [2, 2])
    self.assertEqual(d.loss_fn_inputs["topk_token_ids"].data, [0, 1, 2, 3])

    with self.assertRaises(ValueError):
      Datum.model_validate(
        {
          "model_input": [1, 2],
          "loss_fn_inputs": {"topk_token_ids": [[0, 1], [2]]},
        }
      )

  def test_trainer_worker_runs_stable_reinforce_and_rejects_ppo_sc(self) -> None:
    torch.manual_seed(0)
    model = _TinyLM(vocab_size=8, hidden_size=6)
    worker = BaseTrainerWorker()
    worker.device = torch.device("cpu")
    datum = Datum(
      model_input=[1, 2, 3],
      loss_fn_inputs={
        "target_tokens": TensorData(data=[2, 3, 4]),
        "weights": TensorData(data=[0.0, 1.0, 1.0]),
        "logprobs": TensorData(data=[0.0, -1.0, -1.2]),
        "advantages": TensorData(data=[0.0, 1.0, -0.5]),
        "topk_token_ids": TensorData(data=[0, 1, 2, 3, 4, 5], shape=[3, 2]),
        "topk_logprobs": TensorData(data=[-99999.0, -99999.0, -0.5, -1.2, -0.4, -1.5], shape=[3, 2]),
      },
    )
    out = worker.forward_backward(model, [datum], loss_fn="stable_reinforce", loss_config={"mis_rho_max": 3.0, "kl_coeff": 0.01})
    self.assertIn("metrics", out)
    self.assertEqual(len(out["loss_fn_outputs"]), 1)

    with self.assertRaises(ValueError):
      worker.forward_backward(model, [datum], loss_fn="ppo", loss_config={"score_centering": 1})


class _DeviceOps(TorchDispatchMode):
  """Records every op that touches a tensor on `device`."""

  def __init__(self, device: str) -> None:
    super().__init__()
    self.device = device
    self.ops: list[str] = []

  def __torch_dispatch__(self, func, types, args=(), kwargs=None):
    kwargs = kwargs or {}
    on_device = any(isinstance(a, torch.Tensor) and a.device.type == self.device for a in (*args, *kwargs.values()))
    out = func(*args, **kwargs)
    if on_device or (isinstance(out, torch.Tensor) and out.device.type == self.device):
      self.ops.append(str(func))
    return out


def _topk_datum(length: int, *, include_logprobs: bool = True, k: int = 2) -> Datum:
  tokens = [(i % 7) + 1 for i in range(length)]
  inputs: dict[str, TensorData] = {
    "target_tokens": TensorData(data=[((t + 1) % 7) + 1 for t in tokens]),
    "weights": TensorData(data=[0.0] + [1.0] * max(0, length - 1)),
    "advantages": TensorData(data=[0.0] + [0.5 if i % 2 == 0 else -0.25 for i in range(max(0, length - 1))]),
    "topk_token_ids": TensorData(data=[(i + j) % 8 for i in range(length) for j in range(k)], shape=[length, k]),
    "topk_logprobs": TensorData(data=[-0.4 - 0.3 * j for _ in range(length) for j in range(k)], shape=[length, k]),
  }
  if include_logprobs:
    inputs["logprobs"] = TensorData(data=[-0.8] * length)
  return Datum(model_input=tokens, loss_fn_inputs=inputs)


class TestScoreCenteringTPUPadding(unittest.TestCase):
  def test_pad_topk_inputs_host_side_two_device_ops(self) -> None:
    with patch.dict(os.environ, {"OPEN_RL_DEVICE": "cpu"}):
      worker = BaseTrainerWorker()
    worker.device = torch.device("meta")
    real_data = [_topk_datum(5), _topk_datum(3), _topk_datum(7)]
    batch_data = [*real_data, BaseTrainerWorker.padding_datum()]
    _input_ids, _attention_mask, input_lengths = worker.pad_model_inputs(batch_data)
    _targets, weights, lengths = worker.pad_targets_and_weights(batch_data, input_lengths)
    with _DeviceOps("meta") as ops:
      padded_ids, padded_lps = worker.pad_topk_inputs(batch_data, lengths, weights, real_rows=len(real_data))
    self.assertEqual(len(ops.ops), 2, ops.ops)
    self.assertEqual(padded_ids.shape, (4, weights.shape[1], 2))
    self.assertEqual(padded_lps.shape, (4, weights.shape[1], 2))

  def test_shape_bucketing_non_power_of_two_batch_matches_unbucketed(self) -> None:
    cases = [
      ("stable_reinforce", {"mis_rho_max": 3.0, "kl_coeff": 0.01}, True),
      ("stable_reinforce", {"score_centering": 1}, False),
      ("stable_reinforce", {"score_centering": 0}, False),
      ("importance_sampling", {"score_centering": 1, "mis_rho_max": 3.0}, True),
    ]
    for loss_fn, loss_config, include_logprobs in cases:
      with self.subTest(loss_fn=loss_fn, loss_config=loss_config, include_logprobs=include_logprobs):
        torch.manual_seed(0)
        model = _TinyLM(vocab_size=8, hidden_size=6)
        with patch.dict(os.environ, {"OPEN_RL_DEVICE": "cpu"}):
          worker = BaseTrainerWorker()
        # 3 datums => padded to 4 rows x 64 positions under TPU shape bucketing.
        data = [
          _topk_datum(3, include_logprobs=include_logprobs),
          _topk_datum(5, include_logprobs=include_logprobs),
          _topk_datum(4, include_logprobs=include_logprobs),
        ]

        model.zero_grad(set_to_none=True)
        with patch.object(BaseTrainerWorker, "shape_bucketing_enabled", return_value=False):
          unbucketed = worker.forward_backward(model, data, loss_fn=loss_fn, loss_config=loss_config)
        unbucketed_grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}

        model.zero_grad(set_to_none=True)
        with patch.object(BaseTrainerWorker, "shape_bucketing_enabled", return_value=True):
          bucketed = worker.forward_backward(model, data, loss_fn=loss_fn, loss_config=loss_config)
        bucketed_grads = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}

        self.assertAlmostEqual(bucketed["metrics"]["loss:sum"], unbucketed["metrics"]["loss:sum"], places=5)
        self.assertEqual(bucketed_grads.keys(), unbucketed_grads.keys())
        for name, expected_grad in unbucketed_grads.items():
          torch.testing.assert_close(bucketed_grads[name], expected_grad, rtol=1e-4, atol=1e-5, msg=name)

  def test_stable_reinforce_still_rejects_mixed_real_logprobs_under_bucketing(self) -> None:
    torch.manual_seed(0)
    model = _TinyLM(vocab_size=8, hidden_size=6)
    with patch.dict(os.environ, {"OPEN_RL_DEVICE": "cpu"}):
      worker = BaseTrainerWorker()
    data = [_topk_datum(3, include_logprobs=True), _topk_datum(4, include_logprobs=False), _topk_datum(5, include_logprobs=False)]
    with patch.object(BaseTrainerWorker, "shape_bucketing_enabled", return_value=True), self.assertRaises(ValueError):
      worker.forward_backward(model, data, loss_fn="stable_reinforce", loss_config={"score_centering": 0})

  def test_stable_reinforce_rejects_mixed_logprobs_across_microbatches_and_shards(self) -> None:
    torch.manual_seed(0)
    model = _TinyLM(vocab_size=8, hidden_size=6)
    data = [_topk_datum(3, include_logprobs=True), _topk_datum(4, include_logprobs=False)]

    # Microbatching: budget=0 puts each datum in its own pass; must still reject before plan_passes.
    with patch.dict(os.environ, {"OPEN_RL_DEVICE": "cpu", "OPEN_RL_TRAIN_TOKEN_BUDGET": "0"}):
      worker = BaseTrainerWorker()
      with patch.object(worker, "plan_passes", wraps=worker.plan_passes) as spy_plan:
        with self.assertRaisesRegex(ValueError, "consistently include or omit 'logprobs'"):
          worker.forward_backward(model, data, loss_fn="stable_reinforce", loss_config={"score_centering": 0})
        self.assertEqual(spy_plan.call_count, 0)

    # DP sharding: shard_count=2 would place datum 0 on rank 0 and datum 1 on rank 1; must reject before sharding.
    with patch.dict(os.environ, {"OPEN_RL_DEVICE": "cpu"}):
      worker = BaseTrainerWorker()
      with (
        patch.object(worker, "shard_count", return_value=2),
        patch.object(worker, "shard_rank", return_value=0),
        patch.object(worker, "plan_passes", wraps=worker.plan_passes) as spy_plan,
      ):
        with self.assertRaisesRegex(ValueError, "consistently include or omit 'logprobs'"):
          worker.forward_backward(model, data, loss_fn="stable_reinforce", loss_config={"score_centering": 0})
        self.assertEqual(spy_plan.call_count, 0)

  def test_stable_reinforce_padding_only_aligned_rank_preserves_weighted_mode(self) -> None:
    # With aligned_shapes=True and 1 datum across 2 ranks, rank 1 has real_rows=0 (only padding_datum()).
    # Request-level logprobs detection must keep rank 1 in weighted mode so kl_coeff > 0 succeeds.
    torch.manual_seed(0)
    model = _TinyLM(vocab_size=8, hidden_size=6)
    data = [_topk_datum(3, include_logprobs=True)]
    with patch.dict(os.environ, {"OPEN_RL_DEVICE": "cpu"}):
      worker = BaseTrainerWorker()
    worker.aligned_shapes = True
    with (
      patch.object(worker, "shard_count", return_value=2),
      patch.object(worker, "shard_rank", return_value=1),
      patch.object(
        worker, "shard_all_gather_object", side_effect=lambda x: [x, x] if isinstance(x, int) else [x, {0: {"logprobs": {"data": [0.0]}}}]
      ),
      patch.object(worker, "shard_all_reduce_sum", side_effect=lambda x: x),
    ):
      out = worker.forward_backward(model, data, loss_fn="stable_reinforce", loss_config={"kl_coeff": 0.01})
    self.assertIn("metrics", out)

  def test_off_policy_config_parsed_once_per_request_across_microbatches(self) -> None:
    torch.manual_seed(0)
    model = _TinyLM(vocab_size=8, hidden_size=6)
    data = [_topk_datum(3, include_logprobs=True), _topk_datum(4, include_logprobs=True), _topk_datum(5, include_logprobs=True)]
    cases = [
      ("stable_reinforce", {"mis_rho_max": 3.0, "kl_coeff": 0.01}),
      ("importance_sampling", {"mis_rho_max": 3.0, "score_centering": 1}),
      ("ppo", {"clip_range": 0.2, "kl_coeff": 0.01, "mis_rho_max": 3.0}),
    ]
    for loss_fn, loss_config in cases:
      with self.subTest(loss_fn=loss_fn), patch.dict(os.environ, {"OPEN_RL_DEVICE": "cpu", "OPEN_RL_TRAIN_TOKEN_BUDGET": "0"}):
        worker = BaseTrainerWorker()
        with patch.object(losses, "parse_off_policy_config", wraps=losses.parse_off_policy_config) as spy_parse:
          worker.forward_backward(model, data, loss_fn=loss_fn, loss_config=loss_config)
        self.assertEqual(spy_parse.call_count, 1)


if __name__ == "__main__":
  unittest.main()
