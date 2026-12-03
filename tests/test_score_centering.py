"""Unit tests for Exact Score Centering, tis_rho_max, and Tinker 0.41.0 stable_reinforce alignment."""

from __future__ import annotations

import math
import unittest
from types import SimpleNamespace

import torch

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


if __name__ == "__main__":
  unittest.main()
