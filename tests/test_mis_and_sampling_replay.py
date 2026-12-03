"""Unit tests for Masked Importance Sampling (MIS), top-p/temperature replay, and Automodel worker support."""

from __future__ import annotations

import contextlib
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from training import automodel_worker, losses
from training.trainer_worker import BaseTrainerWorker, validate_topk_token_ids
from training.types import Datum, TensorData


class _TinyLM(torch.nn.Module):
  def __init__(self, vocab_size: int = 16, hidden_size: int = 8, softcap: float | None = None) -> None:
    super().__init__()
    self.embed = torch.nn.Embedding(vocab_size, hidden_size)
    self.proj = torch.nn.Linear(hidden_size, hidden_size)
    self.lm_head = torch.nn.Linear(hidden_size, vocab_size, bias=False)
    self._text_cfg = SimpleNamespace(final_logit_softcapping=softcap, vocab_size=vocab_size)
    self.config = SimpleNamespace(get_text_config=lambda: self._text_cfg)

  def get_output_embeddings(self) -> torch.nn.Module:
    return self.lm_head

  def forward(self, input_ids: torch.Tensor, **kwargs) -> SimpleNamespace:
    h = torch.tanh(self.proj(self.embed(input_ids)))
    return SimpleNamespace(hidden_states=(h,))


class TestOffPolicyConfigAndLosses(unittest.TestCase):
  def test_parse_off_policy_config_rejects_unknown_keys(self) -> None:
    with self.assertRaisesRegex(ValueError, "Unknown loss_fn_config"):
      losses.parse_off_policy_config({"mis_ratio_max": 2.0})
    with self.assertRaisesRegex(ValueError, "Unknown loss_fn_config"):
      losses.parse_off_policy_config({"clip_range": 0.2})
    cfg = losses.parse_off_policy_config(
      {"clip_range": 0.2, "kl_coeff": 0.01, "mis_rho_min": 0.5, "mis_rho_max": 2.0, "top_p": 0.9, "temperature": 0.8},
      allowed_extra_keys=losses._PPO_EXTRA_CONFIG_KEYS,
    )
    self.assertEqual((cfg.top_p, cfg.temperature, cfg.mis_rho_min, cfg.mis_rho_max), (0.9, 0.8, 0.5, 2.0))

  def test_parse_off_policy_config_validates_bounds(self) -> None:
    for bad in (
      {"top_p": 0.0},
      {"top_p": 1.5},
      {"temperature": 0.0},
      {"mis_rho_min": -0.1},
      {"mis_rho_max": 0.0},
      {"mis_rho_min": 3.0, "mis_rho_max": 2.0},
    ):
      with self.assertRaises(ValueError):
        losses.parse_off_policy_config(bad)

  def test_apply_top_p_no_grad_mask_and_exact_gradients(self) -> None:
    logits = torch.tensor([[3.0, 2.0, -5.0, -6.0]], requires_grad=True)
    masked = losses.apply_top_p(logits, top_p=0.9, temperature=1.0)
    # Only masked_fill should be in the autograd graph (not sort/scatter).
    self.assertEqual(type(masked.grad_fn).__name__, "MaskedFillBackward0")
    self.assertTrue(torch.isfinite(masked[0, 0]))
    self.assertTrue(torch.isfinite(masked[0, 1]))
    self.assertEqual(masked[0, 2].item(), -float("inf"))
    self.assertEqual(masked[0, 3].item(), -float("inf"))

    lse = torch.logsumexp(masked, dim=-1)
    logp0 = masked[0, 0] - lse[0]
    logp0.backward()
    self.assertTrue(torch.isfinite(logits.grad).all())
    self.assertEqual(logits.grad[0, 2].item(), 0.0)
    self.assertEqual(logits.grad[0, 3].item(), 0.0)

  def test_importance_sampling_mis_masks_drifted_tokens(self) -> None:
    old_lp = torch.tensor([[-1.0, -1.0, -1.0]])
    # ratios: exp(-1.0)=0.368 (< 0.5), exp(0)=1.0 (in [0.5, 2.0]), exp(1.5)=4.48 (> 2.0)
    target_lp = torch.tensor([[-2.0, -1.0, 0.5]], requires_grad=True)
    weights = torch.ones_like(old_lp)
    adv = torch.tensor([[1.0, 2.0, 3.0]])
    loss = losses.importance_sampling_loss(target_lp, weights, old_lp, adv, {"mis_rho_min": 0.5, "mis_rho_max": 2.0})
    self.assertEqual(loss[0, 0].item(), 0.0)
    self.assertAlmostEqual(loss[0, 1].item(), -2.0, places=5)
    self.assertEqual(loss[0, 2].item(), 0.0)

  def test_ppo_mis_preserves_kl_regularization_on_drifted_tokens(self) -> None:
    old_lp = torch.tensor([[-1.0, -1.0]])
    # Token 0: ratio=1.0 (in-range); Token 1: ratio=exp(2.0)~7.39 (masked out by mis_rho_max=2.0)
    target_lp = torch.tensor([[-1.0, 1.0]], requires_grad=True)
    weights = torch.ones_like(old_lp)
    adv = torch.tensor([[1.0, 1.0]])
    kl_coeff = 0.1
    loss = losses.ppo_loss(target_lp, weights, old_lp, adv, {"clip_range": 0.2, "kl_coeff": kl_coeff, "mis_rho_max": 2.0})
    # Token 1 has surrogate masked to 0, but KL penalty = kl_coeff * ((e^2 - 1) - 2) MUST remain!
    expected_kl = (torch.exp(torch.tensor(2.0)) - 1.0) - 2.0
    self.assertAlmostEqual(loss[0, 1].item(), float(kl_coeff * expected_kl), places=5)
    loss.sum().backward()
    self.assertGreater(target_lp.grad[0, 1].item(), 0.0)


class TestTopKBoundsAndWorkerParity(unittest.TestCase):
  def test_validate_topk_token_ids_rejects_out_of_bounds(self) -> None:
    validate_topk_token_ids(torch.tensor([[0, 15]]), vocab_size=16)
    with self.assertRaises(ValueError):
      validate_topk_token_ids(torch.tensor([[-1, 2]]), vocab_size=16)
    with self.assertRaises(ValueError):
      validate_topk_token_ids(torch.tensor([[0, 16]]), vocab_size=16)

  def test_base_and_automodel_workers_reject_oob_topk_ids(self) -> None:
    model = _TinyLM(vocab_size=16, hidden_size=8)
    input_ids = torch.tensor([[1, 2, 3]])
    attn = torch.ones_like(input_ids)
    targets = torch.tensor([[2, 3, 4]])
    bad_topk = torch.tensor([[[0, 16], [1, 2], [3, 4]]])

    base_worker = BaseTrainerWorker()
    base_worker.device = torch.device("cpu")
    with self.assertRaises(ValueError):
      base_worker.compute_target_and_topk_logprobs(model, input_ids, attn, targets, topk_token_ids=bad_topk)

    auto_worker = automodel_worker.AutomodelTrainingWorker()
    auto_worker.device = torch.device("cpu")
    auto_worker.cp_size = 1
    with self.assertRaises(ValueError):
      auto_worker.compute_target_and_topk_logprobs(model, input_ids, attn, targets, topk_token_ids=bad_topk)

  def test_automodel_matches_base_worker_for_top_p_temp_softcap_and_topk(self) -> None:
    torch.manual_seed(0)
    model_a = _TinyLM(vocab_size=16, hidden_size=8, softcap=5.0)
    model_b = _TinyLM(vocab_size=16, hidden_size=8, softcap=5.0)
    model_b.load_state_dict(model_a.state_dict())

    input_ids = torch.tensor([[1, 2, 3, 4]])
    attn = torch.ones_like(input_ids)
    targets = torch.tensor([[2, 3, 4, 5]])
    topk_ids = torch.tensor([[[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11]]])

    base_worker = BaseTrainerWorker()
    base_worker.device = torch.device("cpu")
    auto_worker = automodel_worker.AutomodelTrainingWorker()
    auto_worker.device = torch.device("cpu")
    auto_worker.cp_size = 1

    base_t, base_k = base_worker.compute_target_and_topk_logprobs(
      model_a, input_ids, attn, targets, top_p=0.85, temperature=0.7, topk_token_ids=topk_ids
    )
    auto_t, auto_k = auto_worker.compute_target_and_topk_logprobs(
      model_b, input_ids, attn, targets, top_p=0.85, temperature=0.7, topk_token_ids=topk_ids
    )
    self.assertTrue(torch.allclose(base_t, auto_t, atol=1e-6))
    self.assertTrue(torch.allclose(base_k, auto_k, atol=1e-6))

    (base_t.nan_to_num(0.0).sum() + base_k.nan_to_num(0.0).sum()).backward()
    (auto_t.nan_to_num(0.0).sum() + auto_k.nan_to_num(0.0).sum()).backward()
    for p_a, p_b in zip(model_a.parameters(), model_b.parameters(), strict=True):
      self.assertTrue(torch.allclose(p_a.grad, p_b.grad, atol=1e-6))

  def test_automodel_dtensor_unsharding_and_forward_backward_integration(self) -> None:
    torch.manual_seed(1)
    model = _TinyLM(vocab_size=16, hidden_size=8)
    auto_worker = automodel_worker.AutomodelTrainingWorker()
    auto_worker.device = torch.device("cpu")
    auto_worker.cp_size = 1

    # Verify DTensor full_tensor() path on hidden states and lm_head weight.
    class _FakeDTensor:
      def __init__(self, tensor: torch.Tensor) -> None:
        self._t = tensor

      def full_tensor(self) -> torch.Tensor:
        return self._t

    hidden = torch.randn(1, 3, 8, requires_grad=True)
    targets = torch.tensor([[1, 2, 3]])
    topk_ids = torch.tensor([[[0, 1], [2, 3], [4, 5]]])
    with mock.patch.object(automodel_worker, "is_dtensor", side_effect=lambda x: isinstance(x, _FakeDTensor)):
      t_lp, k_lp = auto_worker.project_target_and_topk_logprobs(
        model, _FakeDTensor(hidden), targets, top_p=0.9, temperature=0.8, topk_token_ids=topk_ids
      )
    self.assertEqual(t_lp.shape, (1, 3))
    self.assertEqual(k_lp.shape, (1, 3, 2))

    # End-to-end forward_backward through BaseTrainerWorker with top_p + MIS.
    datum = Datum(
      model_input=[1, 2, 3, 4],
      loss_fn_inputs={
        "target_tokens": TensorData(data=[2, 3, 4, 5]),
        "weights": TensorData(data=[1.0, 1.0, 1.0, 1.0]),
        "logprobs": TensorData(data=[-2.5, -2.5, -2.5, -2.5]),
        "advantages": TensorData(data=[1.0, -1.0, 0.5, 0.5]),
      },
    )
    out = BaseTrainerWorker.forward_backward(
      auto_worker,
      model,
      [datum],
      loss_fn="importance_sampling",
      loss_config={"top_p": 0.9, "temperature": 0.8, "mis_rho_min": 0.2, "mis_rho_max": 5.0},
    )
    self.assertIn("metrics", out)
    self.assertEqual(len(out["loss_fn_outputs"]), 1)

  def test_automodel_cp_path_shards_and_unpermutes_topk(self) -> None:
    torch.manual_seed(2)
    model = _TinyLM(vocab_size=16, hidden_size=8)
    auto_worker = automodel_worker.AutomodelTrainingWorker()
    auto_worker.device = torch.device("cpu")
    auto_worker.cp_size = 2

    input_ids = torch.tensor([[1, 2, 3, 4]])
    targets = torch.tensor([[2, 3, 4, 5]])
    topk_ids = torch.tensor([[[0, 1], [2, 3], [4, 5], [6, 7]]])

    # Reference without CP.
    auto_worker.cp_size = 1
    ref_t, ref_k = auto_worker.compute_target_and_topk_logprobs(
      model, input_ids, torch.ones_like(input_ids), targets, top_p=0.9, temperature=0.8, topk_token_ids=topk_ids
    )

    # Simulate CP=2 contiguous (model_shard) path where GatherSequenceShards concatenates both ranks' outputs.
    auto_worker.cp_size = 2
    cp_mesh = SimpleNamespace(get_local_rank=lambda: 0, get_group=lambda: None)
    auto_worker.device_mesh = {"cp": cp_mesh}

    def fake_model_shard(mesh, _, batch):
      # Contiguous shard for rank 0: first 2 tokens.
      sharded = {
        "input_ids": batch["input_ids"][:, :2],
        "labels": batch["labels"][:, :2],
        "position_ids": torch.arange(2).unsqueeze(0),
      }
      return contextlib.nullcontext, sharded, SimpleNamespace(padded_seq_len=4)

    model._cp_shard_batch_aux_only = fake_model_shard

    def fake_gather(local: torch.Tensor, _group, _cp_size: int, _cp_rank: int) -> torch.Tensor:
      return torch.cat([local, local], dim=1)

    with mock.patch.object(automodel_worker.GatherSequenceShards, "apply", side_effect=fake_gather):
      cp_t, cp_k = auto_worker.compute_target_and_topk_logprobs(
        model, input_ids, torch.ones_like(input_ids), targets, top_p=0.9, temperature=0.8, topk_token_ids=topk_ids
      )
    self.assertEqual(cp_t.shape, (1, 4))
    self.assertEqual(cp_k.shape, (1, 4, 2))
    self.assertTrue(torch.allclose(cp_t[:, :2], ref_t[:, :2], atol=1e-6))
    self.assertTrue(torch.allclose(cp_k[:, :2], ref_k[:, :2], atol=1e-6))


if __name__ == "__main__":
  unittest.main()
