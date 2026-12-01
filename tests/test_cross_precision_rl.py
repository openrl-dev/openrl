"""Unit tests for cross-precision RL off-policy correction toggles:
1. Top-p Replay (loss_fn_config['top_p'], loss_fn_config['temperature'])
2. Masked Importance Sampling (loss_fn_config['mis_rho_min'], loss_fn_config['mis_rho_max'])
3. Score Centering (loss_fn_config['score_centering'] + topk_sample_logprobs)
"""

import struct
import unittest
from types import SimpleNamespace

import torch

from server import proto_codec
from server.proto import tinker_public_pb2 as pb
from training import commands, losses
from training.trainer_worker import BaseTrainerWorker, Datum

VOCAB_SIZE = 6


class _TokenizerStub:
  pad_token_id = 0
  eos_token_id = 1


class _LinearLogitModel(torch.nn.Module):
  """Deterministic causal LM stub whose logits are a trainable parameter table."""

  def __init__(self, seq_len: int = 4, vocab_size: int = VOCAB_SIZE):
    super().__init__()
    torch.manual_seed(42)
    self.logit_table = torch.nn.Parameter(torch.randn(seq_len, vocab_size, dtype=torch.float32))

  def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, **kwargs):
    batch_size, seq_len = input_ids.shape
    logits = self.logit_table[:seq_len].unsqueeze(0).expand(batch_size, seq_len, -1).contiguous()
    return SimpleNamespace(logits=logits)


class TopPReplayTest(unittest.TestCase):
  def test_apply_top_p_truncates_tail_and_renormalizes_nucleus(self) -> None:
    # Probabilities before truncation: [0.6, 0.3, 0.07, 0.03]
    probs = torch.tensor([[0.60, 0.30, 0.07, 0.03]], dtype=torch.float32)
    logits = probs.log().requires_grad_(True)

    # With top_p=0.90, tokens 0 and 1 have cumulative mass 0.90, so tokens 2 and 3 are masked to -inf.
    truncated = losses.apply_top_p(logits, top_p=0.90)
    log_probs = torch.nn.functional.log_softmax(truncated, dim=-1)

    self.assertTrue(torch.isfinite(log_probs[0, 0]))
    self.assertTrue(torch.isfinite(log_probs[0, 1]))
    self.assertEqual(log_probs[0, 2].item(), -float("inf"))
    self.assertEqual(log_probs[0, 3].item(), -float("inf"))

    # Inside the nucleus, probabilities renormalize to [0.6 / 0.9, 0.3 / 0.9] = [2/3, 1/3].
    torch.testing.assert_close(log_probs[0, :2].exp(), torch.tensor([2.0 / 3.0, 1.0 / 3.0]), atol=1e-5, rtol=1e-5)

    # Backward through a kept token only touches logits inside the nucleus.
    (-log_probs[0, 0]).backward()
    assert logits.grad is not None
    self.assertAlmostEqual(logits.grad[0, 2].item(), 0.0)
    self.assertAlmostEqual(logits.grad[0, 3].item(), 0.0)
    self.assertAlmostEqual((logits.grad[0, 0] + logits.grad[0, 1]).item(), 0.0, places=6)

  def test_apply_top_p_keeps_at_least_top_one_token(self) -> None:
    logits = torch.tensor([[3.0, 1.0, -1.0]], dtype=torch.float32)
    # Even when top_p is smaller than the top-1 token's probability, the argmax token is kept.
    truncated = losses.apply_top_p(logits, top_p=0.01)
    log_probs = torch.nn.functional.log_softmax(truncated, dim=-1)
    self.assertAlmostEqual(log_probs[0, 0].item(), 0.0, places=6)
    self.assertEqual(log_probs[0, 1].item(), -float("inf"))
    self.assertEqual(log_probs[0, 2].item(), -float("inf"))

  def test_invalid_top_p_or_temperature_is_rejected(self) -> None:
    logits = torch.zeros(1, 4)
    for bad_top_p in (0.0, -0.5, 1.05):
      with self.subTest(top_p=bad_top_p), self.assertRaisesRegex(ValueError, "top_p"):
        losses.apply_top_p(logits, top_p=bad_top_p)
    for bad_temp in (0.0, -1.0):
      with self.subTest(temperature=bad_temp), self.assertRaisesRegex(ValueError, "temperature"):
        losses.apply_top_p(logits, top_p=0.9, temperature=bad_temp)


class MaskedImportanceSamplingTest(unittest.TestCase):
  def test_mis_zeros_loss_and_gradient_outside_bounds(self) -> None:
    # Three tokens with ratios [0.4, 1.0, 2.5]:
    # Token 0 (0.4 < 0.5) and Token 2 (2.5 > 2.0) should be rejected with zero gradient;
    # Token 1 (1.0 in [0.5, 2.0]) should keep its exact importance-sampling gradient.
    old_logprobs = torch.tensor([[-1.0, -1.0, -1.0]], dtype=torch.float32)
    target_ratios = torch.tensor([[0.4, 1.0, 2.5]], dtype=torch.float32)
    target_logprobs = (old_logprobs + target_ratios.log()).detach().requires_grad_(True)
    weights = torch.ones_like(old_logprobs)
    advantages = torch.tensor([[1.5, 2.0, -1.0]], dtype=torch.float32)

    loss_config = {"mis_rho_min": 0.5, "mis_rho_max": 2.0}
    elementwise = losses.importance_sampling_loss(
      target_logprobs,
      weights,
      old_logprobs,
      advantages,
      loss_config=loss_config,
    )
    self.assertAlmostEqual(elementwise[0, 0].item(), 0.0, places=6)
    self.assertAlmostEqual(elementwise[0, 1].item(), -2.0, places=6)
    self.assertAlmostEqual(elementwise[0, 2].item(), 0.0, places=6)

    elementwise.sum().backward()
    assert target_logprobs.grad is not None
    torch.testing.assert_close(target_logprobs.grad, torch.tensor([[0.0, -2.0, 0.0]]))

  def test_mis_composes_with_ppo_loss(self) -> None:
    old_logprobs = torch.tensor([[-1.0, -1.0]], dtype=torch.float32)
    target_ratios = torch.tensor([[0.9, 3.0]], dtype=torch.float32)
    target_logprobs = (old_logprobs + target_ratios.log()).detach().requires_grad_(True)
    weights = torch.ones_like(old_logprobs)
    advantages = torch.tensor([[1.0, 1.0]], dtype=torch.float32)

    # Without MIS, PPO clamps token 1's objective to (1 + 0.2) * 1.0 = 1.2 (non-zero loss).
    # With MIS (mis_rho_max=2.0), token 1 is masked to 0.0.
    elementwise = losses.ppo_loss(
      target_logprobs,
      weights,
      old_logprobs,
      advantages,
      loss_config={"clip_range": 0.2, "mis_rho_min": 0.5, "mis_rho_max": 2.0},
    )
    self.assertAlmostEqual(elementwise[0, 0].item(), -0.9, places=5)
    self.assertAlmostEqual(elementwise[0, 1].item(), 0.0, places=6)

  def test_invalid_mis_bounds_are_rejected(self) -> None:
    with self.assertRaisesRegex(ValueError, "mis_rho_min.*<=.*mis_rho_max"):
      losses.parse_off_policy_config({"mis_rho_min": 2.0, "mis_rho_max": 0.5})
    with self.assertRaisesRegex(ValueError, "mis_rho_min"):
      losses.parse_off_policy_config({"mis_rho_min": -0.1})
    with self.assertRaisesRegex(ValueError, "mis_rho_max"):
      losses.parse_off_policy_config({"mis_rho_max": 0.0})


def _expected_grad_under_sampler(
  trainer_logits: torch.Tensor,
  sampler_logprobs: torch.Tensor,
  loss_config: dict | None,
  topk: int,
) -> torch.Tensor:
  """``E_{y ~ q}[grad_logits loss(y)]`` with a constant advantage of 1 at one position.

  A drift-free estimator has zero expectation here: a constant advantage carries no
  information about which token is better, so it must not move the policy.
  """
  vocab = trainer_logits.shape[-1]
  q = sampler_logprobs.exp()
  # The sampler reports its K most likely tokens, as vLLM does.
  topk_ids = torch.argsort(sampler_logprobs, dim=-1, descending=True)[..., :topk]
  sampler_topk_lp = sampler_logprobs.gather(-1, topk_ids)
  total = torch.zeros_like(trainer_logits)
  for y in range(vocab):
    logits = trainer_logits.clone().detach().requires_grad_(True)
    log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
    target_lp = log_probs[..., y]
    loss = losses.importance_sampling_loss(
      target_lp,
      torch.ones_like(target_lp),
      sampler_logprobs[..., y],
      torch.ones_like(target_lp),
      loss_config=loss_config,
      trainer_topk_logprobs=log_probs.gather(-1, topk_ids),
      sampler_topk_logprobs=sampler_topk_lp,
    )
    loss.sum().backward()
    assert logits.grad is not None
    total += q[..., y].unsqueeze(-1) * logits.grad
  return total


class SamplerLogprobsModeTest(unittest.TestCase):
  def test_logprobs_mode_and_cap_come_from_env(self) -> None:
    from unittest import mock

    from server.vllm_options import logprobs_engine_kwargs

    with mock.patch.dict("os.environ", {}, clear=True):
      self.assertEqual(logprobs_engine_kwargs(), {})
    with mock.patch.dict("os.environ", {"VLLM_LOGPROBS_MODE": "processed_logprobs", "VLLM_MAX_LOGPROBS": "64"}, clear=True):
      self.assertEqual(logprobs_engine_kwargs(), {"logprobs_mode": "processed_logprobs", "max_logprobs": 64})
    bad_env = mock.patch.dict("os.environ", {"VLLM_LOGPROBS_MODE": "processed_logits"}, clear=True)
    with bad_env, self.assertRaisesRegex(ValueError, "VLLM_LOGPROBS_MODE"):
      logprobs_engine_kwargs()


class ScoreCenteringTest(unittest.TestCase):
  VOCAB = 8

  def setUp(self) -> None:
    torch.manual_seed(7)
    self.trainer_logits = torch.randn(1, 1, self.VOCAB) * 2.0
    # Sampler differs strongly, so some ratios fall outside a [0.5, 2] MIS window.
    self.sampler_lp = torch.nn.functional.log_softmax(self.trainer_logits + torch.randn(1, 1, self.VOCAB) * 1.0, dim=-1)
    ratios = (torch.nn.functional.log_softmax(self.trainer_logits, -1) - self.sampler_lp).exp()
    self.assertTrue(((ratios < 0.5) | (ratios > 2.0)).any(), "fixture must exercise MIS masking")

  def assertZero(self, grad: torch.Tensor) -> None:
    torch.testing.assert_close(grad, torch.zeros_like(grad), atol=1e-6, rtol=0)

  def test_importance_sampling_alone_is_drift_free(self) -> None:
    self.assertZero(_expected_grad_under_sampler(self.trainer_logits, self.sampler_lp, None, self.VOCAB))

  def test_mis_alone_reintroduces_drift(self) -> None:
    grad = _expected_grad_under_sampler(self.trainer_logits, self.sampler_lp, {"mis_rho_min": 0.5, "mis_rho_max": 2.0}, self.VOCAB)
    self.assertGreater(grad.abs().max().item(), 1e-3)

  def test_score_centering_removes_mis_drift_with_full_topk(self) -> None:
    cfg = {"mis_rho_min": 0.5, "mis_rho_max": 2.0, "score_centering": 1}
    self.assertZero(_expected_grad_under_sampler(self.trainer_logits, self.sampler_lp, cfg, self.VOCAB))

  def test_score_centering_removes_mis_drift_with_partial_topk_and_proportional_tail(self) -> None:
    # The tail estimate assumes q(v) proportional to p(v) outside the top-K; build that case exactly.
    k = 3
    p_lp = torch.nn.functional.log_softmax(self.trainer_logits, -1)
    order = torch.argsort(self.sampler_lp, dim=-1, descending=True)
    head, tail = order[..., :k], order[..., k:]
    q = torch.zeros_like(p_lp)
    head_q = torch.tensor([[[0.50, 0.25, 0.15]]])  # each tail token gets <= 0.10, so these stay the top-3
    q.scatter_(-1, head, head_q)
    p_tail = p_lp.exp().gather(-1, tail)
    q.scatter_(-1, tail, p_tail / p_tail.sum(-1, keepdim=True) * (1 - head_q.sum()))
    cfg = {"mis_rho_min": 0.5, "mis_rho_max": 2.0, "score_centering": 1}
    for rho_bounds in ({"mis_rho_min": 0.5, "mis_rho_max": 2.0}, {"mis_rho_min": 0.9, "mis_rho_max": 1.1}):
      with self.subTest(**rho_bounds):
        self.assertZero(_expected_grad_under_sampler(self.trainer_logits, q.log(), {**cfg, **rho_bounds}, k))

  def test_score_centering_is_a_no_op_without_mis(self) -> None:
    # Importance weighting is already drift-free, so the center must vanish rather than add bias.
    cfg = {"score_centering": 1}
    self.assertZero(_expected_grad_under_sampler(self.trainer_logits, self.sampler_lp, cfg, self.VOCAB))

  def test_score_centering_leaves_forward_value_unchanged(self) -> None:
    log_probs = torch.nn.functional.log_softmax(self.trainer_logits, -1)
    ids = torch.arange(self.VOCAB).view(1, 1, -1)
    common = dict(
      target_logprobs=log_probs[..., 2],
      weights=torch.ones(1, 1),
      old_logprobs=self.sampler_lp[..., 2],
      advantages=torch.full((1, 1), 0.7),
    )
    mis = {"mis_rho_min": 0.5, "mis_rho_max": 2.0}
    base = losses.importance_sampling_loss(**common, loss_config=mis)
    centered = losses.importance_sampling_loss(
      **common, loss_config={**mis, "score_centering": 1}, trainer_topk_logprobs=log_probs.gather(-1, ids), sampler_topk_logprobs=self.sampler_lp
    )
    torch.testing.assert_close(base, centered)

  def test_score_centering_handles_sentinel_and_top_p_minus_inf_without_nan(self) -> None:
    logits = torch.tensor([[[2.0, 1.0, -5.0, -6.0]]], dtype=torch.float32, requires_grad=True)
    masked_logits = losses.apply_top_p(logits, top_p=0.95)
    log_probs = torch.nn.functional.log_softmax(masked_logits, dim=-1)

    target_lp = log_probs[:, :, 0]
    old_lp = torch.tensor([[-0.3]], dtype=torch.float32)
    weights = torch.ones((1, 1), dtype=torch.float32)
    advantages = torch.tensor([[1.0]], dtype=torch.float32)

    # Include token 2 (masked to -inf by top_p) and token 0 (sentinel -99999.0 in sampler_topk_lp)
    topk_ids = torch.tensor([[[0, 2, 0]]], dtype=torch.long)
    trainer_topk_lp = log_probs.gather(-1, topk_ids)
    sampler_topk_lp = torch.tensor([[[-0.3, -4.0, -99999.0]]], dtype=torch.float32)

    loss = losses.importance_sampling_loss(
      target_lp,
      weights,
      old_lp,
      advantages,
      loss_config={"score_centering": "true"},
      trainer_topk_logprobs=trainer_topk_lp,
      sampler_topk_logprobs=sampler_topk_lp,
    )
    self.assertTrue(torch.isfinite(loss).all())
    loss.sum().backward()
    assert logits.grad is not None
    self.assertTrue(torch.isfinite(logits.grad).all())

  def test_missing_topk_inputs_raises_clear_error(self) -> None:
    worker = BaseTrainerWorker()
    worker.device = torch.device("cpu")
    worker.tokenizer = _TokenizerStub()
    model = _LinearLogitModel(seq_len=3)
    datum = Datum(
      model_input=[1, 2, 3],
      loss_fn_inputs={
        "target_tokens": [2, 3, 4],
        "weights": [0.0, 1.0, 1.0],
        "logprobs": [0.0, -0.5, -0.5],
        "advantages": [0.0, 1.0, -1.0],
      },
    )
    with self.assertRaisesRegex(ValueError, "topk_token_ids"):
      worker.forward_backward(model, [datum], "importance_sampling", loss_config={"score_centering": 1})


class TrainerEndToEndTogglesTest(unittest.TestCase):
  def test_forward_backward_combines_all_three_toggles_and_aligns_completion_topk(self) -> None:
    worker = BaseTrainerWorker()
    worker.device = torch.device("cpu")
    worker.tokenizer = _TokenizerStub()
    model = _LinearLogitModel(seq_len=4)

    # Datum 0 supplies completion-only top-K (2 rows for a 3-token sequence where position 0 has weight=0).
    # Datum 1 supplies full-length top-K (4 rows for a 4-token sequence).
    datums = [
      Datum(
        model_input=[1, 2, 3],
        loss_fn_inputs={
          "target_tokens": [2, 3, 4],
          "weights": [0.0, 1.0, 1.0],
          "logprobs": [0.0, -1.2, -1.5],
          "advantages": [0.0, 1.0, -0.5],
          "topk_token_ids": {"data": [0, 1, 2, 3], "shape": [2, 2]},
          "topk_logprobs": {"data": [-0.5, -1.2, -0.6, -1.1], "shape": [2, 2]},
        },
      ),
      Datum(
        model_input=[1, 2, 3, 4],
        loss_fn_inputs={
          "target_tokens": [2, 3, 4, 5],
          "weights": [0.0, 1.0, 1.0, 1.0],
          "logprobs": [0.0, -1.1, -1.3, -1.4],
          "advantages": [0.0, 0.8, 0.4, -0.6],
          "topk_token_ids": [[0, 1], [1, 2], [2, 3], [3, 4]],
          "topk_logprobs": [[-99999.0, -99999.0], [-0.4, -1.0], [-0.5, -1.1], [-0.6, -1.2]],
        },
      ),
    ]

    cases = [
      ("importance_sampling", {"top_p": 0.95, "temperature": 1.0, "mis_rho_min": 0.1, "mis_rho_max": 5.0, "score_centering": 1.0}),
      ("reinforce", {"top_p": 0.95, "temperature": 1.0, "score_centering": 1.0}),
      ("ppo", {"top_p": 0.95, "temperature": 1.0, "mis_rho_min": 0.1, "mis_rho_max": 5.0}),
    ]
    for loss_fn, loss_config in cases:
      model.zero_grad()
      result = worker.forward_backward(model, datums, loss_fn, loss_config=loss_config)
      self.assertIn("loss:mean", result["metrics"])
      self.assertIn("loss:sum", result["metrics"])
      self.assertEqual(len(result["loss_fn_outputs"]), 2)
      self.assertEqual(result["loss_fn_outputs"][0]["logprobs"]["shape"], [3])
      self.assertEqual(result["loss_fn_outputs"][1]["logprobs"]["shape"], [4])
      assert model.logit_table.grad is not None
      self.assertTrue(torch.isfinite(model.logit_table.grad).all())
      self.assertGreater(model.logit_table.grad.abs().sum().item(), 0.0)


class TopkWireCodecTest(unittest.TestCase):
  def test_encode_sample_response_packs_topk_sampled_logprobs_with_sentinel_padding(self) -> None:
    raw = {
      "sequences": [
        {
          "tokens": [10, 20],
          "logprobs": [-0.25, -0.5],
          "stop_reason": "stop",
          "topk_logprobs": [
            [(10, -0.25), (11, -1.5), (12, -2.5)],
            [(20, -0.5)],  # shorter row: padded to k=3 with (0, -99999.0)
          ],
          "topk_k": 3,
        }
      ]
    }
    encoded = proto_codec.encode_sample_response(raw)
    msg = pb.SampleResponse()
    msg.ParseFromString(encoded)
    self.assertEqual(len(msg.sequences), 1)
    topk = msg.sequences[0].topk_sampled_logprobs
    self.assertEqual(topk.length, 2)
    self.assertEqual(topk.k, 3)

    token_ids = list(struct.unpack("<6i", topk.token_ids))
    logprobs = list(struct.unpack("<6f", topk.logprobs))
    self.assertEqual(token_ids, [10, 11, 12, 20, 0, 0])
    self.assertAlmostEqual(logprobs[0], -0.25, places=5)
    self.assertAlmostEqual(logprobs[3], -0.5, places=5)
    self.assertAlmostEqual(logprobs[4], -99999.0, places=1)
    self.assertAlmostEqual(logprobs[5], -99999.0, places=1)

  def test_sample_command_carries_topk_and_top_p(self) -> None:
    cmd = commands.Sample(
      request_id="req-1",
      model_id="m",
      prompt_tokens=[1, 2],
      max_tokens=8,
      temperature=0.8,
      top_p=0.95,
      top_k=50,
      topk_sample_logprobs=20,
    )
    restored = commands.parse_command(commands.wire(cmd))
    self.assertEqual(restored, cmd)


class ReinforceScoreCenteringTest(unittest.TestCase):
  def test_reinforce_score_centering_removes_drift_with_full_topk(self) -> None:
    """E_{y~q}[grad_z L_reinforce_SC(y)] == 0 to machine precision for constant advantage."""
    torch.manual_seed(11)
    vocab = 10
    z_train = torch.randn(vocab, dtype=torch.float64, requires_grad=True)
    z_samp = z_train.detach() + 0.8 * torch.randn(vocab, dtype=torch.float64)
    q_lp = torch.log_softmax(z_samp, dim=-1)
    q_probs = torch.exp(q_lp)

    expected_grad = torch.zeros(vocab, dtype=torch.float64)
    for y in range(vocab):
      z = z_train.detach().clone().requires_grad_(True)
      p_lp = torch.log_softmax(z, dim=-1)
      loss = losses.reinforce_loss(
        target_logprobs=p_lp[y : y + 1],
        weights=torch.ones(1, dtype=torch.float64),
        advantages=torch.ones(1, dtype=torch.float64),
        loss_config={"score_centering": 1},
        trainer_topk_logprobs=p_lp.unsqueeze(0),
        sampler_topk_logprobs=q_lp.unsqueeze(0),
      )
      loss.backward()
      assert z.grad is not None
      expected_grad += q_probs[y] * z.grad
    torch.testing.assert_close(expected_grad, torch.zeros_like(expected_grad), atol=1e-6, rtol=1e-6)

  def test_reinforce_score_centering_on_policy_is_zero_and_rejects_mis(self) -> None:
    lp = torch.log_softmax(torch.tensor([[1.0, 0.2, -0.5, -1.3]]), dim=-1)
    sc = losses.compute_score_center(lp, lp, weighted=False)
    torch.testing.assert_close(sc, torch.zeros_like(sc), atol=1e-6, rtol=1e-6)

    with self.assertRaises(ValueError):
      losses.reinforce_loss(
        target_logprobs=torch.tensor([-0.5]),
        weights=torch.ones(1),
        advantages=torch.ones(1),
        loss_config={"mis_rho_max": 5.0},
      )

  def test_ppo_rejects_score_centering(self) -> None:
    with self.assertRaisesRegex(ValueError, "not supported with loss_fn='ppo'"):
      losses.ppo_loss(
        target_logprobs=torch.tensor([-0.5]),
        weights=torch.ones(1),
        old_logprobs=torch.tensor([-0.5]),
        advantages=torch.ones(1),
        loss_config={"score_centering": 1},
      )


if __name__ == "__main__":
  unittest.main()
