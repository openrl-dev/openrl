"""Chunked trainer logprobs must match the model's own output transformations."""

import unittest

import torch
from transformers import (
  Cohere2Config,
  Cohere2ForCausalLM,
  CohereConfig,
  CohereForCausalLM,
  Gemma2Config,
  Gemma2ForCausalLM,
  LlamaConfig,
  LlamaForCausalLM,
)

from training import losses
from training.trainer_worker import BaseTrainerWorker
from training.types import Datum


class ModelLogprobTransformsTest(unittest.TestCase):
  def model(self, kind):
    common = dict(
      vocab_size=32,
      hidden_size=16,
      intermediate_size=32,
      num_hidden_layers=1,
      num_attention_heads=2,
      num_key_value_heads=2,
      max_position_embeddings=32,
    )
    torch.manual_seed(0)
    if kind == "cohere":
      model = CohereForCausalLM(CohereConfig(**common))
    elif kind == "cohere-custom":
      model = CohereForCausalLM(CohereConfig(**common, logit_scale=0.5))
    elif kind == "cohere2":
      model = Cohere2ForCausalLM(Cohere2Config(**common, sliding_window=8))
    elif kind == "gemma2":
      model = Gemma2ForCausalLM(Gemma2Config(**common, head_dim=8, query_pre_attn_scalar=8, sliding_window=8, final_logit_softcapping=2.0))
    else:
      model = LlamaForCausalLM(LlamaConfig(**common))
    return model.eval()

  def inputs(self):
    ids = torch.tensor([[3, 5, 8], [7, 4, 2]])
    return ids, torch.ones_like(ids), torch.tensor([[5, 8, 2], [4, 2, 1]])

  def worker(self):
    worker = BaseTrainerWorker()
    worker.device = torch.device("cpu")
    worker.LOGPROB_CHUNK_TOKENS = 2  # Exercise multiple output-head chunks and checkpoint replay.
    return worker

  def test_target_logprobs_and_gradients_match_native_model(self):
    for kind in ["cohere", "cohere-custom", "cohere2", "llama", "gemma2"]:
      with self.subTest(model=kind):
        model = self.model(kind)
        ids, mask, targets = self.inputs()
        actual = self.worker().compute_target_logprobs(model, ids, mask, targets)
        expected = model(ids, attention_mask=mask).logits.float().log_softmax(-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        actual.sum().backward()
        actual_gradients = {name: param.grad.clone() for name, param in model.named_parameters() if param.grad is not None}
        model.zero_grad(set_to_none=True)
        expected.sum().backward()
        self.assertEqual(set(actual_gradients), {name for name, param in model.named_parameters() if param.grad is not None})
        for name, param in model.named_parameters():
          if name in actual_gradients:
            torch.testing.assert_close(actual_gradients[name], param.grad, rtol=2e-4, atol=1e-6)

  def test_topk_replay_and_gradients_match_native_model(self):
    for kind in ["cohere", "cohere-custom", "cohere2", "llama", "gemma2"]:
      with self.subTest(model=kind):
        model = self.model(kind)
        ids, mask, targets = self.inputs()
        topk_ids = torch.tensor([[[1, 2], [3, 4], [5, 6]], [[1, 3], [2, 4], [5, 7]]])
        actual, actual_topk = self.worker().compute_target_and_topk_logprobs(
          model, ids, mask, targets, top_p=0.8, temperature=0.7, topk_token_ids=topk_ids
        )
        logits = losses.apply_top_p(model(ids, attention_mask=mask).logits.float(), top_p=0.8, temperature=0.7)
        native = logits.log_softmax(-1)
        expected = native.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        expected_topk = native.gather(-1, topk_ids)
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(actual_topk, expected_topk, rtol=1e-5, atol=1e-6)
        with torch.no_grad():
          inference, inference_topk = self.worker().compute_target_and_topk_logprobs(
            model, ids, mask, targets, top_p=0.8, temperature=0.7, topk_token_ids=topk_ids
          )
        torch.testing.assert_close(inference, expected.detach(), rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(inference_topk, expected_topk.detach(), rtol=1e-5, atol=1e-6)
        (actual.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0).sum() + actual_topk.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0).sum()).backward()
        actual_gradients = {name: param.grad.clone() for name, param in model.named_parameters() if param.grad is not None}
        model.zero_grad(set_to_none=True)
        (expected.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0).sum() + expected_topk.nan_to_num(nan=0.0, posinf=0.0, neginf=0.0).sum()).backward()
        self.assertEqual(set(actual_gradients), {name for name, param in model.named_parameters() if param.grad is not None})
        for name, param in model.named_parameters():
          if name in actual_gradients:
            torch.testing.assert_close(actual_gradients[name], param.grad, rtol=2e-4, atol=1e-6)

  def test_forward_only_returns_native_cohere_logprobs_without_gradients(self):
    model = self.model("cohere")
    ids, mask, targets = self.inputs()
    datums = [
      Datum(model_input=row.tolist(), loss_fn_inputs={"target_tokens": {"data": target.tolist()}}) for row, target in zip(ids, targets, strict=True)
    ]
    result = self.worker().forward_backward(model, datums, "cross_entropy", forward_only=True)
    expected = model(ids, attention_mask=mask).logits.float().log_softmax(-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    for output, row in zip(result["loss_fn_outputs"], expected, strict=True):
      torch.testing.assert_close(torch.tensor(output["logprobs"]["data"]), row.detach(), rtol=1e-5, atol=1e-6)
    self.assertTrue(all(param.grad is None for param in model.parameters()))

  def test_training_loss_and_gradients_match_native_cohere(self):
    model = self.model("cohere")
    ids, mask, targets = self.inputs()
    datums = [
      Datum(model_input=row.tolist(), loss_fn_inputs={"target_tokens": {"data": target.tolist()}}) for row, target in zip(ids, targets, strict=True)
    ]
    result = self.worker().forward_backward(model, datums, "cross_entropy")
    actual_gradients = {name: param.grad.clone() for name, param in model.named_parameters() if param.grad is not None}
    model.zero_grad(set_to_none=True)
    expected = -model(ids, attention_mask=mask).logits.float().log_softmax(-1).gather(-1, targets.unsqueeze(-1)).sum()
    self.assertAlmostEqual(result["metrics"]["loss:sum"], expected.item(), places=5)
    expected.backward()
    self.assertEqual(set(actual_gradients), {name for name, param in model.named_parameters() if param.grad is not None})
    for name, param in model.named_parameters():
      if name in actual_gradients:
        torch.testing.assert_close(actual_gradients[name], param.grad, rtol=2e-4, atol=1e-6)
