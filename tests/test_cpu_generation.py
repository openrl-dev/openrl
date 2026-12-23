"""Termination reasons from the local Transformers generation path, without downloaded weights."""

import unittest
from types import SimpleNamespace

import torch
from transformers import LlamaConfig, LlamaForCausalLM

from training.trainer_worker import BaseTrainerWorker


class CpuGenerationTest(unittest.TestCase):
  def generate(self, eos_token_id, max_tokens=3, config_eos_token_id=None):
    config = LlamaConfig(
      vocab_size=16,
      hidden_size=8,
      intermediate_size=16,
      num_hidden_layers=1,
      num_attention_heads=2,
      num_key_value_heads=2,
      max_position_embeddings=16,
      eos_token_id=config_eos_token_id,
      pad_token_id=1,
    )
    model = LlamaForCausalLM(config)
    model.generation_config.eos_token_id = eos_token_id
    # Equal logits make greedy decoding deterministically choose token0.
    with torch.no_grad():
      model.lm_head.weight.zero_()
    worker = BaseTrainerWorker()
    worker.device = torch.device("cpu")
    worker.tokenizer = SimpleNamespace(pad_token_id=1, eos_token_id=config_eos_token_id)
    return worker.generate(model, [3, 5], max_tokens, temperature=0.0, topk_sample_logprobs=2)["sequences"][0]

  def test_token_budget_reports_length(self):
    result = self.generate(15)
    self.assertEqual(result["tokens"], [0, 0, 0])
    self.assertEqual(result["stop_reason"], "length")
    self.assertEqual(len(result["logprobs"]), 3)
    self.assertEqual(len(result["topk_logprobs"]), 3)

  def test_no_eos_reports_length(self):
    self.assertEqual(self.generate(None)["stop_reason"], "length")

  def test_eos_before_budget_reports_stop(self):
    result = self.generate(0)
    self.assertEqual(result["tokens"], [0])
    self.assertEqual(result["stop_reason"], "stop")

  def test_eos_exactly_at_budget_reports_stop(self):
    self.assertEqual(self.generate(0, max_tokens=1)["stop_reason"], "stop")

  def test_eos_list_uses_generation_config(self):
    result = self.generate([0, 15], max_tokens=1, config_eos_token_id=14)
    self.assertEqual(result["tokens"], [0])
    self.assertEqual(result["stop_reason"], "stop")
