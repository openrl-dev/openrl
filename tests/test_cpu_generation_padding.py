"""Actual Transformers batches keep only each completion's tokens, not later padding."""

import unittest
from types import SimpleNamespace

import torch
from transformers import LlamaConfig, LlamaForCausalLM, LogitsProcessor, LogitsProcessorList

from training.trainer_worker import BaseTrainerWorker


class ScheduledTokens(LogitsProcessor):
  """Choose deterministic tokens through the public generation API, without fabricating outputs."""

  def __init__(self, rows, prompt_length):
    self.rows = rows
    self.prompt_length = prompt_length

  def __call__(self, input_ids, scores):
    step = input_ids.shape[-1] - self.prompt_length
    scores.fill_(-torch.inf)
    for index, row in enumerate(self.rows):
      scores[index, row[min(step, len(row) - 1)]] = 0
    return scores


class CpuBatchPaddingTest(unittest.TestCase):
  def generate(self, eos_token_id, rows, prompt=None):
    prompt = [3, 5] if prompt is None else prompt
    model = LlamaForCausalLM(
      LlamaConfig(
        vocab_size=8,
        hidden_size=8,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        max_position_embeddings=16,
        eos_token_id=eos_token_id,
        pad_token_id=1,
      )
    )
    original = model.generate
    raw = []

    def generate(*args, **kwargs):
      outputs = original(*args, **kwargs, logits_processor=LogitsProcessorList([ScheduledTokens(rows, len(prompt))]))
      raw.append(outputs.sequences.cpu().tolist())
      return outputs

    model.generate = generate
    worker = BaseTrainerWorker()
    worker.device = torch.device("cpu")
    worker.tokenizer = SimpleNamespace(pad_token_id=1, eos_token_id=eos_token_id)
    result = worker.generate(model, prompt, max_tokens=4, num_samples=len(rows), temperature=1.0, topk_sample_logprobs=2)
    return result["sequences"], raw[0]

  def assert_lengths(self, sequence, tokens):
    self.assertEqual(sequence["tokens"], tokens)
    self.assertEqual(len(sequence["logprobs"]), len(tokens))
    self.assertEqual(len(sequence["topk_logprobs"]), len(tokens))

  def test_scalar_eos_removes_only_post_completion_batch_padding(self):
    sequences, raw = self.generate(0, [[2, 0], [1, 3, 4, 5]])
    self.assertEqual(raw[0], [3, 5, 2, 0, 1, 1])
    self.assert_lengths(sequences[0], [2, 0])
    self.assert_lengths(sequences[1], [1, 3, 4, 5])  # token1 was genuinely generated here.

  def test_any_effective_list_eos_ends_its_own_sequence(self):
    sequences, raw = self.generate([0, 7], [[2, 7], [1, 3, 4, 5]])
    self.assertEqual(raw[0][-2:], [1, 1])
    self.assert_lengths(sequences[0], [2, 7])
    self.assert_lengths(sequences[1], [1, 3, 4, 5])

  def test_eos_at_the_limit_keeps_all_generated_tokens(self):
    sequences, _ = self.generate(0, [[2, 3, 4, 0], [1, 3, 4, 5]])
    self.assert_lengths(sequences[0], [2, 3, 4, 0])
    self.assert_lengths(sequences[1], [1, 3, 4, 5])

  def test_no_eos_keeps_zero_and_pad_id_as_ordinary_generated_tokens(self):
    sequences, _ = self.generate(None, [[2, 0, 1, 4], [1, 3, 4, 5]])
    self.assert_lengths(sequences[0], [2, 0, 1, 4])
    self.assert_lengths(sequences[1], [1, 3, 4, 5])

  def test_prompt_eos_does_not_truncate_the_completion(self):
    sequences, _ = self.generate(0, [[2, 0], [1, 3, 4, 5]], prompt=[0, 5])
    self.assert_lengths(sequences[0], [2, 0])
    self.assert_lengths(sequences[1], [1, 3, 4, 5])
