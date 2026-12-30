import unittest
from unittest.mock import patch

import torch
from peft import LoraConfig, get_peft_model
from transformers import Gemma4Config, Gemma4ForConditionalGeneration, Qwen3Config, Qwen3ForCausalLM

from training.trainer_worker import BaseTrainerWorker

VOCAB = 96
TINY = dict(vocab_size=VOCAB, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1, head_dim=16)
# Small enough that tanh is far from linear on these logits, so a missing softcap changes the result.
SOFTCAP = 0.25


def qwen3() -> torch.nn.Module:
  torch.manual_seed(0)
  return Qwen3ForCausalLM(Qwen3Config(**TINY)).eval()


def gemma4() -> torch.nn.Module:
  torch.manual_seed(0)
  text = dict(TINY, final_logit_softcapping=SOFTCAP, vocab_size_per_layer_input=VOCAB, hidden_size_per_layer_input=8)
  return Gemma4ForConditionalGeneration(Gemma4Config(text_config=text, vision_config=None, audio_config=None)).eval()


def with_lora(model: torch.nn.Module) -> torch.nn.Module:
  peft_model = get_peft_model(model, LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj"]))
  # LoRA B starts at zero; perturb it so the adapter changes the logits and gets nonzero gradients.
  with torch.no_grad():
    for name, param in peft_model.named_parameters():
      if "lora_B" in name:
        param.normal_(std=0.5)
  return peft_model


def batch():
  torch.manual_seed(1)
  input_ids = torch.randint(0, VOCAB, (2, 9))
  attention_mask = torch.ones_like(input_ids)
  attention_mask[1, 6:] = 0
  target_token_ids = torch.randint(0, VOCAB, (2, 7))
  return input_ids, attention_mask, target_token_ids


def full_logits_logprobs(model, input_ids, attention_mask, target_token_ids) -> torch.Tensor:
  logits = model(input_ids, attention_mask=attention_mask, use_cache=False, return_dict=True).logits[:, : target_token_ids.shape[1], :]
  return torch.log_softmax(logits, dim=-1).gather(dim=-1, index=target_token_ids.unsqueeze(-1)).squeeze(-1)


def logprobs_and_grads(fn, model, *inputs):
  model.zero_grad(set_to_none=True)
  logprobs = fn(model, *inputs)
  weights = torch.linspace(0.5, 1.5, logprobs.numel()).reshape(logprobs.shape)
  (logprobs * weights).sum().backward()
  grads = {name: param.grad.clone() for name, param in model.named_parameters() if param.grad is not None}
  return logprobs.detach(), grads


def record_head_rows(model) -> list[int]:
  """Record the number of rows in each call to the model's output head."""
  rows = []
  model.get_output_embeddings().register_forward_hook(lambda _module, args, _output: rows.append(args[0].shape[0]))
  return rows


def chunk_size(rows: int):
  return patch.object(BaseTrainerWorker, "LOGPROB_CHUNK_TOKENS", rows)


class TestChunkedTargetLogprobs(unittest.TestCase):
  def test_matches_full_logits_path(self) -> None:
    models = {
      "qwen3": qwen3,
      "gemma4": gemma4,
      "qwen3+lora": lambda: with_lora(qwen3()),
      "gemma4+lora": lambda: with_lora(gemma4()),
    }
    # 2 x 7 = 14 rows: 1 gives one row per chunk; 6 gives chunks of 6, 6, 2; 1024 is one chunk.
    for name, build in models.items():
      for rows in (1, 6, 1024):
        with self.subTest(model=name, rows=rows):
          model = build()
          expected, expected_grads = logprobs_and_grads(full_logits_logprobs, model, *batch())
          with chunk_size(rows):
            actual, actual_grads = logprobs_and_grads(BaseTrainerWorker().compute_target_logprobs, model, *batch())
          torch.testing.assert_close(actual, expected)
          self.assertTrue(expected_grads)
          self.assertEqual(actual_grads.keys(), expected_grads.keys())
          # Chunking changes the fp32 summation order, so gradients agree to rounding
          # relative to each tensor's scale, not bit for bit.
          for param, grad in expected_grads.items():
            torch.testing.assert_close(actual_grads[param], grad, rtol=0, atol=1e-4 * grad.abs().max().item(), msg=param)

  def test_output_head_runs_per_chunk(self) -> None:
    # The first head call is the model's own, on the last position of each of the 2 rows.
    for name, build, rows, expected in [("qwen3", qwen3, 1, [2] + [1] * 14), ("gemma4+lora", lambda: with_lora(gemma4()), 6, [2, 6, 6, 2])]:
      with self.subTest(model=name, rows=rows):
        model = build()
        head_rows = record_head_rows(model)
        with chunk_size(rows):
          BaseTrainerWorker().compute_target_logprobs(model, *batch())
        self.assertEqual(head_rows, expected)

  def test_bf16_lm_head_and_softcap_match_fp32_head_reference(self) -> None:
    """BF16 trainers must avoid BF16 logit/softcap truncation and match Automodel's chunk helper."""
    from training.automodel_worker import chunk_target_and_topk_logprob, chunk_target_logprob
    from training.trainer_worker import chunk_target_and_topk_logprobs, chunk_target_logprobs

    torch.manual_seed(42)
    vocab, dim, rows = 512, 64, 32
    head = torch.nn.Linear(dim, vocab, bias=False, dtype=torch.bfloat16)
    with torch.no_grad():
      # Realistic large logits (~[-60, 60]) where BF16 output/softcap truncation used to cause >0.14 nat drift.
      head.weight.normal_(std=6.0 / (dim**0.5))
    base_hidden = torch.randn(rows, dim, dtype=torch.bfloat16) * 2.0
    targets = torch.randint(0, vocab, (rows,))
    topk_ids = torch.randint(0, vocab, (rows, 8))

    for softcap in (None, 30.0):
      with self.subTest(softcap=softcap):
        h_ref = base_hidden.clone().requires_grad_(True)
        logits_ref = torch.nn.functional.linear(h_ref.float(), head.weight.float())
        if softcap is not None:
          logits_ref = torch.tanh(logits_ref / softcap) * softcap
        lse_ref = torch.logsumexp(logits_ref, dim=-1)
        expected_lp = logits_ref.gather(-1, targets.unsqueeze(-1)).squeeze(-1) - lse_ref
        expected_topk = logits_ref.gather(-1, topk_ids) - lse_ref.unsqueeze(-1)
        expected_lp.sum().backward()
        expected_grad = h_ref.grad.detach()

        h_tr = base_hidden.clone().requires_grad_(True)
        actual_lp = chunk_target_logprobs(head, softcap, h_tr, targets)
        actual_lp.sum().backward()
        torch.testing.assert_close(actual_lp.detach(), expected_lp.detach(), rtol=0, atol=1e-5)
        torch.testing.assert_close(h_tr.grad.detach().float(), expected_grad.float(), rtol=0, atol=1e-3)

        actual_lp2, actual_topk = chunk_target_and_topk_logprobs(head, softcap, base_hidden.clone(), targets, 1.0, 1.0, topk_ids)
        torch.testing.assert_close(actual_lp2, expected_lp.detach(), rtol=0, atol=1e-5)
        torch.testing.assert_close(actual_topk, expected_topk.detach(), rtol=0, atol=1e-5)

        am_lp = chunk_target_logprob(base_hidden.clone(), head.weight, targets, softcap)
        am_lp2, am_topk = chunk_target_and_topk_logprob(base_hidden.clone(), head.weight, targets, softcap, 1.0, 1.0, topk_ids)
        torch.testing.assert_close(am_lp, expected_lp.detach(), rtol=0, atol=1e-5)
        torch.testing.assert_close(am_lp2, expected_lp.detach(), rtol=0, atol=1e-5)
        torch.testing.assert_close(am_topk, expected_topk.detach(), rtol=0, atol=1e-5)

  def test_bf16_peft_lora_lm_head_avoids_base_truncation(self) -> None:
    """PEFT-wrapped untied lm_head (train_unembed=True) must also project base logits in FP32."""
    from training.trainer_worker import chunk_target_logprobs

    torch.manual_seed(7)
    cfg = Qwen3Config(**TINY, tie_word_embeddings=False)
    base = Qwen3ForCausalLM(cfg).to(torch.bfloat16).eval()
    with torch.no_grad():
      base.lm_head.weight.mul_(12.0)
    peft_model = get_peft_model(base, LoraConfig(r=4, lora_alpha=8, target_modules=["lm_head"])).eval()
    with torch.no_grad():
      for name, param in peft_model.named_parameters():
        if "lora_B" in name:
          param.normal_(std=0.2)

    head = peft_model.get_output_embeddings()
    hidden = torch.randn(16, TINY["hidden_size"], dtype=torch.bfloat16) * 2.0
    targets = torch.randint(0, VOCAB, (16,))

    base_logits = torch.nn.functional.linear(hidden.float(), head.base_layer.weight.float())
    lora_delta = head.lora_B["default"](head.lora_A["default"](hidden.float())).float() * head.scaling["default"]
    ref_logits = base_logits + lora_delta
    expected = ref_logits.gather(-1, targets.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(ref_logits, dim=-1)

    actual = chunk_target_logprobs(head, None, hidden, targets)
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-5)

  def test_offloaded_or_hf_hook_lm_head_delegates_to_module_forward(self) -> None:
    """Accelerate offloaded (meta weight) or _hf_hook-wrapped heads must route through head(hidden).float()."""
    from training.trainer_worker import project_lm_head_fp32

    hidden = torch.randn(4, 8, dtype=torch.bfloat16)

    # Case 1: Accelerate disk/CPU offload leaves weight on meta device with forward wrapped (no PyTorch hooks).
    meta_head = torch.nn.Linear(8, 16, bias=False, device="meta")
    real_weight = torch.randn(16, 8, dtype=torch.bfloat16)
    called_meta = False

    def fake_offload_forward(x: torch.Tensor) -> torch.Tensor:
      nonlocal called_meta
      called_meta = True
      return torch.nn.functional.linear(x, real_weight)

    meta_head.forward = fake_offload_forward  # type: ignore[method-assign]
    out_meta = project_lm_head_fp32(meta_head, hidden)
    self.assertTrue(called_meta)
    self.assertEqual(out_meta.dtype, torch.float32)
    torch.testing.assert_close(out_meta, torch.nn.functional.linear(hidden, real_weight).float(), rtol=0, atol=0)

    # Case 2: Accelerate AlignDevicesHook attaches _hf_hook without registering PyTorch hook dicts.
    hooked_head = torch.nn.Linear(8, 16, bias=False, dtype=torch.bfloat16)
    hooked_head._hf_hook = object()  # type: ignore[attr-defined]
    called_hook = False
    orig_forward = hooked_head.forward

    def fake_hook_forward(x: torch.Tensor) -> torch.Tensor:
      nonlocal called_hook
      called_hook = True
      return orig_forward(x)

    hooked_head.forward = fake_hook_forward  # type: ignore[method-assign]
    out_hook = project_lm_head_fp32(hooked_head, hidden)
    self.assertTrue(called_hook)
    self.assertEqual(out_hook.dtype, torch.float32)

  def test_bf16_lm_head_projection_devices_and_grad_modes(self) -> None:
    """Exercise project_lm_head_fp32 forward/backward across CPU and CUDA (when available), with trainable/frozen weights and bias."""
    from training.trainer_worker import project_lm_head_fp32

    devices = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)
    for device_name in devices:
      device = torch.device(device_name)
      for trainable_weight, use_bias in ((True, False), (False, False), (True, True)):
        with self.subTest(device=device_name, trainable_weight=trainable_weight, use_bias=use_bias):
          torch.manual_seed(123)
          head = torch.nn.Linear(32, 128, bias=use_bias, dtype=torch.bfloat16, device=device)
          with torch.no_grad():
            head.weight.normal_(std=4.0 / (32**0.5))
            if use_bias:
              head.bias.normal_(std=0.5)
          head.weight.requires_grad_(trainable_weight)
          if use_bias:
            head.bias.requires_grad_(trainable_weight)
          base_hidden = torch.randn(16, 32, dtype=torch.bfloat16, device=device) * 2.0

          h_ref = base_hidden.clone().requires_grad_(True)
          w_ref = head.weight.detach().clone().requires_grad_(trainable_weight)
          b_ref = head.bias.detach().clone().requires_grad_(trainable_weight) if use_bias else None
          logits_ref = torch.nn.functional.linear(h_ref.float(), w_ref.float(), b_ref.float() if b_ref is not None else None)
          torch.logsumexp(logits_ref, dim=-1).sum().backward()

          head.zero_grad(set_to_none=True)
          h_act = base_hidden.clone().requires_grad_(True)
          logits_act = project_lm_head_fp32(head, h_act)
          self.assertEqual(logits_act.dtype, torch.float32)
          torch.logsumexp(logits_act, dim=-1).sum().backward()

          self.assertLess((logits_act.detach() - logits_ref.detach()).abs().max().item(), 1e-3)
          grad_rel = (h_act.grad.float() - h_ref.grad.float()).norm().item() / (h_ref.grad.float().norm().item() + 1e-12)
          self.assertLess(grad_rel, 1e-2)
          if trainable_weight:
            assert head.weight.grad is not None and w_ref.grad is not None
            wgrad_rel = (head.weight.grad.float() - w_ref.grad.float()).norm().item() / (w_ref.grad.float().norm().item() + 1e-12)
            self.assertLess(wgrad_rel, 1e-2)
            if use_bias:
              assert head.bias.grad is not None and b_ref is not None and b_ref.grad is not None
              bgrad_rel = (head.bias.grad.float() - b_ref.grad.float()).norm().item() / (b_ref.grad.float().norm().item() + 1e-12)
              self.assertLess(bgrad_rel, 1e-2)
          else:
            self.assertIsNone(head.weight.grad)


if __name__ == "__main__":
  unittest.main()
