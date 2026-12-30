"""Opt-in single-GPU trainer/sampler parity tests covering Tinker KL0 bug classes.

Runs on 1 GPU with tiny synthetic checkpoints (< 10 MB, no HF downloads, no cluster):
  1. Bug #1: BF16 lm_head FP32 output projection (zero BF16 truncation & FP32 Gemma4 softcap)
     with live vLLM `head_dtype="float32"` and CUDA backward gradient check.
  2. Bug #2: FP16 checkpoint default dtype alignment (`engine_args` defaults to `bfloat16`
     matching `model_dtype(cuda)` instead of vLLM `"auto"` loading `float16`), plus LoRA
     compatibility with `head_dtype="float32"`.
  3. Bug #3: Sliding-window attention (SWA) boundary parity (`pos < sliding_window` vs
     `pos >= sliding_window`) for Qwen2 SWA and Gemma4 SWA (`Gemma4ForCausalLM` override).
  4. Bug #4: Generation prefix-cache invalidation after `DeltaSnapshotWeightTransferEngine`
     sparse delta update (verifying updated generation logprobs match trainer after reset).

Run with:
  OPEN_RL_GPU_TESTS=1 uv run --frozen --extra vllm --extra gpu --extra cluster --extra dev \
    pytest -o addopts= tests/test_parity_gpu.py -s
"""

from __future__ import annotations

import gc
import importlib.util
import json
import os
import tempfile
import unittest
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn.functional as F

if importlib.util.find_spec("vllm") is None:
  raise unittest.SkipTest("vllm is not installed")

pytestmark = pytest.mark.gpu


def _clear_gpu() -> None:
  gc.collect()
  if torch.cuda.is_available():
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


def _trainer_prompt_logprobs(model: torch.nn.Module, prompts: list[list[int]]) -> list[torch.Tensor]:
  from training.trainer_worker import BaseTrainerWorker

  device = next(model.parameters()).device
  worker = BaseTrainerWorker()
  worker.device = device
  results: list[torch.Tensor] = []
  with torch.no_grad():
    for prompt in prompts:
      inp = torch.tensor([prompt[:-1]], dtype=torch.long, device=device)
      tgt = torch.tensor([prompt[1:]], dtype=torch.long, device=device)
      mask = torch.ones_like(inp)
      results.append(worker.compute_target_logprobs(model, inp, mask, tgt)[0].float().cpu())
  return results


def _vllm_prompt_logprobs(
  model_path: str,
  prompts: list[list[int]],
  *,
  dtype: str | None = "bfloat16",
  hf_overrides: dict[str, Any] | None = None,
  lora_path: str | None = None,
) -> tuple[list[torch.Tensor], str]:
  from vllm import LLM, SamplingParams
  from vllm.lora.request import LoRARequest

  os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
  os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
  kwargs: dict[str, Any] = {
    "model": model_path,
    "skip_tokenizer_init": True,
    "max_model_len": 128,
    "max_num_seqs": 16,
    "max_num_batched_tokens": 512,
    "gpu_memory_utilization": 0.35,
    "enforce_eager": True,
    "enable_prefix_caching": False,
  }
  if dtype is not None:
    kwargs["dtype"] = dtype
  if hf_overrides:
    kwargs["hf_overrides"] = hf_overrides
  if lora_path:
    kwargs["enable_lora"] = True
    kwargs["max_lora_rank"] = 32
    kwargs["max_loras"] = 2

  llm = LLM(**kwargs)
  try:
    actual_dtype = str(llm.llm_engine.model_config.dtype)
    sp = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=1, detokenize=False, ignore_eos=True)
    req = LoRARequest("a1", 1, lora_path) if lora_path else None
    outs = llm.generate([{"prompt_token_ids": p} for p in prompts], sp, lora_request=req, use_tqdm=False)
    lps = [
      torch.tensor([float(s[t].logprob) for t, s in zip(p[1:], o.prompt_logprobs[1:], strict=True)], dtype=torch.float32)
      for p, o in zip(prompts, outs, strict=True)
    ]
    return lps, actual_dtype
  finally:
    llm.llm_engine.engine_core.shutdown()
    del llm
    _clear_gpu()


def _reverse_kl(a: torch.Tensor, b: torch.Tensor) -> float:
  diff = (a - b).clamp(-20.0, 20.0)
  return float(((torch.exp(diff) - 1.0) - diff).mean().item())


@unittest.skipUnless(
  os.getenv("OPEN_RL_GPU_TESTS") == "1" and torch.cuda.is_available(),
  "Set OPEN_RL_GPU_TESTS=1 on a CUDA GPU to run single-GPU parity tests",
)
class TrainerSamplerParityGPUTest(unittest.TestCase):
  def test_bug1_cuda_bf16_lm_head_and_softcap_fp32_parity_and_backward(self) -> None:
    """Bug #1: CUDA `project_lm_head_fp32` avoids BF16 truncation & matches FP32 reference in forward + backward."""
    from training.automodel_worker import chunk_target_logprob
    from training.trainer_worker import chunk_target_logprobs

    device = torch.device("cuda")
    torch.manual_seed(42)
    vocab, dim, rows = 4096, 256, 64

    for softcap, use_bias, bias_fp32 in ((None, False, False), (30.0, False, False), (None, True, False), (30.0, True, True)):
      with self.subTest(softcap=softcap, use_bias=use_bias, bias_fp32=bias_fp32):
        head = torch.nn.Linear(dim, vocab, bias=use_bias, dtype=torch.bfloat16, device=device)
        with torch.no_grad():
          head.weight.normal_(std=8.0 / (dim**0.5))
          if use_bias:
            head.bias.normal_(std=0.5)
            if bias_fp32:
              head.bias = torch.nn.Parameter(head.bias.float())
        base_hidden = torch.randn(rows, dim, dtype=torch.bfloat16, device=device) * 2.0
        targets = torch.randint(0, vocab, (rows,), device=device)

        h_ref = base_hidden.clone().requires_grad_(True)
        w_ref = head.weight.detach().clone().requires_grad_(True)
        b_ref = head.bias.detach().clone().requires_grad_(True) if use_bias else None
        logits_ref = F.linear(h_ref.float(), w_ref.float(), b_ref.float() if b_ref is not None else None)
        if softcap is not None:
          logits_ref = torch.tanh(logits_ref / softcap) * softcap
        lp_ref = logits_ref.gather(-1, targets.unsqueeze(-1)).squeeze(-1) - torch.logsumexp(logits_ref, dim=-1)
        lp_ref.sum().backward()
        g_ref, gw_ref = h_ref.grad.detach(), w_ref.grad.detach()
        gb_ref = b_ref.grad.detach() if b_ref is not None else None

        head.zero_grad(set_to_none=True)
        h_tr = base_hidden.clone().requires_grad_(True)
        lp_tr = chunk_target_logprobs(head, softcap, h_tr, targets)
        lp_tr.sum().backward()
        g_tr, gw_tr = h_tr.grad.detach(), head.weight.grad.detach()

        max_diff = (lp_tr.detach() - lp_ref.detach()).abs().max().item()
        grad_rel = (g_tr.float() - g_ref.float()).norm().item() / (g_ref.float().norm().item() + 1e-12)
        wgrad_rel = (gw_tr.float() - gw_ref.float()).norm().item() / (gw_ref.float().norm().item() + 1e-12)
        self.assertLess(max_diff, 1e-3, f"CUDA BF16 lm_head drifted from FP32 reference: max={max_diff}")
        self.assertLess(grad_rel, 1e-2, f"CUDA BF16 lm_head hidden grad error too large: {grad_rel}")
        self.assertLess(wgrad_rel, 1e-2, f"CUDA BF16 lm_head weight grad error too large: {wgrad_rel}")
        if use_bias:
          assert gb_ref is not None and head.bias.grad is not None
          self.assertEqual(head.bias.grad.dtype, head.bias.dtype)
          bgrad_rel = (head.bias.grad.float() - gb_ref.float()).norm().item() / (gb_ref.float().norm().item() + 1e-12)
          self.assertLess(bgrad_rel, 1e-2, f"CUDA BF16 lm_head bias grad error too large: {bgrad_rel}")
        else:
          am_lp = chunk_target_logprob(base_hidden.clone(), head.weight, targets, softcap)
          self.assertLess((lp_tr.detach() - am_lp.detach()).abs().max().item(), 1e-5)

  def test_bug2_default_engine_args_align_fp16_checkpoint_and_lora_head_dtype(self) -> None:
    """Bug #2 & #1: Default GPU `engine_args` forces `bfloat16` + `head_dtype=float32` on FP16 checkpoints & LoRA."""
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, Qwen3Config, Qwen3ForCausalLM

    from server.vllm_options import engine_args
    from training.device import model_dtype

    device = torch.device("cuda")
    torch.manual_seed(202)
    prompts = [torch.randint(10, 2000, (48,)).tolist() for _ in range(4)]

    with tempfile.TemporaryDirectory() as tmp:
      fp16_path = str(Path(tmp) / "qwen3_fp16")
      cfg = Qwen3Config(
        vocab_size=2048,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        max_position_embeddings=256,
        tie_word_embeddings=False,
        dtype="float16",
      )
      src = Qwen3ForCausalLM(cfg).to(torch.float16).eval()
      with torch.no_grad():
        src.lm_head.weight.mul_(5.0)
      src.save_pretrained(fp16_path)

      saved_dtype = os.environ.pop("OPEN_RL_SAMPLER_DTYPE", None)
      saved_fp8_head = os.environ.pop("OPEN_RL_FP8_LM_HEAD", None)
      try:
        fft_args = engine_args(is_lora=False)
        lora_args = engine_args(is_lora=True)
      finally:
        if saved_dtype is not None:
          os.environ["OPEN_RL_SAMPLER_DTYPE"] = saved_dtype
        if saved_fp8_head is not None:
          os.environ["OPEN_RL_FP8_LM_HEAD"] = saved_fp8_head

      self.assertEqual(fft_args.get("dtype"), "bfloat16")
      self.assertEqual(fft_args.get("hf_overrides", {}).get("head_dtype"), "float32")
      self.assertEqual(lora_args.get("dtype"), "bfloat16")
      self.assertEqual(lora_args.get("hf_overrides", {}).get("head_dtype"), "float32")

      tr_model = AutoModelForCausalLM.from_pretrained(fp16_path, dtype=model_dtype(device)).to(device).eval()
      tr_lp = torch.cat(_trainer_prompt_logprobs(tr_model, prompts))

      # Also save a LoRA adapter to verify vLLM LoRA serves cleanly with head_dtype="float32".
      lora_dir = str(Path(tmp) / "lora")
      peft_model = get_peft_model(
        tr_model,
        LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "k_proj", "v_proj", "o_proj"]),
      ).eval()
      with torch.no_grad():
        for name, param in peft_model.named_parameters():
          if "lora_B" in name:
            param.normal_(std=0.05)
      peft_model.save_pretrained(lora_dir)
      ac = Path(lora_dir) / "adapter_config.json"
      ac_json = json.loads(ac.read_text())
      ac_json["base_model_name_or_path"] = fp16_path
      ac.write_text(json.dumps(ac_json))
      lora_tr_lp = torch.cat(_trainer_prompt_logprobs(peft_model, prompts))
      del peft_model, tr_model
      _clear_gpu()

      v_lp_list, actual_dtype = _vllm_prompt_logprobs(fp16_path, prompts, dtype=fft_args["dtype"], hf_overrides=fft_args.get("hf_overrides"))
      self.assertEqual(actual_dtype, "torch.bfloat16")
      v_lp = torch.cat(v_lp_list)
      self.assertLess((tr_lp - v_lp).abs().mean().item(), 0.03)
      self.assertLess(_reverse_kl(tr_lp, v_lp), 5e-4)

      v_lora_list, lora_dtype = _vllm_prompt_logprobs(
        fp16_path, prompts, dtype=lora_args["dtype"], hf_overrides=lora_args.get("hf_overrides"), lora_path=lora_dir
      )
      self.assertEqual(lora_dtype, "torch.bfloat16")
      v_lora = torch.cat(v_lora_list)
      self.assertLess((lora_tr_lp - v_lora).abs().mean().item(), 0.05)
      self.assertLess(_reverse_kl(lora_tr_lp, v_lora), 1e-3)

  def test_bug3_sliding_window_attention_boundary_parity(self) -> None:
    """Bug #3: Guard against FlashAttention SWA off-by-one past `pos >= sliding_window`."""
    from transformers import Gemma4Config, Gemma4ForConditionalGeneration, Qwen2Config, Qwen2ForCausalLM

    device = torch.device("cuda")
    sw = 16
    torch.manual_seed(303)
    prompts = [torch.randint(10, 2000, (48,)).tolist() for _ in range(4)]

    with tempfile.TemporaryDirectory() as tmp:
      qpath = str(Path(tmp) / "qwen2_swa")
      qcfg = Qwen2Config(
        vocab_size=2048,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
        use_sliding_window=True,
        sliding_window=sw,
        max_window_layers=0,
        tie_word_embeddings=False,
        dtype="float32",
      )
      qm = Qwen2ForCausalLM(qcfg).to(torch.float32).eval()
      qm.save_pretrained(qpath)
      q_tr = _trainer_prompt_logprobs(qm.to(device), prompts)
      del qm
      _clear_gpu()
      q_v, _ = _vllm_prompt_logprobs(qpath, prompts, dtype="float32")
      q_diffs = torch.stack([(t - v).abs() for t, v in zip(q_tr, q_v, strict=True)])
      self.assertLess(q_diffs[:, sw:].max().item(), 5e-3, f"Qwen2 SWA mismatch past window: {q_diffs[:, sw:].max().item()}")

      gpath = str(Path(tmp) / "gemma4_swa")
      gcfg = Gemma4Config(
        text_config=dict(
          vocab_size=2048,
          hidden_size=256,
          intermediate_size=512,
          num_hidden_layers=2,
          num_attention_heads=4,
          num_key_value_heads=2,
          head_dim=64,
          global_head_dim=64,
          sliding_window=sw,
          layer_types=["sliding_attention", "sliding_attention"],
          final_logit_softcapping=30.0,
          max_position_embeddings=256,
          vocab_size_per_layer_input=2048,
          hidden_size_per_layer_input=16,
          tie_word_embeddings=True,
          dtype="float32",
        ),
        vision_config=None,
        audio_config=None,
      )
      gm = Gemma4ForConditionalGeneration(gcfg).to(torch.float32).eval()
      gm.save_pretrained(gpath)
      g_tr = _trainer_prompt_logprobs(gm.to(device), prompts)
      del gm
      _clear_gpu()
      g_v, _ = _vllm_prompt_logprobs(gpath, prompts, dtype="float32", hf_overrides={"architectures": ["Gemma4ForCausalLM"]})
      g_diffs = torch.stack([(t - v).abs() for t, v in zip(g_tr, g_v, strict=True)])
      self.assertLess(g_diffs[:, sw:].max().item(), 1e-2, f"Gemma4 SWA mismatch past window: {g_diffs[:, sw:].max().item()}")

  def test_bug4_generation_prefix_cache_reset_after_sparse_delta(self) -> None:
    """Bug #4: `reset_prefix_cache()` clears stale KV blocks after sparse delta so generation matches updated trainer."""
    from safetensors.torch import save_file
    from transformers import Qwen3Config, Qwen3ForCausalLM
    from vllm import LLM, SamplingParams
    from vllm.config import WeightTransferConfig

    os.environ.setdefault("VLLM_NO_USAGE_STATS", "1")
    os.environ.setdefault("VLLM_ALLOW_INSECURE_SERIALIZATION", "1")
    torch.manual_seed(606)
    prefix = torch.randint(10, 2000, (48,)).tolist()
    prompt_a = prefix + [100, 101, 102, 103]
    prompt_b = prefix + [200, 201, 202, 203]

    with tempfile.TemporaryDirectory() as tmp:
      base_dir = Path(tmp) / "base"
      cfg = Qwen3Config(
        vocab_size=2048,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        max_position_embeddings=256,
        tie_word_embeddings=False,
        dtype="bfloat16",
      )
      m = Qwen3ForCausalLM(cfg).to(torch.bfloat16).eval()
      with torch.no_grad():
        m.lm_head.weight.mul_(5.0)
      m.save_pretrained(base_dir)

      llm = LLM(
        model=str(base_dir),
        skip_tokenizer_init=True,
        dtype="bfloat16",
        hf_overrides={"head_dtype": "float32"},
        max_model_len=128,
        max_num_seqs=16,
        max_num_batched_tokens=512,
        gpu_memory_utilization=0.35,
        enforce_eager=True,
        enable_prefix_caching=True,
        weight_transfer_config=WeightTransferConfig(backend="delta_snapshot"),
      )
      try:
        sp = SamplingParams(temperature=0.0, max_tokens=8, logprobs=1, detokenize=False, ignore_eos=True)
        llm.generate([{"prompt_token_ids": prompt_a}], sp, use_tqdm=False)

        delta_dir = Path(tmp) / "delta"
        delta_dir.mkdir()
        with torch.no_grad():
          w = m.model.layers[0].self_attn.q_proj.weight
          w.add_(0.25)
        idx = torch.arange(w.numel(), dtype=torch.int32)
        save_file({"0.indices": idx, "0.values": w.detach().reshape(-1).contiguous()}, delta_dir / "delta.safetensors")
        (delta_dir / "metadata.json").write_text(
          json.dumps(
            {
              "format": "sparse_delta",
              "format_version": 2,
              "dtype": "bfloat16",
              "layer_names": ["model.layers.0.self_attn.q_proj.weight"],
              "layer_shapes": [list(w.shape)],
            }
          )
        )

        llm.start_weight_update()
        llm.update_weights({"update_info": {"target_weights_path": str(delta_dir)}})
        llm.reset_prefix_cache()
        llm.finish_weight_update(weight_version="v2")

        fresh = llm.generate([{"prompt_token_ids": prompt_b}], sp, use_tqdm=False)[0].outputs[0]
        gen_toks = list(fresh.token_ids)
        gen_lps = torch.tensor([float(s[t].logprob) for t, s in zip(gen_toks, fresh.logprobs, strict=True)], dtype=torch.float32)

        full_seq = prompt_b + gen_toks
        tr_full = _trainer_prompt_logprobs(m.to("cuda"), [full_seq])[0]
        tr_gen = tr_full[len(prompt_b) - 1 :]
        self.assertLess((tr_gen - gen_lps).abs().mean().item(), 0.03)
        self.assertLess(_reverse_kl(tr_gen, gen_lps), 5e-4)
      finally:
        llm.llm_engine.engine_core.shutdown()
        del llm
        _clear_gpu()


if __name__ == "__main__":
  unittest.main()
