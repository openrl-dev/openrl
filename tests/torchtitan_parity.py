"""Float32 CPU parity tests between Hugging Face Qwen3 and TorchTitan's Qwen3 + OpenRL's adapter/attention path.

Runs during the `Dockerfile.tpu` (`--target torchtitan`) image build (zero network downloads, synthetic tiny Qwen3 configs for both
tied and untied output heads) so every TorchTitan commit bump verifies:
1. HF -> TorchTitan weight loading (`Qwen3StateDictAdapter.from_hf` + `FusedQKVLinear._merge_qkv_on_load`).
2. Forward logits and backward gradient parity using `SplashAttention(..., original_module=RowAttention())` and
   folded token streams with restarted `positions` (as `TorchTitanFFTTrainingWorker` drives the model).
3. TorchTitan -> HF checkpoint export (`split_fused_qkv` + `Qwen3StateDictAdapter.to_hf` + tied-head handling).
"""

import unittest
from dataclasses import replace

import torch
from torchtitan.experiments.tpu.components.unflatten_shim import set_unflatten_seq_len
from torchtitan.experiments.tpu.kernels.splash_attention import SplashAttention
from torchtitan.models.qwen3 import model_registry
from transformers import Qwen3Config, Qwen3ForCausalLM

from training.torchtitan_fft_worker import RowAttention, split_fused_qkv


def build_pair(tie_word_embeddings: bool, seq_len: int = 16) -> tuple[Qwen3Config, Qwen3ForCausalLM, torch.nn.Module, object]:
  """Build matching tiny HF and TorchTitan Qwen3 models in float32 with identical weights."""
  spec = model_registry("testmodel", attn_backend="sdpa", seq_len=seq_len)
  model_cfg = spec.model if tie_word_embeddings else replace(spec.model, enable_weight_tying=False)
  first_attn = model_cfg.layers[0].attention
  first_ffn = model_cfg.layers[0].feed_forward
  hf_cfg = Qwen3Config(
    vocab_size=model_cfg.vocab_size,
    hidden_size=model_cfg.dim,
    intermediate_size=first_ffn.w1.out_features,
    num_hidden_layers=len(model_cfg.layers),
    num_attention_heads=first_attn.n_heads,
    num_key_value_heads=first_attn.n_kv_heads,
    head_dim=first_attn.head_dim,
    max_position_embeddings=seq_len,
    rms_norm_eps=model_cfg.norm.eps,
    rope_theta=first_attn.rope.theta,
    tie_word_embeddings=tie_word_embeddings,
  )
  torch.manual_seed(42 if tie_word_embeddings else 43)
  hf_model = Qwen3ForCausalLM(hf_cfg).to(torch.float32)

  tt_model = model_cfg.build().to(torch.float32)
  tt_model.init_states(buffer_device=torch.device("cpu"))
  for layer in tt_model.layers.values():
    layer.attention.inner_attention = SplashAttention(is_causal=True, original_module=RowAttention(), auto_block_size=True)
  tt_model._skip_lm_head = True

  adapter = spec.state_dict_adapter(model_cfg, None)
  tt_sd = adapter.from_hf({k: v.detach().clone() for k, v in hf_model.state_dict().items()})
  missing, unexpected = tt_model.load_state_dict(tt_sd, strict=False)
  if missing or unexpected:
    raise AssertionError(f"State dict load mismatch: missing={missing}, unexpected={unexpected}")
  if tie_word_embeddings:
    tt_model.tok_embeddings._parameters["weight"] = tt_model.lm_head._parameters["weight"]
  return hf_cfg, hf_model, tt_model, adapter


class TorchTitanQwen3ParityTest(unittest.TestCase):
  def check_parity(self, tie_word_embeddings: bool) -> None:
    hf_cfg, hf_model, tt_model, adapter = build_pair(tie_word_embeddings)
    hf_model.train()
    tt_model.train()

    rows, width = 2, 8
    torch.manual_seed(7)
    input_ids = torch.randint(0, hf_cfg.vocab_size, (rows, width))
    targets = torch.randint(0, hf_cfg.vocab_size, (rows, width))

    # Hugging Face forward + backward.
    hf_logits = hf_model(input_ids=input_ids).logits
    hf_loss = torch.nn.functional.cross_entropy(hf_logits.reshape(-1, hf_cfg.vocab_size), targets.reshape(-1))
    hf_loss.backward()

    # TorchTitan folded-stream forward + backward with _skip_lm_head=True and SplashAttention->RowAttention.
    positions = torch.arange(width).repeat(rows)
    with set_unflatten_seq_len(width):
      tt_hidden = tt_model(input_ids.reshape(-1), positions)
    tt_logits = tt_model.lm_head(tt_hidden).reshape(rows, width, hf_cfg.vocab_size)
    tt_loss = torch.nn.functional.cross_entropy(tt_logits.reshape(-1, hf_cfg.vocab_size), targets.reshape(-1))
    tt_loss.backward()

    torch.testing.assert_close(tt_logits, hf_logits, rtol=1e-4, atol=1e-4)
    torch.testing.assert_close(tt_loss, hf_loss, rtol=1e-4, atol=1e-4)

    # Export TorchTitan weights (and grads) back to HF layout via split_fused_qkv + adapter.to_hf.
    raw_weights = {name: p.detach().clone() for name, p in tt_model.named_parameters()}
    split_weights = split_fused_qkv(raw_weights, hf_cfg.num_attention_heads, hf_cfg.num_key_value_heads, hf_cfg.head_dim)
    exported = adapter.to_hf(split_weights)
    if tie_word_embeddings:
      exported["model.embed_tokens.weight"] = (
        split_weights["tok_embeddings.weight"] if "tok_embeddings.weight" in split_weights else split_weights["lm_head.weight"]
      )
      exported.pop("lm_head.weight", None)

    hf_params = {k: v for k, v in hf_model.named_parameters()}
    self.assertEqual(set(exported.keys()), set(hf_params.keys()))
    for key, expected in hf_params.items():
      torch.testing.assert_close(exported[key], expected.detach(), rtol=0, atol=0)

    # Verify gradient parity across every HF parameter.
    raw_grads = {name: p.grad.detach().clone() for name, p in tt_model.named_parameters() if p.grad is not None}
    split_grads = split_fused_qkv(raw_grads, hf_cfg.num_attention_heads, hf_cfg.num_key_value_heads, hf_cfg.head_dim)
    exported_grads = adapter.to_hf(split_grads)
    if tie_word_embeddings:
      exported_grads["model.embed_tokens.weight"] = (
        split_grads["tok_embeddings.weight"] if "tok_embeddings.weight" in split_grads else split_grads["lm_head.weight"]
      )
      exported_grads.pop("lm_head.weight", None)
    for key, param in hf_params.items():
      self.assertIsNotNone(param.grad, f"missing HF grad for {key}")
      torch.testing.assert_close(exported_grads[key], param.grad.detach(), rtol=1e-3, atol=1e-4, msg=f"grad mismatch on {key}")

  def test_tied_head_qwen3_parity(self) -> None:
    self.check_parity(tie_word_embeddings=True)

  def test_untied_head_qwen3_parity(self) -> None:
    self.check_parity(tie_word_embeddings=False)


if __name__ == "__main__":
  unittest.main()
