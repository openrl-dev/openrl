# FP32 Master Weights for Full Fine-Tuning (FFT)

## Why use FP32 master weights

By default, full fine-tuning (FFT) on BF16 GPUs keeps model weights, gradients, and AdamW moments in `bfloat16`. Because `bfloat16` has only 7 mantissa bits, a single AdamW step smaller than half a ULP (roughly `2^-9` of the weight magnitude) rounds back to the original weight and is lost. At typical RL learning rates (for example `1e-5` to `1e-4`), many parameters stall under pure BF16 updates.

Setting `openrl.master_dtype=float32` enables `MasterWeightAdamW` in the FFT trainer:

- Forward and backward passes still execute in `bfloat16`, matching the sampler's compute dtype.
- The optimizer stores an `fp32` master copy and `fp32` first/second moments (`master`, `exp_avg`, `exp_avg_sq`) in `optimizer.state[param]`, applies the AdamW update in `fp32`, and writes the rounded result back to the `bfloat16` parameter.
- Small updates accumulate in `fp32` until they cross a `bfloat16` quantization boundary.
- CPU offload (`sleep` / `wake_up`), `state_dict` / `load_state_dict`, and sparse delta weight sync work unchanged, because master tensors live in standard optimizer state and the sampler still receives the rounded `bfloat16` parameter deltas.
- Note on checkpointing: `FFTTrainingWorker.save_state()` currently sets `"has_optimizer": False` and does not write `optimizer.pt`, so FP32 master weights are not yet persisted across server-API checkpoint save/resume (resuming starts fresh FP32 master copies from the saved BF16 weights).

## Enabling FP32 master weights with stock `tinker==0.41.0`

No custom SDK is required. With stock `tinker==0.41.0`, pass `openrl.master_dtype=float32` alongside `openrl.fine_tuning_type=full` via `TINKER_TAGS`:

```bash
export TINKER_TAGS="openrl.fine_tuning_type=full,openrl.master_dtype=float32"
python your_training_script.py
```

You can also pass it per model in `user_metadata` on `create_model` or `create_session`:

```python
training_client = await service_client.create_lora_training_client_async(
  base_model="Qwen/Qwen3-4B-Instruct-2507",
  user_metadata={
    "openrl.fine_tuning_type": "full",
    "openrl.master_dtype": "float32",
  },
)
```

Supported values for `openrl.master_dtype`:

- `float32`: keep FP32 master weights and FP32 AdamW moments for FFT.
- `bfloat16` or unset (default): keep weights and moments in the compute dtype (`torch.optim.AdamW`).
- LoRA adapters always train in `float32`; passing `openrl.master_dtype=bfloat16` with `fine_tuning_type=lora` is rejected with HTTP 400.

## Memory sizing

FP32 master weights and FP32 AdamW moments add 8 bytes per parameter to both the FFT trainer's device memory claim and its host memory request/limit (for example, ~30 GiB / 32 GB on a 4B model, assuming GPU AdamW). The estimator applies this automatically whenever `openrl.master_dtype=float32` is set on a full fine-tuning job.

If you need to override the FFT trainer host memory request/limit on a cluster, set `OPEN_RL_FFT_TRAINER_HOST_MEMORY` (for example `OPEN_RL_FFT_TRAINER_HOST_MEMORY=180Gi`) on the API server.
