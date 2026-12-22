# Cross-Accelerator and Cross-Precision RL Experiments

Reproducible client scripts for running full fine-tuning (FFT) RL experiments across GPU/TPU accelerators, BF16/FP8 sampler precisions, Training–Inference Mismatch (TIM) losses (`IS`, `MIS`, `SC + MIS`), mid-run checkpoint switching, and `AdamW` vs. `SGD` with FP32 master weights.

## Prerequisites

1. **OpenRL cluster with FFT enabled:** Deploy OpenRL with `OPEN_RL_ENABLE_FFT=true` on the API server (see [`docs/fft/fft.md`](../../docs/fft/fft.md) and [`docs/setup/tpu-on-gke.md`](../../docs/setup/tpu-on-gke.md) for GPU/TPU node pools).
2. **TPU sampler top-K logprobs (required for Score Centering on TPU):** GPU samplers default to `VLLM_MAX_LOGPROBS=65`, while TPU samplers default to `0`. Set `VLLM_MAX_LOGPROBS=64` on the API server / TPU worker ConfigMap when running `--loss sc_mis` with `--sampler-accel tpu`.
3. **Client environment:**
   ```bash
   cd examples && uv sync
   export TINKER_BASE_URL="http://<openrl-api-server>:23500"
   export TINKER_API_KEY="tml-dummy-key"
   ```

All scripts pass OpenRL settings via `user_metadata` (`openrl.fine_tuning_type=full`, `openrl.trainer_accel_prefs`, `openrl.sampler_accel_prefs`, `openrl.sampler_dtype`, `openrl.master_dtype`, `openrl.recipe=rl`, and `openrl.exclusive=true` automatically whenever `tpu` is selected).

## Experiment Matrix

| # | Setup | Script | Model | Trainer | Sampler | Loss | Optimizer / Master Dtype |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | Single-pool Countdown | `run_countdown.py` | `Qwen/Qwen3-0.6B` | `gpu` or `tpu` | `gpu` or `tpu` (`bfloat16` / `fp8`) | `is`, `mis`, `sc_mis` | `adamw` (`bfloat16`) |
| 2 | Cross-accelerator Trainer ↔ Sampler | `run_countdown.py` | `Qwen/Qwen3-0.6B` | `tpu` | `gpu` (`fp8`) | `is`, `mis`, `sc_mis` | `adamw` (`bfloat16`) |
| 3 | Mid-run checkpoint switch | `run_countdown.py` | `Qwen/Qwen3-0.6B` | `gpu` → `tpu` | `gpu` (`bfloat16`) → `tpu` (`fp8`) | `sc_mis` | `adamw` (`bfloat16`) |
| 4 | Gemma 4 E4B & Knights & Knaves | `run_countdown.py`, `run_knights_knaves.py` | `google/gemma-4-e4b-it`, `Qwen/Qwen3-1.7B` | `gpu` or `tpu` | `gpu` or `tpu` (`fp8`) | `is`, `mis`, `sc_mis` | `adamw` (`bfloat16`) |
| 5 | AdamW vs. SGD (`master_dtype=float32`) | `run_countdown.py` | `Qwen/Qwen3-0.6B` | `gpu` | `gpu` (`fp8`) | `sc_mis` | `adamw` vs. `sgd` (`float32`) |

## Reproduction Commands

Run all commands from the repository root (`uv run --project examples ...`).

### 1. Single-Pool `Qwen3-0.6B` Countdown (GPU/TPU × BF16/FP8 × IS/MIS/SC+MIS)

```bash
# H100 BF16 baseline (IS)
uv run --project examples python examples/cross_accelerator_rl/run_countdown.py \
  --model Qwen/Qwen3-0.6B --trainer-accel gpu --sampler-accel gpu \
  --sampler-dtype bfloat16 --loss is --steps 1000 --seed 42

# H100 FP8 sampler (compare --loss is, mis, sc_mis)
for LOSS in is mis sc_mis; do
  uv run --project examples python examples/cross_accelerator_rl/run_countdown.py \
    --model Qwen/Qwen3-0.6B --trainer-accel gpu --sampler-accel gpu \
    --sampler-dtype fp8 --loss "$LOSS" --topk 32 --steps 1000 --seed 42
done

# TPU v6e BF16 and FP8 sampler
for DTYPE in bfloat16 fp8; do
  for LOSS in is mis sc_mis; do
    uv run --project examples python examples/cross_accelerator_rl/run_countdown.py \
      --model Qwen/Qwen3-0.6B --trainer-accel tpu --sampler-accel tpu \
      --sampler-dtype "$DTYPE" --loss "$LOSS" --topk 32 --steps 1000 --seed 42
  done
done
```

### 2. Cross-Accelerator Trainer ↔ Sampler (TPU v6e Trainer + H100 FP8 Sampler)

```bash
uv run --project examples python examples/cross_accelerator_rl/run_countdown.py \
  --model Qwen/Qwen3-0.6B --trainer-accel tpu --sampler-accel gpu \
  --sampler-dtype fp8 --loss sc_mis --topk 32 --steps 1000 --seed 42
```

Swap `--trainer-accel gpu --sampler-accel tpu` to run the reverse direction (H100 trainer + TPU v6e FP8 sampler).

### 3. Mid-Run Checkpoint Switch (H100 BF16 → TPU v6e FP8 at Step 600)

```bash
# Phase 1: Train 600 steps on H100 BF16 and save checkpoint at step 600
uv run --project examples python examples/cross_accelerator_rl/run_countdown.py \
  --model Qwen/Qwen3-0.6B --trainer-accel gpu --sampler-accel gpu \
  --sampler-dtype bfloat16 --loss sc_mis --topk 32 \
  --steps 600 --save-every 600 --seed 42

# Phase 2: Restore the printed `tinker://<model_id>/weights/step-000600` URI onto TPU v6e FP8
uv run --project examples python examples/cross_accelerator_rl/run_countdown.py \
  --model Qwen/Qwen3-0.6B --trainer-accel tpu --sampler-accel tpu \
  --sampler-dtype fp8 --loss sc_mis --topk 32 \
  --resume-from "tinker://<model_id>/weights/step-000600" \
  --steps 400 --seed 42
```

### 4. `Gemma 4 E4B` Countdown and `Qwen3-1.7B` Knights & Knaves

```bash
# Gemma 4 E4B Countdown (FP8 sampler + SC + MIS)
uv run --project examples python examples/cross_accelerator_rl/run_countdown.py \
  --model google/gemma-4-e4b-it --trainer-accel gpu --sampler-accel gpu \
  --sampler-dtype fp8 --loss sc_mis --topk 32 --steps 600 --seed 42

# Qwen3-1.7B Knights & Knaves (FP8 sampler + SC + MIS)
uv run --project examples python examples/cross_accelerator_rl/run_knights_knaves.py \
  --model Qwen/Qwen3-1.7B --trainer-accel gpu --sampler-accel gpu \
  --sampler-dtype fp8 --loss sc_mis --topk 32 --steps 600 --seed 42
```

### 5. `AdamW` vs. `SGD` with FP32 Master Weights (`openrl.master_dtype=float32`)

```bash
# AdamW with FP32 master weights
uv run --project examples python examples/cross_accelerator_rl/run_countdown.py \
  --model Qwen/Qwen3-0.6B --trainer-accel gpu --sampler-accel gpu \
  --sampler-dtype fp8 --master-dtype float32 --loss sc_mis --topk 32 \
  --optimizer adamw --lr 1e-5 --steps 1000 --seed 42

# SGD with FP32 master weights
uv run --project examples python examples/cross_accelerator_rl/run_countdown.py \
  --model Qwen/Qwen3-0.6B --trainer-accel gpu --sampler-accel gpu \
  --sampler-dtype fp8 --master-dtype float32 --loss sc_mis --topk 32 \
  --optimizer sgd --lr 1e-3 --steps 1000 --seed 42
```

## Current `main` Limitations

- **Heterogeneous sampler pools (mixed GPU+TPU or mixed-precision within a single model):** Not natively supported on `main`, because `openrl.sampler_accel_prefs` and `openrl.sampler_dtype` are scalar per model. Reproducing mixed-pool rollouts currently requires client-side prompt fan-out across two sampler sessions sharing the synced checkpoint.
- **Score Centering top-K transport:** Score Centering works natively on `main` via `topk_sample_logprobs=32` (returning top-K logprobs inline to the client and passing `topk_token_ids` / `topk_logprobs` in `loss_fn_inputs`). PR `#503` adds the Redis top-K cache transport optimization to avoid round-tripping top-K arrays through the client.
- **SGD parameterization:** OpenRL's FFT trainer currently exposes `AdamW` / `MasterWeightAdamW` via `types.AdamParams`; `--optimizer sgd` uses the unpreconditioned `beta1=0.0, beta2=0.0, eps=1e8` parameterization (with `learning_rate = lr * eps` and `weight_decay = 0.0`), which should be paired with `--master-dtype float32` so small SGD updates accumulate without BF16 rounding stalls.
