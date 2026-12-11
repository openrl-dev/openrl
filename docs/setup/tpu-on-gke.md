# OpenRL on GKE TPU nodes

How to run OpenRL trainer and sampler workers on Cloud TPU nodes in a GKE
cluster deployed with the scheduler stack (see
[GKE Setup Guide](gke-setup.md) for the GPU version of the same cluster and
[TPU support](../designs/018-tpu-support.md) for the architecture). The control
plane and release bundles are the same ones GPU clusters use (`openrl-lora.yaml`
and `openrl-fft.yaml`): API server, scheduler, Redis, and a shared Filestore
volume. What changes is the TPU node pool. No extra TPU driver is needed:
GKE's built-in TPU device plugin exposes the chips on each node.

What runs on TPU:

| Job | Runs on TPU | Notes |
| --- | --- | --- |
| LoRA, shared or exclusive | single-chip only | Several LoRA jobs on one base model share a trainer and a sampler, as on GPU. Multi-chip LoRA is not supported on TPU yet. |
| Full fine-tuning (single-chip) | with `openrl.exclusive=true` only | No time slicer exists for TPU, so the trainer and sampler each take a node of their own; `openrl.weight_sync` is forced to `full` and the sampler reloads the full checkpoint after every step. |
| Full fine-tuning (multi-chip, single-host) | with `openrl.exclusive=true` + `openrl.trainer_backend=torchtitan` | Shards dense Qwen3 (`0.6B`/`1.7B`/`4B`/`8B`/`14B`/`32B`) across one host's chips (`openrl.trainer_device_count=<N>`) and samples with vLLM tensor parallelism (`openrl.sampler_device_count=<N>`). |

## What the cluster needs

| Component | Used here | Why |
| --- | --- | --- |
| GKE version | `1.35` or newer | Matches [GKE Setup Guide](gke-setup.md) (`resource.k8s.io/v1` APIs used by the OpenRL scheduler). |
| CPU node pool | `e2-standard-4` | API server, scheduler, Redis, sampling pool dispatchers, client jobs. |
| TPU node pool | `ct6e-standard-1t` (single-chip) or `ct6e-standard-4t` / `ct6e-standard-8t` (multi-chip FFT), one node per worker | A LoRA job needs two single-chip nodes (trainer and sampler); a multi-chip FFT job needs one matching-size node for its trainer and one for its sampler. |
| Shared storage | `1Ti standard-rwx` Filestore PVC | Adapter snapshots, FFT checkpoints, compile caches, and the Hugging Face cache. Same as the GPU setup. |

Each TPU worker takes a whole node: GKE's TPU device plugin grants all chips on
a node to a pod. For single-chip workers, using a one-chip host
(`ct6e-standard-1t`) avoids leaving extra chips idle. For multi-chip workers
(`openrl.trainer_device_count > 1` or `openrl.sampler_device_count > 1`), the
scheduler requires an exact chip-count match (for example, `devices=4` lands on
a 4-chip `ct6e-standard-4t` node and will not claim an 8-chip node).

## 1. Create the TPU node pool

Create the cluster as in the [GKE Setup Guide](gke-setup.md), then add the TPU
pool (see [Cloud TPU quotas and reservations](https://docs.cloud.google.com/tpu/docs/quota)
for quota and reservation options):

```bash
gcloud container node-pools create tpu-v6e --project <project> --cluster <cluster> \
  --location <region> --node-locations <zone> \
  --machine-type ct6e-standard-1t --num-nodes 2 --disk-size 200 \
  --node-labels=openrl.io/enabled=true \
  --reservation-affinity=specific --reservation=<reservation>
```

`openrl.io/enabled=true` enrolls the node with the OpenRL scheduler. Put it in
`--node-labels`, not on the nodes by hand: a node recreated after a scale to
zero comes back with the pool's labels only, and the scheduler stops seeing it.

Verify that each TPU node reports allocatable `google.com/tpu` chips and GKE's
TPU accelerator label:

```bash
kubectl get nodes -l openrl.io/enabled=true \
  -o custom-columns='NAME:.metadata.name,TPU:.status.allocatable.google\.com/tpu,ACCEL:.metadata.labels.cloud\.google\.com/gke-tpu-accelerator,TOPO:.metadata.labels.cloud\.google\.com/gke-tpu-topology'
```

## 2. Deploy

Both release bundles (`openrl-lora.yaml` and `openrl-fft.yaml`) carry the GPU
and TPU worker images from `k8s/deploy/base`, so they serve TPU-only, GPU-only,
and mixed GPU+TPU clusters. Apply **one** of them:

- **LoRA** (`openrl-lora.yaml`):

  ```bash
  kubectl apply --server-side -f https://github.com/openrl-dev/openrl/releases/latest/download/openrl-lora.yaml
  ```

- **LoRA and full fine-tuning (FFT)** (`openrl-fft.yaml`):

  ```bash
  kubectl apply --server-side -f https://github.com/openrl-dev/openrl/releases/latest/download/openrl-fft.yaml
  ```

  The FFT bundle's GPU DaemonSets select `nvidia.com/gpu.present=true`, so on a
  TPU-only cluster they schedule no pods.

Replace `latest/download` with `download/<tag>` to pin a specific version. To
track unreleased code on `main` instead, render `k8s/deploy/lora` or
`k8s/deploy/fft` from a checkout:

```bash
make render OVERLAY=k8s/deploy/lora VERSION=latest | kubectl apply --server-side -f -
```

Wait for the shared PVC and control plane to become ready:

```bash
kubectl -n openrl-system wait --for=jsonpath='{.status.phase}'=Bound pvc/open-rl-shared-pvc --timeout=5m
kubectl -n openrl-system rollout status deploy/redis-store deploy/open-rl-scheduler deploy/open-rl-api-server
```

To tune TPU worker settings (`VLLM_MAX_MODEL_LEN`, `VLLM_MAX_NUM_SEQS`,
`OPEN_RL_TRAIN_TOKEN_BUDGET`, `VLLM_GPU_MEMORY_UTILIZATION`) without affecting
GPU workers, point `OPEN_RL_TPU_WORKER_ENV_CONFIGMAP` on the API server at a
ConfigMap; see [Choosing an accelerator](../configuration.md#choosing-an-accelerator).

To reach the API server from your machine, port-forward port `23500`:

```bash
kubectl -n openrl-system port-forward svc/open-rl-api-server-service 23500:23500
```

## 3. Run a job

A model chooses TPU with `openrl.trainer_accel_prefs` and
`openrl.sampler_accel_prefs` in `user_metadata` or `TINKER_TAGS` (each takes
`gpu` or `tpu`, defaulting to `gpu`):

```bash
export TINKER_TAGS="openrl.trainer_accel_prefs=tpu,openrl.sampler_accel_prefs=tpu"
```

Full fine-tuning also requires `openrl.exclusive=true`. The E2E runner sets
both accelerator tags automatically for TPU suites:

```bash
./tests/e2e/run.sh test --namespace openrl-system --suite tpu
```

### Multi-chip full fine-tuning (single host)

To full fine-tune a larger dense Qwen3 model (such as `Qwen/Qwen3-8B-Base`)
across the 4 chips of a `ct6e-standard-4t` node and sample it with 4-way tensor
parallelism on a second `ct6e-standard-4t` node, pass `trainer_backend=torchtitan`
and the per-role device counts in `TINKER_TAGS` (or `user_metadata`):

```bash
export TINKER_TAGS="openrl.exclusive=true,openrl.trainer_backend=torchtitan,openrl.trainer_device_count=4,openrl.sampler_device_count=4"
uv run --extra cpu python scripts/run_training_e2e.py scenario=fft-gsm8k-rl \
  base_model=Qwen/Qwen3-8B-Base base_url=http://127.0.0.1:23500 accelerator=tpu steps=10
```

The first `create_model` creates a trainer Workload and Pod, and the first
sampling session creates a sampler Workload and Pod:

```bash
kubectl -n openrl-system get workloads,pods -o wide
```

When no enrolled TPU node exists or none fits the model, the Workload stays
`Pending` (node shapes are learned from existing nodes, so a pool scaled to
zero is not seen until it has a node). Once a matching shape exists, the
scheduler creates the Pod requesting `google.com/tpu`, and if every node of
that shape is busy the Pod waits in Kubernetes's scheduling queue until a node
frees up.

On a fresh cache, the first run compiles shapes for the trainer (on demand) and
the sampler (a shape ladder up to `VLLM_MAX_MODEL_LEN` / `VLLM_MAX_NUM_SEQS`,
taking several minutes before the first sample). Compiled programs are cached
on the shared PVC (`torchtpu-cache/` and `vllm-cache/`), so subsequent pods
start much faster.

## 4. GPU and TPU nodes in one cluster

To mix GPU and TPU nodes in one cluster, add a GPU pool with the NVIDIA DRA
driver as in [OpenRL on an existing DRA cluster](lora-dra.md), enroll both
pools with `openrl.io/enabled=true`, and deploy `openrl-lora.yaml` (or
`openrl-fft.yaml` if running FFT) once.
Workers default to GPU unless `tpu` is set, and GPU and TPU LoRA jobs on the
same base model use separate shared runtimes (see
[Choosing an accelerator](../configuration.md#choosing-an-accelerator)).

## Cleanup

Remove the deployment (using whichever bundle you applied) before deleting the
cluster, or the Filestore instance behind the PVC outlives it:

```bash
kubectl delete -f https://github.com/openrl-dev/openrl/releases/latest/download/openrl-lora.yaml
gcloud container clusters delete <cluster> --project <project> --location <region>
```
