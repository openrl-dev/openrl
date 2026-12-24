# Configuration

OpenRL is configured with environment variables. The examples below use plain
shell commands so they work even if `make` is not installed. The root
`Makefile` wraps the same commands for convenience.

## Run outside Kubernetes

Install `uv` if needed:

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

Start the API server and trainer in one process, sampling with torch:

```bash
BASE_MODEL=google/gemma-4-e2b \
uv run --extra cpu python -m uvicorn server.api_server:app --host 127.0.0.1 --port 23500
```

Because `REDIS_URL` is unset, the API server runs the trainer loop in its own
process and samples with torch. This works on a laptop without a GPU.

To train and sample on GPUs with vLLM, set `REDIS_URL`. The API server then
launches a trainer and a vLLM sampler as separate worker processes when a client
creates a model, and they share queues through Redis:

```bash
REDIS_URL=redis://127.0.0.1:6379/0 \
BASE_MODEL=google/gemma-4-e2b \
VLLM_ARCHITECTURE_OVERRIDE=Gemma4ForCausalLM \
TRAINER_CUDA_VISIBLE_DEVICES=0 \
SAMPLER_CUDA_VISIBLE_DEVICES=1 \
uv run --extra gpu python -m uvicorn server.api_server:app --host 127.0.0.1 --port 23500
```

The equivalent Makefile shortcuts are:

```bash
make server
REDIS_URL=redis://127.0.0.1:6379/0 VLLM_ARCHITECTURE_OVERRIDE=Gemma4ForCausalLM \
  TRAINER_CUDA_VISIBLE_DEVICES=0 SAMPLER_CUDA_VISIBLE_DEVICES=1 make server
```

## Core variables

| Env var | Default | What it does |
| --- | --- | --- |
| `BASE_MODEL` | unset | Hugging Face model id loaded by the trainer and, when using vLLM, by the sampler. |
| `SAMPLING_BACKEND` | `torch` in one process, `vllm` when `REDIS_URL` is set | Sampling backend selector. `torch` samples in the training process. `vllm` samples through the sampling pools described below and needs `REDIS_URL`. |
| `REDIS_URL` | unset | Enables distributed mode by switching the request store to Redis. Leave unset for a single-machine run. |
| `OPEN_RL_FUTURE_TTL_S` | `300` | How long resolved request results stay readable by `retrieve_future` after a worker resolves them. |

## Server paths

| Env var | Default | What it does |
| --- | --- | --- |
| `OPEN_RL_TMP_DIR` | `/tmp/open-rl` | Root directory for adapter snapshots under `peft/` and saved states under `checkpoints/`. Required with `OPEN_RL_WORKER_MANAGER=scheduler`, set to the shared volume every worker pod mounts. |
| `OPEN_RL_TRAIN_TOKEN_BUDGET` | `auto` | Maximum `batch_size * max_sequence_length` for padded trainer chunks inside one `forward_backward` request. `auto` uses the smaller of 16384 and the tokens whose activations fit in half of the free device memory, read at each request; on TPU the memory probe is skipped and `auto` is 16384. A number is used as given; `0` runs one datum per pass. |
| `OPEN_RL_DEVICE` | unset | Torch device for the trainer: `cuda`, `mps`, `cpu` or `tpu`. Unset picks the first available of `cuda`, `mps` and `cpu`. `tpu` is never picked automatically, and needs the `torch_tpu` package on a host with TPU chips; the API server sets it on TPU trainer pods. |
| `TRAINER_CUDA_VISIBLE_DEVICES`, `SAMPLER_CUDA_VISIBLE_DEVICES` | unset | GPUs given to the trainer and sampler worker processes the local worker manager launches. |

## Worker manager

| Env var | Default | What it does |
| --- | --- | --- |
| `OPEN_RL_WORKER_MANAGER` | `local` | How the API server starts trainer and sampler workers: `local` runs them as subprocesses, `scheduler` creates `Workload`s for the OpenRL scheduler on Kubernetes, and `none` leaves workers to something else. |
| `OPEN_RL_ACCEL_TIMESLICER_SOCKET` | `/tmp/open-rl/accel-timeslicer.sock` | Unix socket path for a local accelerator time-slicer. Used when `OPEN_RL_ACCEL_TIMESLICER_HOST` is unset. |
| `OPEN_RL_ACCEL_TIMESLICER_HOST` | unset | Node-local accelerator time-slicer host for Kubernetes workers. When set, the worker uses TCP instead of the Unix socket; Kubernetes sets this from `status.hostIP`. |
| `OPEN_RL_ACCEL_TIMESLICER_PORT` | `9753` | Node-local accelerator time-slicer TCP port for Kubernetes workers. |
| `OPEN_RL_LORA_JOBS_PER_RUNTIME` | unset | The most LoRA jobs one shared trainer and sampler serve. The next job on the same base model starts another runtime, so step time stops growing with the job count. The scheduler places that runtime like any LoRA runtime: it waits for GPUs up to `OPEN_RL_PLACEMENT_TIMEOUT` and is failed past it, and it may share a GPU with the first runtime unless the scheduler limits the seats per claim. `1` gives every job a runtime of its own. Unset or `0` puts every LoRA job on a base model on one runtime; the server refuses to start on any other value. |
| `OPEN_RL_AUTOMODEL_IMAGE` | `ghcr.io/openrl-dev/openrl/automodel:latest` | Worker image used when a client requests `openrl.trainer_backend=automodel`. |

For per-job multi-GPU settings (`openrl.trainer_backend`,
`openrl.trainer_device_count`, `openrl.trainer_cp`, `openrl.sampler_replicas`,
and `openrl.exclusive`) and their restrictions, see
[Multi-GPU Training and Sampling](multi-gpu.md). For opt-in FP32 master
weights in full fine-tuning (`openrl.master_dtype=float32`, default `bfloat16`)
and accelerator-scoped FFT host-memory overrides
(`OPEN_RL_FFT_TRAINER_GPU_HOST_MEMORY` / `OPEN_RL_FFT_TRAINER_TPU_HOST_MEMORY`),
see [FP32 Master Weights for FFT](fft-master-weights.md).

For local FFT subprocess mode, start `python -m accel_timeslicer.serve` before the
workers run. The local launcher tags each worker with a time-slice job id and
starts it in its own process group so the CUDA checkpoint backend can discover
the active GPU PIDs. Kubernetes deploys the equivalent process with the
`open-rl-accel-timeslicer` DaemonSet, which layers on top of the llm-d snapshot
backend by default for physical checkpoint/restore.

## vLLM variables

| Env var | Default | What it does |
| --- | --- | --- |
| `VLLM_ARCHITECTURE_OVERRIDE` | unset | Optional architecture override passed to the in-repo vLLM worker. Gemma 4 examples use `Gemma4ForCausalLM`. |
| `VLLM_ENABLE_MULTIMODAL` | `0` | By default the samplers pass `limit_mm_per_prompt={"image": 0, "video": 0}`. Text checkpoints published as `*ForConditionalGeneration` otherwise make vLLM reserve a multi-GiB encoder cache during startup that no OpenRL code path can use, which can OOM engine init. Gemma 4 samplers also load the text-only `Gemma4ForCausalLM`. Set to `1` to restore stock vLLM behaviour and keep the full model. |

## Client variables

| Env var | Default | What it does |
| --- | --- | --- |
| `TINKER_BASE_URL` | `http://127.0.0.1:23500` | Base URL used by example clients and scripts. |
| `TINKER_API_KEY` | `tml-dummy-key` | Passed through to the Tinker SDK. Local OpenRL does not enforce auth. |
| `HF_TOKEN` | unset | Required for gated Hugging Face models. `uv run hf auth login` is the easiest setup path. |
| `ENABLE_GCP_TRACE` | `0` | `1` exports OpenTelemetry traces to Google Cloud Trace. |
| `ENABLE_CONSOLE_TRACE` | `0` | `1` prints trace spans to stdout for debugging. |

## Choosing an accelerator

A client picks the accelerator for a model's workers with two settings,
`openrl.trainer_accel_prefs` and `openrl.sampler_accel_prefs`. Each takes a
single value, `gpu` or `tpu`, and defaults to `gpu`. Pass them in the model's
or session's `user_metadata` (`{"openrl.trainer_accel_prefs": "tpu"}`) or in
`TINKER_TAGS` (`TINKER_TAGS="openrl.trainer_accel_prefs=tpu"`). The values are
stored with the model when it is created and never change.

A model with no preference runs on GPU. On a cluster with both GPU and TPU
nodes a worker whose setting is `tpu` runs on a TPU node and every other
worker on a GPU node; the scheduler never places a worker on the other kind of
node. TPU and GPU LoRA jobs on the same base model get separate shared
runtimes (the TPU one is named `tpu-<base model>`), so they never share a
trainer or a sampler. A preference that no node can serve is not refused at
`create_model`: the Workload waits for placement, since the TPU pool may be
scaled to zero or still provisioning.

TPU workers run only in scheduler mode on Kubernetes. The API server refuses a
model that puts either worker of a full fine-tuning job on `tpu` unless
`openrl.exclusive=true`, since TPU workers cannot be parked by the time slicer,
and a `tpu` trainer with the `automodel` trainer backend. A full fine-tuning
model with a `tpu` sampler or a `torchtitan` trainer always syncs weights with
`openrl.weight_sync=full`: the TPU sampler reloads the whole checkpoint, since
sparse deltas cannot patch its transposed weights.

For models larger than one chip on a single TPU host, full fine-tuning runs on
the TorchTitan trainer backend (`openrl.trainer_backend=torchtitan`,
`openrl.trainer_device_count=<N>` with `N > 1`, `openrl.exclusive=true`, dense
Qwen3 sizes `0.6B`/`1.7B`/`4B`/`8B`/`14B`/`32B`), paired with a tensor-parallel
vLLM sampler (`openrl.sampler_device_count=<N>`). Both `trainer_device_count`
and `sampler_device_count` must match the exact chip count of an enrolled TPU
node shape. Multi-chip LoRA is refused on TPU (`openrl.trainer_backend=torchtitan`
and `openrl.sampler_device_count > 1` on TPU support full fine-tuning only).
Per-block `torch.compile` in TorchTitan is off by default; set
`OPEN_RL_TORCHTITAN_COMPILE=1` in the TPU worker ConfigMap to opt in.

A job's own trainer image can run on TPU if it includes
`torch_tpu`. The TPU trainer image sets torch_tpu's fused eager mode
(`TORCH_TPU_DEFER_AND_FUSE=1`), which runs a training step about twice as fast
as the default op-by-op mode and can be overridden via the TPU worker ConfigMap.
TPU worker pods keep the programs torch_tpu
compiles under `torchtpu-cache/` in `OPEN_RL_TMP_DIR`, so a trainer or sampler
that meets a shape an earlier pod compiled loads the program instead of
compiling it again. TPU samplers also share vLLM's compile cache under
`vllm-cache/`, like GPU samplers; `VLLM_DISABLE_COMPILE_CACHE=1` in the TPU
worker ConfigMap turns it off. A TPU sampler sizes vLLM's batch limits from
its chip's HBM as torch_tpu reports it, the way a GPU sampler sizes them from
its device memory.
Cluster setup, node pools and the per-model knobs are in
[OpenRL on GKE TPU nodes](setup/tpu-on-gke.md).

The TPU sampler image installs the released `vllm-torchtpu` wheel, which serves
both LoRA and full fine-tuning.

In scheduler mode these variables on the API server set up the worker pods:

| Env var | Default | What it does |
| --- | --- | --- |
| `OPEN_RL_TPU_TRAINER_IMAGE` | `ghcr.io/openrl-dev/openrl/tpu-trainer:latest` | Image for single-chip TPU trainer pods, built from `src/server/Dockerfile.tpu` (`--target trainer`). `k8s/deploy/base` pins it through the `open-rl-images` ConfigMap. |
| `OPEN_RL_TORCHTITAN_IMAGE` | `ghcr.io/openrl-dev/openrl/tpu-torchtitan-trainer:latest` | Image for multi-chip TPU full fine-tuning trainer pods (`openrl.trainer_backend=torchtitan`), built from `src/server/Dockerfile.tpu` (`--target torchtitan`). Pinned by `k8s/deploy/base`. |
| `OPEN_RL_TPU_SAMPLER_IMAGE` | `ghcr.io/openrl-dev/openrl/tpu-sampler:latest` | Image for TPU sampler pods (single-chip or tensor-parallel), built from `src/server/Dockerfile.tpu_sampler`, for both LoRA and full fine-tuning. Pinned by `k8s/deploy/base`. |
| `OPEN_RL_GPU_WORKER_ENV_CONFIGMAP` | unset | ConfigMap whose entries become env vars on GPU worker pods. |
| `OPEN_RL_TPU_WORKER_ENV_CONFIGMAP` | unset | ConfigMap whose entries become env vars on TPU worker pods: `VLLM_MAX_MODEL_LEN`, `VLLM_MAX_NUM_SEQS`, `OPEN_RL_TRAIN_TOKEN_BUDGET` and `VLLM_GPU_MEMORY_UTILIZATION` are the usual ones. Pods read it when they are created. |

## Kubernetes deployment

On Kubernetes the release bundles set these variables. The API server runs with
`REDIS_URL` and `OPEN_RL_WORKER_MANAGER=scheduler`; it creates a `Workload` for
each trainer and sampler, and the OpenRL scheduler starts their pods. The API
server writes each worker's environment into the `Workload`'s pod template, so
there are no worker deployments to configure by hand. Both release bundles
(`openrl-lora.yaml` and `openrl-fft.yaml`) carry the GPU and TPU worker image
variables from `k8s/deploy/base`, so the same deployment serves GPU-only,
TPU-only, and mixed GPU+TPU clusters.

### Queueing and gang scheduling (optional)

Kueue is optional: leave `OPEN_RL_KUEUE_QUEUE` unset and nodes without
`openrl.io/kueue=true` to run directly on `open-rl-scheduler`. To enable
cluster queueing and gang admission for dedicated RL runs, install Kueue, label
Kueue-managed DRA GPU and TPU nodes with `openrl.io/kueue=true`, and set
`OPEN_RL_KUEUE_QUEUE`. Queued device-plugin GPU nodes need no label. See [Kueue setup](setup/kueue.md) and
[the gang-scheduling design](designs/019-kueue-gang-scheduling.md).

| Env var | Default | What it does |
| --- | --- | --- |
| `OPEN_RL_KUEUE_QUEUE` | unset | Kueue `LocalQueue` name stamped as `spec.queueName` on `exclusive: true` Workloads. Active dedicated RL runs with `SAMPLING_BACKEND=vllm` also form a trainer+sampler `podGroup`. |
| `OPEN_RL_GPU_ALLOCATOR` | `dra` | How GPU workers get devices: `dra`, or `device-plugin` for whole GPUs with no time slicing. Set it on the API server and the scheduler. |
| `OPEN_RL_GPU_RESOURCE` | `nvidia.com/gpu` | Extended resource requested in `device-plugin` mode. Rejected in `dra` mode. |
| `OPEN_RL_GPU_MEMORY_LABEL` | unset | Scheduler only. Node label holding MiB per GPU, used to skip GPUs that are too small. Rejected in `dra` mode. |
| `OPEN_RL_PRIORITY_CLASS` | unset | Optional Kubernetes `PriorityClass` stamped as `spec.priorityClassName` on queued Workloads. |

## Sampling pools

Sampling goes through sampling pools. A pool serves one FFT job, one exclusive
LoRA job, or every shared LoRA job on one base model. Pending requests stay in a
Redis stream until a result is saved, so the Redis in `k8s/deploy/base` keeps an
append-only file on a persistent volume and never evicts keys.

A pool that one job owns runs vLLM in the sampler's own process when it has one
replica. A pool with two or more replicas (`openrl.sampler_replicas`), and every
pool that shared LoRA jobs use, runs `vllm serve` Workloads behind one CPU
Deployment, named after the pool, that runs the dispatcher, Envoy and the llm-d
endpoint picker (configured by the `open-rl-sampler-router` ConfigMap in
`k8s/deploy/base`). A shared pool grows to the most replicas any of its jobs asks
for. On one machine every pool has one replica, in process. See
[the sampling pools design](designs/017-sampling-pools.md).

| Env var | Default | What it does |
| --- | --- | --- |
| `OPEN_RL_DISPATCH_CONCURRENCY` | `256` | Requests one pool keeps in flight. |
| `OPEN_RL_SAMPLE_DEADLINE_SECONDS` | `3600` | How long a sampling request waits for a result before it fails. Set it on the API server. Worker pods and pool dispatchers get the same value. |
| `OPEN_RL_DISPATCHER_IMAGE` | the worker image | Image for each pool's dispatcher container. The release sets it to the API-server image, which carries the dispatcher without the GPU stack and pulls in seconds. |
| `OPEN_RL_ENVOY_IMAGE` | `docker.io/envoyproxy/envoy:distroless-v1.33.2` | Image for each routed pool's Envoy container. `k8s/deploy/base` sets it through the `open-rl-images` ConfigMap. |
| `OPEN_RL_EPP_IMAGE` | `ghcr.io/llm-d/llm-d-router-endpoint-picker:v0.11.0` | Image for each routed pool's llm-d endpoint-picker container. `k8s/deploy/base` sets it through the `open-rl-images` ConfigMap. |

## Default ports

OpenRL uses ports in the unallocated `23500–23509` range for its traffic between nodes. Other ports keep their usual values.

| Port | Component |
| --- | --- |
| `23500` | API server (`open-rl-api-server-service` Service, container, and local default) |
| `23501` | Sampling pool `vllm serve` HTTP endpoint on sampler pods, reached from the pool's dispatcher pod |

Sampling pools keep the sampler port they were created with. Before upgrading
a cluster from a release that served samplers on port `8000`, finish active
runs and delete their Workloads and sampling pools, so that every pool is
created again on the new port.

## Inspection API

The API server serves a read-only inventory of runs at
`/api/v1/inspect/inventory`, a run's logs at
`/api/v1/inspect/logs?run_id=<id>`, and the [cluster dashboard](dashboard.md) at
`/dashboard`. `/api/v1/inspect/activity` shows which
`Workload`s held which GPUs in a time window, and `/api/v1/inspect/query` reads
those GPUs' DCGM metrics. See `/docs` for their fields.

`placements` lists the `Workload`s that hold GPUs now, from their status in
Kubernetes. Each entry has the node, pod, GPU UUIDs, `placed_at` in Unix
seconds, and the `run_ids` the `Workload` serves. When the server releases a
run's workers, it also saves each `Workload`'s last placement to the Redis list
`open_rl:placements:<runtime>`. The list keeps the newest 200 records for seven
days.

Workers record each run's trainer ops, step count, request counts, samples and
failed samples in the API server's Redis for 7 days. Each worker also records
its own phase, GPU turns and settings.
`/api/v1/inspect/runs/<id>/steps?last=&fields=` returns the run's trainer ops
grouped by step, with their counts, failures, time and metrics.

`/api/v1/inspect/runs` returns each live run in one line, and `?ended=true`
adds ended runs. `/api/v1/inspect/runs/<id>/summary` and
`/api/v1/inspect/sessions/<id>/summary` return the facts recorded about one run
or one client session, such as its pace, goodput, unanswered requests, failures
and SDK errors. See `/docs` for their fields.

| Env var | Default | What it does |
| --- | --- | --- |
| `OPEN_RL_LOG_STORE` | unset | Where it reads logs. Unset turns log reads off. `cloud-logging` reads Cloud Logging in the project of the server's Google credentials. `cloud-logging:<resource>` reads that Cloud Logging resource instead, such as `projects/<project>/locations/global/buckets/<bucket>/views/<view>`. `loki:<url>` reads the Loki that serves its HTTP API at `<url>`, such as `loki:http://loki-gateway.monitoring`; see [Logs in Loki](#logs-in-loki). |
| `OPEN_RL_LOKI_TENANT` | unset | The tenant the API server reads Loki as, sent as the `X-Scope-OrgID` header. Set it when Loki runs with `auth_enabled: true`. |
| `OPEN_RL_PROMETHEUS_URL` | unset | A Prometheus-compatible query endpoint with the DCGM exporter's metrics, such as an in-cluster Managed Service for Prometheus frontend at `http://gmp-frontend:9090`. Unset turns metric reads off. |

To read a run's client logs with `pod=client`, set the session tag
`openrl.client_log_id=<id>`. Ship the client's logs to the same store with the
label `openrl_client=<id>`. For a client pod, that is a pod label.

A bucket view only shows client logs when that bucket's sink routes them in, so
plain `cloud-logging` is the simplest choice when clients run outside the cluster.

### Metrics and logs on GKE

GPU metrics come from an NVIDIA DCGM exporter, which the release bundles leave
out because it is a privileged DaemonSet. GKE's managed DCGM exporter skips node
pools created with `gpu-driver-version=disabled`, as the setup guides do, so
those nodes report no GPU metrics until you add ours:

```bash
kubectl apply --server-side -f https://github.com/openrl-dev/openrl/releases/latest/download/openrl-dcgm.yaml
```

From a checkout, run `kubectl apply --server-side -k k8s/deploy/dcgm`.

The inspection API reads GPU metrics from the Prometheus-compatible endpoint in
`OPEN_RL_PROMETHEUS_URL`, such as the in-cluster Managed Service for Prometheus
frontend. It reads Cloud Logging as the API server's Kubernetes ServiceAccount,
`open-rl-sa`, through Workload Identity. Enable Workload Identity when you
create the cluster (`--workload-pool=<project>.svc.id.goog`). Enabling it on an
existing cluster replaces its nodes.

```bash
PRINCIPAL=principal://iam.googleapis.com/projects/<number>/locations/global/workloadIdentityPools/<project>.svc.id.goog/subject/ns/openrl-system/sa/open-rl-sa
gcloud projects add-iam-policy-binding <project> --role=roles/logging.viewer --member="$PRINCIPAL"
```

Grant `roles/monitoring.viewer` the same way only if `OPEN_RL_PROMETHEUS_URL`
is Cloud Monitoring's own Prometheus API.

`<number>` is the project number. If you read logs through a log bucket view,
also grant `roles/logging.viewAccessor` on that view.

### Logs in Loki

With `OPEN_RL_LOG_STORE=loki:<url>`, the inspection API reads a run's worker
logs by the `namespace` and `pod` labels, and its client's logs by the
`openrl_client` label. The Kubernetes configurations of Grafana Alloy and
Promtail set `namespace` and `pod`. Their `cri` stage sets `stream`, which gives
a line its severity the way GKE does: a stdout line is `INFO`, and a stderr line
takes the level it prints, or `ERROR`. Lines without `stream` have severity
`UNKNOWN`.

A client pod's `openrl_client` label reaches Loki only if the shipper copies it,
for example with a relabel rule from `__meta_kubernetes_pod_label_openrl_client`
to `openrl_client`. A search (`q`) matches anywhere in a line, in any case.

The logs endpoint returns `OPEN_RL_LOG_STORE` in its responses, so keep
credentials out of the URL.
