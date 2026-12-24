# GKE Setup Guide

This guide describes how to create a minimal GKE Standard cluster to run OpenRL workloads. It installs the OpenRL API server, the scheduler, Redis, and a shared Filestore PVC into the `openrl-system` namespace. Trainer and sampler workers are not deployed up front: the API server asks the scheduler for one when a client creates a model, and the scheduler places it on a GPU through a DRA `ResourceClaim`.

## Shape

| Component | Minimum used here | Why |
| --- | --- | --- |
| GKE version | `1.35` or newer | Required for [DRA for GPUs](https://docs.cloud.google.com/kubernetes-engine/docs/how-to/set-up-dra). |
| CPU node pool | `1 x e2-standard-4` | API server, scheduler, Redis, system pods. |
| GPU node pool | `1 x g2-standard-24` | Two NVIDIA L4 GPUs. LoRA trainer and sampler workers each need their own GPU. |
| Shared storage | `1Ti standard-rwx` Filestore PVC | Shared adapter snapshots, checkpoints, and Hugging Face cache. |
| Server images | one API server image, one worker image | Trainer and sampler workers share the worker image. |

Google references:

- GKE DRA for GPUs: https://docs.cloud.google.com/kubernetes-engine/docs/how-to/set-up-dra
- G2 / NVIDIA L4 machine specs: https://docs.cloud.google.com/compute/docs/gpus#g2-vms
- Filestore CSI driver and `standard-rwx`: https://docs.cloud.google.com/filestore/docs/csi-driver

## 1. Set Variables

Choose a region and zone that have L4 capacity and quota.

```bash
export PROJECT_ID="$(gcloud config get-value project)"
export REGION="us-central1"
export ZONE="us-central1-a"
export CLUSTER="open-rl-ttsql"
```

Optional quota/capacity sanity check:

```bash
gcloud compute accelerator-types list \
  --filter="zone:(${ZONE}) AND name:nvidia-l4"
```

## 2. Create the Cluster

Enable the APIs used by this guide:

```bash
gcloud services enable \
  compute.googleapis.com \
  container.googleapis.com \
  file.googleapis.com
```

Create the GKE Standard cluster with a small CPU node pool. DRA for GPUs needs GKE 1.35 or newer; add `--cluster-version` if the release channel default is older:

```bash
gcloud container clusters create "${CLUSTER}" \
  --location="${REGION}" \
  --node-locations="${ZONE}" \
  --release-channel=regular \
  --machine-type=e2-standard-4 \
  --num-nodes=1 \
  --disk-size=100
```

Enable the managed Filestore CSI driver:

```bash
gcloud container clusters update "${CLUSTER}" \
  --location="${REGION}" \
  --update-addons=GcpFilestoreCsiDriver=ENABLED
```

> [!TIP]
> **Custom VPC Networks:** If your GCP project does not have a `default` VPC network, GKE's pre-provisioned Filestore StorageClasses will fail to provision. You will need to create a custom `StorageClass` that explicitly specifies your network (e.g., `network: your-vpc-name`) and update the PVC manifest to reference it.

Add a GPU node pool. Workers get their GPUs through DRA `ResourceClaim`s instead of the GKE device plugin, so the pool disables the default device plugin and the automatic driver install. The `openrl.io/enabled=true` label opts the nodes in to the OpenRL scheduler. A node with no `openrl.io/trainer` or `openrl.io/sampler` label accepts both roles, so both workers can land on this node, each on its own GPU.

```bash
gcloud container node-pools create open-rl-l4 \
  --cluster="${CLUSTER}" \
  --location="${REGION}" \
  --node-locations="${ZONE}" \
  --machine-type=g2-standard-24 \
  --accelerator=type=nvidia-l4,count=2,gpu-driver-version=disabled \
  --node-labels=openrl.io/enabled=true,gke-no-default-nvidia-gpu-device-plugin=true,nvidia.com/gpu.present=true \
  --image-type=COS_CONTAINERD \
  --num-nodes=1 \
  --disk-size=200
```

<details>
<summary><b>Multi-GPU node pool (8 × H100 for Harvey LAB and large models)</b></summary>

For multi-GPU training and sampling (for example, the 4-GPU Automodel CP4 trainer
plus 4 vLLM samplers used by [Harvey LAB RL](harvey-lab-on-gke.md)), create an
8-GPU node pool with the same DRA labels and `gpu-driver-version=disabled`:

```bash
gcloud container node-pools create open-rl-h100 \
  --cluster="${CLUSTER}" \
  --location="${REGION}" \
  --node-locations="${ZONE}" \
  --machine-type=a3-highgpu-8g \
  --accelerator=type=nvidia-h100-80gb,count=8,gpu-driver-version=disabled \
  --node-labels=openrl.io/enabled=true,gke-no-default-nvidia-gpu-device-plugin=true,nvidia.com/gpu.present=true \
  --image-type=COS_CONTAINERD \
  --num-nodes=1 \
  --disk-size=200
```

See [Multi-GPU Training and Sampling](../multi-gpu.md) for the `TINKER_TAGS`
settings, layouts, and exclusivity rules.

</details>

Connect `kubectl`:

```bash
gcloud container clusters get-credentials "${CLUSTER}" --location="${REGION}"
```

Install two drivers:

- **The NVIDIA GPU driver**, the kernel driver and CUDA libraries on the node. GKE normally installs it, but the pool above turns that off (`gpu-driver-version=disabled`) as the GKE DRA setup requires, so install it with Google's installer DaemonSet. The `latest` installer also provides the CUDA checkpoint support the FFT bundle needs.
- **The NVIDIA DRA driver**, a Kubernetes add-on (Helm v3). It replaces the GKE device plugin, which exposes GPUs as an `nvidia.com/gpu` count. Instead, it publishes each GPU as a `ResourceSlice` with its model and memory, and allocates GPUs to `ResourceClaim`s of DeviceClass `gpu.nvidia.com`. The OpenRL scheduler places every worker by creating such a claim, so without this driver no worker is ever placed. The chart refuses to install with GPU allocation on (its default) unless you also set `gpuResourcesEnabledOverride=true`. Keep allocation on: the chart's alternative, `resources.gpus.enabled=false`, publishes no GPUs.

```bash
kubectl apply -f https://raw.githubusercontent.com/GoogleCloudPlatform/container-engine-accelerators/master/nvidia-driver-installer/cos/daemonset-preloaded-latest.yaml

helm install dra-driver-nvidia-gpu oci://registry.k8s.io/dra-driver-nvidia/charts/dra-driver-nvidia-gpu \
  --version="0.5.1" --create-namespace --namespace nvidia-dra-driver-gpu \
  --set nvidiaDriverRoot="/home/kubernetes/bin/nvidia/" \
  --set gpuResourcesEnabledOverride=true
```

The chart moved from NVIDIA's NGC repository to `kubernetes-sigs`. If the cluster still runs the old one, stop the OpenRL jobs and run `helm uninstall nvidia-dra-driver-gpu -n nvidia-dra-driver-gpu` before installing this one, since both create the same DeviceClasses.

Check that the GPU node has a `ResourceSlice` from driver `gpu.nvidia.com` listing both GPUs:

```bash
kubectl get resourceslices
```

## 3. Deploy OpenRL

Apply **only one** of the following release bundles. Both install the same API server, scheduler, Redis, and shared PVC into `openrl-system`. Server-side apply is required because the Workload CRD exceeds the client-side apply annotation limit.

*   **Option A: LoRA.** Trainer and sampler workers each get a GPU of their own.
    ```bash
    kubectl apply --server-side -f https://github.com/openrl-dev/openrl/releases/latest/download/openrl-lora.yaml
    ```

*   **Option B: LoRA and full fine-tuning (FFT).** Adds FFT workers, which can share a GPU with other FFT workers, and two DaemonSets that coordinate that sharing on each GPU node: the accelerator time-slicer and the llm-d snapshot agent.
    ```bash
    kubectl apply --server-side -f https://github.com/openrl-dev/openrl/releases/latest/download/openrl-fft.yaml
    ```
    The DaemonSets run privileged, with host PID and host network, and schedule onto nodes labeled `nvidia.com/gpu.present=true` (set on the pool above). The snapshot agent checkpoints CUDA processes and needs NVIDIA driver r570 or newer, which the `latest` driver installer above provides. FFT workers never share a GPU with a LoRA worker. See [GKE FFT Time-Slice Setup](gke-fft-timeslice.md) for how the sharing works.

Replace `latest/download` with `download/<tag>` to pin a specific version. See [OpenRL on an existing DRA cluster](lora-dra.md) for what each bundle installs, for using gated Hugging Face models, and for using storage other than Filestore.

To track unreleased code on `main` instead, render the overlay from a checkout, `k8s/deploy/lora` or `k8s/deploy/fft`:

```bash
make render OVERLAY=k8s/deploy/lora VERSION=latest | kubectl apply --server-side -f -
```

Wait for the shared storage (PVC) to be bound:

```bash
kubectl -n openrl-system wait --for=jsonpath='{.status.phase}'=Bound pvc/open-rl-shared-pvc --timeout=5m
```

Wait for the deployments to become ready:

```bash
kubectl -n openrl-system rollout status deploy/redis-store
kubectl -n openrl-system rollout status deploy/open-rl-scheduler
kubectl -n openrl-system rollout status deploy/open-rl-api-server
```

With Option B, also wait for the DaemonSets:

```bash
kubectl -n openrl-system rollout status daemonset/open-rl-accel-timeslicer
kubectl -n openrl-system rollout status daemonset/snapshot-agent
```

Useful logs:

```bash
kubectl -n openrl-system logs deploy/open-rl-api-server -f
kubectl -n openrl-system logs deploy/open-rl-scheduler -f
```

Worker pods appear once a client creates a model. Inspect them and their GPU allocations with:

```bash
kubectl -n openrl-system get workloads,resourceclaims,pods
```

GPU metrics are a separate install. GKE's managed DCGM exporter skips this pool because the pool disables GKE's driver install, so add the OpenRL exporter if you want GPU utilization and memory in Cloud Monitoring or the inspection API. It runs as a privileged DaemonSet:

```bash
kubectl apply --server-side -f https://github.com/openrl-dev/openrl/releases/latest/download/openrl-dcgm.yaml
```

Kueue is not required for this setup. If you want cluster queueing and gang admission for multi-pod RL runs, see [Gang Scheduling with Kueue](kueue.md).

## 4. Port-Forward the API server

To access the API server from your local machine:

```bash
kubectl -n openrl-system port-forward svc/open-rl-api-server-service 23500:23500
```

Smoke test:

```bash
curl http://127.0.0.1:23500/api/v1/healthz
curl http://127.0.0.1:23500/api/v1/get_server_capabilities
```

The OpenRL server is now available at `http://127.0.0.1:23500`.

## Shared Clusters

On a cluster other teams use, anyone with the `edit` role in a namespace can claim this pool's GPUs through DRA. If only OpenRL should use the pool, reserve NVIDIA GPU claims for `openrl-system` with an admission policy. This needs Kubernetes 1.34 or newer:

```bash
kubectl apply -f https://raw.githubusercontent.com/openrl-dev/openrl/main/k8s/deploy/shared-cluster/restrict-gpu-claims.yaml
```

Kubernetes now refuses a new `ResourceClaim` or `ResourceClaimTemplate` for an NVIDIA GPU in any other namespace. Claims that already exist keep working until they are deleted. If teams are meant to share the pool, use [Kueue](kueue.md) instead, since this policy blocks their claims.

## 5. Clean Up

Delete the cluster:

```bash
gcloud container clusters delete "${CLUSTER}" --location="${REGION}"
```
