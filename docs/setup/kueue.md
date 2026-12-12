# Gang Scheduling with Kueue (Optional)

Kueue is **optional**. If you do not install Kueue, leave `OPEN_RL_KUEUE_QUEUE` unset and leave `openrl.io/kueue=true` off your nodes; OpenRL works out of the box with `open-rl-scheduler` alone.

> **GPU-only for now:** TPU clusters and mixed GPU/TPU clusters are not supported with Kueue yet. Setting `OPEN_RL_KUEUE_QUEUE` currently breaks TPU workloads until TPU support on the Kueue path is wired and validated.

Enable Kueue when you want cluster-level queueing, priority ordering, or all-or-nothing gang admission for multi-pod GPU jobs (such as a dedicated RL trainer and its vLLM samplers). See [Design 019](../designs/019-kueue-gang-scheduling.md) for the full design.

## 1. Install Kueue

Follow the [Kueue installation guide](https://kueue.sigs.k8s.io/docs/installation/) (tested with Kueue v0.21+ on Kubernetes 1.34+ with GA DRA).

In Kueue's `kueue-manager-config` ConfigMap (`controller_manager_config.yaml`), enable the `pod` integration, make sure `managedJobsNamespaceSelector` includes `openrl-system`, and map NVIDIA's DRA `DeviceClass` (`gpu.nvidia.com`) to a logical resource name so Kueue can account `ResourceClaimTemplate` GPUs (with the `KueueDRAIntegration` feature gate enabled on Kueue v0.18+, previously `DynamicResourceAllocation`):

```yaml
integrations:
  frameworks:
    - "pod"
resources:
  deviceClassMappings:
    - name: nvidia.com/gpu
      deviceClassNames:
        - gpu.nvidia.com
```

If you edit this ConfigMap on a running cluster, restart the manager so it loads the change:

```bash
kubectl -n kueue-system rollout restart deployment/kueue-controller-manager
```

Keep Kueue's default `manageJobsWithoutQueueName: false` so non-queued pods (including shared 1-GPU FFT) bypass Kueue completely. If `openrl-system` is excluded by `managedJobsNamespaceSelector`, Kueue silently ignores OpenRL pods instead of gating them.

## 2. Label Kueue-Managed Nodes

`open-rl-scheduler` splits nodes strictly on `openrl.io/kueue=true`:

- **Kueue-only cluster (exclusive workloads only):** label all OpenRL GPU nodes with `openrl.io/enabled=true` and `openrl.io/kueue=true`, and set `OPEN_RL_ENABLE_FFT=false` on the API server if you only run LoRA. Shared 1-GPU FFT stays off-queue and has no eligible node here; use the mixed-cluster layout below if you need shared FFT.
- **Mixed cluster (Kueue + time-sliced shared 1-GPU FFT):** label the Kueue node pool with `openrl.io/enabled=true` and `openrl.io/kueue=true`, and leave the shared-FFT pool with only `openrl.io/enabled=true`.

```bash
kubectl label node <kueue-gpu-node> openrl.io/enabled=true openrl.io/kueue=true
```

Queued pods require `openrl.io/kueue In ["true"]`; non-queued pods require `openrl.io/kueue NotIn ["true"]`. Both fail closed as `Pending` if their pool has no matching nodes.

## 3. Create Kueue Quota Objects

Size `ClusterQueue` `nominalQuota` to match only the resources on `openrl.io/kueue=true` nodes so Kueue ignores unlabeled shared-FFT nodes. Include `cpu` and `memory` alongside `nvidia.com/gpu` because OpenRL worker pods request all three (omitting `cpu` or `memory` fails admission with `NoMatchingFlavor`). Kueue v0.21 removed `v1beta1`, so use `kueue.x-k8s.io/v1beta2` (older Kueue releases before v0.14 use `v1beta1`):

```yaml
apiVersion: kueue.x-k8s.io/v1beta2
kind: ResourceFlavor
metadata:
  name: kueue-gpu-pool
spec:
  nodeLabels:
    openrl.io/kueue: "true"
---
apiVersion: kueue.x-k8s.io/v1beta2
kind: ClusterQueue
metadata:
  name: openrl-cq
spec:
  namespaceSelector: {}
  resourceGroups:
    - coveredResources: ["cpu", "memory", "nvidia.com/gpu"]
      flavors:
        - name: kueue-gpu-pool
          resources:
            - name: "cpu"
              nominalQuota: "64"
            - name: "memory"
              nominalQuota: "512Gi"
            - name: "nvidia.com/gpu"
              nominalQuota: "8"
---
apiVersion: kueue.x-k8s.io/v1beta2
kind: LocalQueue
metadata:
  name: gang-lq
  namespace: openrl-system
spec:
  clusterQueue: openrl-cq
```

## 4. Point the API Server at the LocalQueue

Set `OPEN_RL_KUEUE_QUEUE` (and optionally `OPEN_RL_PRIORITY_CLASS`) on `deploy/open-rl-api-server`:

```bash
kubectl -n openrl-system set env deploy/open-rl-api-server OPEN_RL_KUEUE_QUEUE=gang-lq
```

With `OPEN_RL_KUEUE_QUEUE` set, all `exclusive: true` Workloads route through `gang-lq`, and active dedicated RL runs (`openrl.recipe=rl` with `openrl.exclusive=true`) group their trainer and vLLM samplers into one Kueue `PodGroup`. Shared LoRA runtimes, SFT jobs, and post-training eval samplers run as standalone queued pods; shared 1-GPU FFT stays off-queue on the unlabeled pool.

## 5. Verify

```bash
kubectl -n openrl-system get workloads,pods,localqueues
kubectl -n openrl-system get workloads.openrl.io -o custom-columns=NAME:.metadata.name,PHASE:.status.phase,REASON:.status.reason
kubectl get clusterqueues
kubectl -n openrl-system get workloads.kueue.x-k8s.io
```

Queued pods waiting for quota show `Pending` with reason `SchedulingGated` on the OpenRL `Workload` until Kueue admits the full gang.
