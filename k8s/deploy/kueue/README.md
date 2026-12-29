# Admission with Kueue and GPU device plugins

Use this overlay when your cluster already manages whole GPUs through Kueue and
a Kubernetes device plugin (`nvidia.com/gpu`), without a dedicated DRA node
pool. OpenRL places workers through a single configured `LocalQueue`, either
in its own namespace borrowing idle GPUs from a shared Cohort or inside a
specific team's namespace using that team's fixed quota. OpenRL does not
authenticate team membership or accept a queue name from client metadata.

## LoRA in a new namespace

The `openrl-lora-kueue.yaml` release bundle creates `openrl-system` and the
`open-rl-shared-pvc` claim (1 TiB, `standard-rwx`). It uses the GPU device
plugin and leaves full fine-tuning off. If your platform already manages the
namespace and shared claim, use the [existing overlay](kustomization.yaml) below.

Enable Kueue's plain Pod integration and provide a `LocalQueue` named
`openrl-lq` in `openrl-system` before submitting jobs. The bundle does not
create queues or set quotas. To use a different queue, set
`OPEN_RL_KUEUE_QUEUE` in the [LoRA overlay](../lora-kueue/kustomization.yaml)
and run `make render OVERLAY=k8s/deploy/lora-kueue VERSION=<tag>`.

## Configure an installation

1. Enable [Kueue's plain Pod integration](https://kueue.sigs.k8s.io/docs/tasks/run/plain_pods/)
   for the target namespace. Scope queueing to pods labeled with
   `kueue.x-k8s.io/queue-name` (`manageJobsWithoutQueueName: false`) so Redis,
   the scheduler, the API server, and CPU dispatchers start without waiting on
   a queue. If the namespace also has a `LocalQueue` literally named `default`,
   Kueue v0.21 attaches it and suspends unqueued pods anyway; add a
   `podSelector` matching `kueue.x-k8s.io/queue-name` when `default` exists.
2. Pre-create the target namespace, `open-rl-shared-pvc` (ReadWriteMany), and
   the `LocalQueue`. This overlay intentionally excludes the `Namespace` object
   so `kubectl delete -k` never deletes a shared or team namespace.
3. In [kustomization.yaml](kustomization.yaml), set `namespace` and
   `OPEN_RL_KUEUE_QUEUE` to the target namespace and `LocalQueue`. The API
   server stamps the queue on each Workload, and the scheduler rejects missing
   or mismatched queues. Keep the hashed ConfigMap reference on both
   deployments so config changes roll both pods. Edit or copy the file itself:
   a child overlay that changes the namespace does not update the namespace in
   the `ClusterRoleBinding`.
4. Keep `OPEN_RL_GPU_ALLOCATOR=device-plugin` (the default outside this
   overlay is `dra`). The extended resource defaults to `nvidia.com/gpu`; set
   the optional `OPEN_RL_GPU_RESOURCE` override only if your device plugin
   advertises a different resource name covered by the `ClusterQueue`. Queued
   GPU pods need no `openrl.io/*` node labels.
5. For queues with multiple GPU sizes, uncomment and set
   `OPEN_RL_GPU_MEMORY_LABEL` (for example `nvidia.com/gpu.memory`) and publish
   that label on **every GPU ResourceFlavor and its nodes** using the same
   integer MiB value, based on the smallest GPU on the node. It is commented
   out by default in this overlay so standard GKE GPU pools (without NVIDIA GPU
   Feature Discovery) and homogeneous queues schedule without extra flavor
   labels. When enabled, the scheduler requires at least the estimated memory
   on each device; Kueue can ignore an affinity key missing from a flavor and
   reserve quota for a pool where Kubernetes cannot bind the pod. Order flavors
   from smallest to largest to prefer a tight fit when quota is available. Note
   that `estimator.py` rounds `accelerator.memory` up to whole `Gi`, while GPU
   Feature Discovery reports usable MiB slightly below marketing GiB (for
   example L4 `23034`, H100 `81559`, and H200 `143771`), so an estimate at the
   boundary (such as `80Gi`, which requires `> 81919`) skips an H100 labeled
   `81559`. Plugin mode skips reading live GPU nodes and static
   accelerator-name tables so queued jobs work with scale-from-zero.
6. Render with `kubectl kustomize k8s/deploy/kueue` and deploy with
   `kubectl apply --server-side -k k8s/deploy/kueue`. The overlay includes
   shared OpenRL CRDs, a read-only node `ClusterRole`, and a per-namespace
   `ClusterRoleBinding`. Every installation re-applies those CRDs, so keep
   versions aligned and do not apply an older overlay into a second namespace.
   Do not run `kubectl delete -k k8s/deploy/kueue` when multiple installations
   share a cluster, because it deletes the shared cluster-scoped CRDs and
   `ClusterRole`; delete only that installation's namespaced resources and
   per-namespace `ClusterRoleBinding`. The base overlay sets
   `OPEN_RL_PLACEMENT_TIMEOUT=0`, so a pod admitted to a flavor it cannot bind
   stays pending and holds quota until its `Workload` is deleted. With a finite
   timeout, the scheduler fails unplaced trainers and gang members and deletes
   their pods. Kueue releases a gang's quota once every member has stopped.

Before switching an installation from DRA to the device plugin, let its running
jobs finish or stop them. The scheduler does not read DRA allocations in
device-plugin mode.

## Tainted GPU pools

Platforms often taint a GPU pool so that only certain pods can run there.
OpenRL workers tolerate `nvidia.com/gpu`. For any other taint, list the
toleration on the pool's `ResourceFlavor`, and Kueue adds it to every pod it
admits to that flavor:

```yaml
apiVersion: kueue.x-k8s.io/v1beta2
kind: ResourceFlavor
metadata: {name: openrl-gpu}
spec:
  nodeLabels: {cloud.google.com/gke-nodepool: openrl-gpu}
  tolerations:
    - key: openrl.io/dedicated
      operator: Exists
      effect: NoSchedule
```

Every job admitted to the flavor gets the toleration, whichever team it comes
from. To keep the pool for OpenRL, list this flavor only in OpenRL's
`ClusterQueue`. GKE's device plugin runs on nodes with any taint. Other
DaemonSets the nodes need, such as a metrics exporter, must tolerate it
themselves.

## Quota examples

A `LocalQueue` forwards jobs into a `ClusterQueue` backed by a `ResourceFlavor`
for your existing GPU node pool. Kueue rejects a pod with `NoMatchingFlavor` if
any requested resource is absent from `coveredResources` (unless excluded in
Kueue's config). OpenRL worker pods always request host `memory`, and a
`LimitRange` can add `cpu`, so include `cpu` and `memory` headroom alongside
`nvidia.com/gpu`.

### Shared Cohort borrowing (zero dedicated GPUs for OpenRL)

OpenRL runs in `openrl-system` with `nominalQuota: "0"` and borrows idle GPUs
from teams in the same `Cohort`. Configure reclamation and priority on the
lending queues if teams need to preempt borrowers. Borrowing limits apply per
flavor. Replace the example MiB values with the actual node label values.

```yaml
apiVersion: kueue.x-k8s.io/v1beta2
kind: ResourceFlavor
metadata: {name: gpu-small}
spec:
  nodeLabels: {nvidia.com/gpu.memory: "24576"}
---
apiVersion: kueue.x-k8s.io/v1beta2
kind: ResourceFlavor
metadata: {name: gpu-large}
spec:
  nodeLabels: {nvidia.com/gpu.memory: "81920"}
---
apiVersion: kueue.x-k8s.io/v1beta2
kind: Cohort
metadata: {name: gpu-cohort}
---
apiVersion: kueue.x-k8s.io/v1beta2
kind: ClusterQueue
metadata: {name: openrl-cq}
spec:
  namespaceSelector:
    matchLabels: {kubernetes.io/metadata.name: openrl-system}
  cohortName: gpu-cohort
  preemption:
    reclaimWithinCohort: Never
  resourceGroups:
    - coveredResources: ["cpu", "memory", "nvidia.com/gpu"]
      flavors:
        - name: gpu-small
          resources:
            - name: "cpu"
              nominalQuota: "0"
            - name: "memory"
              nominalQuota: "0Gi"
            - name: "nvidia.com/gpu"
              nominalQuota: "0"
              borrowingLimit: "4"
        - name: gpu-large
          resources:
            - name: "cpu"
              nominalQuota: "0"
            - name: "memory"
              nominalQuota: "0Gi"
            - name: "nvidia.com/gpu"
              nominalQuota: "0"
              borrowingLimit: "4"
---
apiVersion: kueue.x-k8s.io/v1beta2
kind: LocalQueue
metadata: {name: openrl-lq, namespace: openrl-system}
spec: {clusterQueue: openrl-cq}
```

### Fixed team quota

To deploy one OpenRL stack inside an existing team namespace (`team-a`), point
`namespace` and `OPEN_RL_KUEUE_QUEUE` in `kustomization.yaml` at that team's
existing `LocalQueue` (for example `training`), whose `ClusterQueue` enforces
the team's GPU budget.

### Mixed GPU and TPU installations

TPUs need live nodes with `openrl.io/enabled=true` and `openrl.io/kueue=true`.
Move `["cpu", "memory"]` into its own neutral `resourceGroups` entry (sized for
both GPU and TPU pools, with no GPU-only `nodeLabels`) and place
`nvidia.com/gpu` and `google.com/tpu` in separate `resourceGroups` entries,
including on lending queues when borrowing. Otherwise TPU pods draw host memory
from a GPU flavor and inherit its `nvidia.com/gpu.memory` node selector (see
[docs/setup/kueue.md](../../../docs/setup/kueue.md)). Before choosing a whole TPU
node, the scheduler counts host memory reserved by pods on each candidate TPU
node. For mixed installations only, grant the shared control-plane service
account cluster-wide pod listing. Substitute the installation namespace below.

```sh
kubectl create clusterrole openrl-tpu-pod-reader --resource=pods --verb=list
kubectl create clusterrolebinding openrl-tpu-pod-reader-openrl-system \
  --clusterrole=openrl-tpu-pod-reader --serviceaccount=openrl-system:open-rl-sa
```

## Check admission

For a dedicated RL job, set `openrl.recipe=rl`, `openrl.exclusive=true`, and
`openrl.sampler_replicas=2` in client metadata. With a one-GPU trainer this
creates a three-pod `PodGroup` requesting three GPUs together. On a four-GPU
quota without borrowing, the first group admits and a second identical group
waits with all three pods gated until quota frees.

```sh
kubectl -n openrl-system get workloads.openrl.io
kubectl -n openrl-system get workloads.kueue.x-k8s.io
kubectl -n openrl-system get pods -l kueue.x-k8s.io/queue-name=openrl-lq \
  -L kueue.x-k8s.io/pod-group-name,kueue.x-k8s.io/managed
kubectl -n openrl-system describe localqueue openrl-lq
```

If pods stay gated without a Kueue `Workload`, check the pod webhook, namespace
selector, and managed label. OpenRL creates queued plugin pods with the
`kueue.x-k8s.io/admission` gate even when the webhook skips them so jobs fail
closed rather than bypassing quota.

To check memory selection, use a test queue with idle quota on two GPU sizes.
The probe requests the smaller size and then one MiB more. It checks the
admitted node selector, holds a separate scheduling gate to prevent binding,
and deletes each test Workload. It briefly reserves queue quota.

```sh
KUEUE_MEMORY_TEST_QUEUE=openrl-lq KUEUE_NAMESPACE=openrl-system \
  uv --project examples run --extra test pytest -o addopts= -c pyproject.toml \
  tests/e2e/test_kueue.py::test_plugin_memory_admission
```

* Full fine-tuning defaults to dedicated GPUs in plugin mode. Explicit
  `openrl.exclusive=false` is rejected. GPU time slicing requires DRA.
* Shared LoRA runtimes use one quota request per worker pod and can serve many
  adapters. Use `openrl.exclusive=true` for gang admission on RL jobs.
* Device plugins expose counts only, so Workload status reports node, count,
  and requested memory per device. The dashboard counts placed GPUs even
  when it cannot attribute per-device DCGM metrics to a worker.
