# Admission with Kueue and GPU device plugins

Use this overlay when your cluster already manages whole GPUs through Kueue and
a Kubernetes device plugin (`nvidia.com/gpu`), without a dedicated DRA node
pool. OpenRL places workers through a single configured `LocalQueue`, either
in its own namespace borrowing idle GPUs from a shared Cohort or inside a
specific team's namespace using that team's fixed quota. OpenRL does not
authenticate team membership or accept a queue name from client metadata.

## Configure an installation

1. Enable [Kueue's plain Pod integration](https://kueue.sigs.k8s.io/docs/tasks/run/plain_pods/)
   for the target namespace. Scope queueing to pods labeled with
   `kueue.x-k8s.io/queue-name` (`manageJobsWithoutQueueName: false`) so Redis,
   the scheduler, the API server, and CPU dispatchers start without waiting on
   a queue.
2. Pre-create the target namespace, `open-rl-shared-pvc` (ReadWriteMany), and
   the `LocalQueue`. This overlay intentionally excludes the `Namespace` object
   so `kubectl delete -k` never deletes a shared or team namespace.
3. In [kustomization.yaml](kustomization.yaml), set `namespace` and
   `OPEN_RL_KUEUE_QUEUE` to the target namespace and `LocalQueue`. The API
   server stamps the queue on each Workload, and the scheduler rejects missing
   or mismatched queues. Keep the hashed ConfigMap reference on both
   deployments so config changes roll both pods.
4. Set `OPEN_RL_GPU_RESOURCE` to the extended resource advertised by the GPU
   device plugin and covered by the `ClusterQueue` (typically `nvidia.com/gpu`).
   Queued device-plugin pods omit `openrl.io/*` node affinity so Kueue's
   `ResourceFlavor` selects the GPU pool directly with no extra node labels.
   If your cluster publishes numeric per-GPU memory labels (for example
   `nvidia.com/gpu.memory` via NVIDIA GPU Feature Discovery), you may optionally
   set `OPEN_RL_GPU_MEMORY_LABEL` on the scheduler to enforce the estimator's
   memory floor via node affinity.
5. Render with `kubectl kustomize k8s/deploy/kueue` and deploy with
   `kubectl apply --server-side -k k8s/deploy/kueue`. The overlay includes
   shared OpenRL CRDs, a read-only node `ClusterRole`, and a per-namespace
   `ClusterRoleBinding`. Keep the shared CRDs and `ClusterRole` when removing
   one installation.

## Quota examples

A `LocalQueue` forwards jobs into a `ClusterQueue` backed by a `ResourceFlavor`
for your existing GPU node pool. If your `ClusterQueue` also covers host `cpu`
and `memory`, include headroom for OpenRL's estimated host requests alongside
`nvidia.com/gpu`.

### Shared Cohort borrowing (zero dedicated GPUs for OpenRL)

OpenRL runs in `openrl-system` with `nominalQuota: "0"` and borrows idle GPUs
from teams in the same `Cohort`, yielding immediately when a team reclaims its
nominal quota. Add `borrowingLimit` if you want an upper cap on how many GPUs
OpenRL can borrow at once.

```yaml
apiVersion: kueue.x-k8s.io/v1beta2
kind: ResourceFlavor
metadata: {name: h200-pool}
spec:
  nodeLabels: {cloud.google.com/gke-accelerator: nvidia-h200-141gb}
---
apiVersion: kueue.x-k8s.io/v1beta2
kind: Cohort
metadata: {name: h200-cohort}
---
apiVersion: kueue.x-k8s.io/v1beta2
kind: ClusterQueue
metadata: {name: openrl-cq}
spec:
  namespaceSelector:
    matchLabels: {kubernetes.io/metadata.name: openrl-system}
  cohortName: h200-cohort
  preemption:
    reclaimWithinCohort: Never
  resourceGroups:
    - coveredResources: ["nvidia.com/gpu"]
      flavors:
        - name: h200-pool
          resources:
            - name: "nvidia.com/gpu"
              nominalQuota: "0"
              borrowingLimit: "8"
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

* Full fine-tuning defaults to dedicated GPUs in plugin mode. Explicit
  `openrl.exclusive=false` is rejected. GPU time slicing requires DRA.
* Shared LoRA runtimes use one quota request per worker pod and can serve many
  adapters. Use `openrl.exclusive=true` for gang admission on RL jobs.
* TPU workers still select a whole eligible node. For mixed groups, include
  `google.com/tpu` and the TPU flavor in quota policy.
* Device plugins expose counts only, so Workload status reports node, count,
  and requested memory per device without DRA device UUIDs.
