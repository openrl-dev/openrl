package controller

import (
	"context"
	"maps"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	ctrl "sigs.k8s.io/controller-runtime"

	openrlv1alpha1 "github.com/openrl-dev/openrl/scheduler/controller/api/v1alpha1"
	"github.com/openrl-dev/openrl/scheduler/controller/internal/placement"
)

// TPU placement uses no DRA. GKE's TPU device plugin puts the chips on the
// node as an extended resource and admits a pod only if it selects the
// node's accelerator and topology labels and requests every chip. A TPU
// worker therefore gets a pod and no claim, holds a whole node, and waits in
// kube-scheduler's queue when no node of its shape is free.
const (
	TPUResource             corev1.ResourceName = "google.com/tpu"
	NodeLabelTPUAccelerator                     = "cloud.google.com/gke-tpu-accelerator"
	NodeLabelTPUTopology                        = "cloud.google.com/gke-tpu-topology"
)

// DefaultTPUMemory is HBM per chip, keyed on the value of the accelerator
// label. A TPU node reports its chips but not their memory.
var DefaultTPUMemory = map[string]int64{
	"tpu-v5-lite-device":   16 * placement.GiB,
	"tpu-v5-lite-podslice": 16 * placement.GiB,
	"tpu-v6e-slice":        32 * placement.GiB,
	"tpu-v5p-slice":        95 * placement.GiB,
	"tpu7x":                192 * placement.GiB,
}

// tpuPool describes a TPU node, or nil for a node with no TPU chips. The
// chip count is the node's allocatable TPU resource and the memory per chip
// is the table's entry for the accelerator label; an accelerator the table
// lacks still counts, but sizes nothing. The selector is what a pod must
// name to be admitted onto this node shape.
func tpuPool(node *corev1.Node, memory map[string]int64) *placement.Node {
	chips := node.Status.Allocatable[TPUResource]
	if chips.IsZero() {
		return nil
	}
	accelerator := node.Labels[NodeLabelTPUAccelerator]
	selector := map[string]string{}
	for _, label := range []string{NodeLabelTPUAccelerator, NodeLabelTPUTopology} {
		if value, ok := node.Labels[label]; ok {
			selector[label] = value
		}
	}
	return &placement.Node{
		Name:              node.Name,
		Type:              string(openrlv1alpha1.AcceleratorTypeTPU),
		Product:           accelerator,
		DeviceCount:       int(chips.Value()),
		DeviceMemoryBytes: memory[accelerator],
		Selector:          selector,
	}
}

// placeTPU drives one TPU worker: no claim and no ledger seat, only its pod.
func (r *WorkloadReconciler) placeTPU(ctx context.Context, worker *openrlv1alpha1.Workload, request placement.Request, fleet *placement.Fleet) (ctrl.Result, error) {
	scope := &placementScope{worker: worker, request: request, fleet: fleet, podName: workerPodName(worker)}
	for _, phase := range []placementPhase{
		r.validatePlacement,
		r.resolvePlacementPod,
		r.ensureTPUPod,
		r.reportPlacement,
	} {
		outcome, err := phase(ctx, scope)
		if err != nil || outcome.done {
			return outcome.result, err
		}
	}
	return ctrl.Result{}, nil
}

// ensureTPUPod creates the worker's pod on the smallest node shape that
// holds it. kube-scheduler finds a free node of that shape or leaves the pod
// pending.
func (r *WorkloadReconciler) ensureTPUPod(ctx context.Context, scope *placementScope) (placementPhaseResult, error) {
	if scope.pod != nil {
		return placementPhaseResult{}, nil
	}
	shape := tpuShape(scope.request, scope.fleet)
	if shape == nil {
		reason := placement.Explain(scope.request, scope.fleet, "")
		if r.expired(scope.worker) {
			return placementPhaseResult{done: true}, r.fail(ctx, scope.worker, "Unsatisfiable", reason)
		}
		return placementPhaseResult{done: true, result: ctrl.Result{RequeueAfter: r.RetryInterval}}, r.markPending(ctx, scope.worker, reason)
	}
	pod, err := r.basePod(scope.worker, scope.podName, nil)
	if err == nil {
		attachTPUChips(pod, scope.worker, shape)
	}
	if err := r.submitPod(ctx, scope.worker, scope.podName, pod, err); err != nil {
		return placementPhaseResult{}, err
	}
	return placementPhaseResult{done: true}, r.patchStatus(ctx, scope.worker, func(status *openrlv1alpha1.WorkloadStatus) {
		status.Phase = openrlv1alpha1.PhasePlacing
		status.PodName = scope.podName
		status.Reason = "PodCreated"
	})
}

// tpuShape is the smallest TPU node that holds the request, standing for
// every node of its shape: least memory per chip, then fewest chips. Nil when
// no node holds it.
func tpuShape(request placement.Request, fleet *placement.Fleet) *placement.Node {
	var best *placement.Node
	for _, node := range fleet.Nodes {
		if !node.Serves(request) || request.DevicesOn(node) == 0 {
			continue
		}
		if best == nil || tpuShapeLess(node, best) {
			best = node
		}
	}
	return best
}

func tpuShapeLess(a, b *placement.Node) bool {
	if a.DeviceMemoryBytes != b.DeviceMemoryBytes {
		return a.DeviceMemoryBytes < b.DeviceMemoryBytes
	}
	if a.DeviceCount != b.DeviceCount {
		return a.DeviceCount < b.DeviceCount
	}
	return a.Name < b.Name
}

// attachTPUChips requests every chip of the node shape on the worker
// container and selects that shape's nodes.
func attachTPUChips(pod *corev1.Pod, worker *openrlv1alpha1.Workload, shape *placement.Node) {
	pod.Spec.NodeSelector = maps.Clone(shape.Selector)
	chips := *resource.NewQuantity(int64(shape.DeviceCount), resource.DecimalSI)
	name := workerContainerName(worker)
	for i := range pod.Spec.Containers {
		c := &pod.Spec.Containers[i]
		if c.Name != name {
			continue
		}
		if c.Resources.Requests == nil {
			c.Resources.Requests = corev1.ResourceList{}
		}
		if c.Resources.Limits == nil {
			c.Resources.Limits = corev1.ResourceList{}
		}
		c.Resources.Requests[TPUResource] = chips
		c.Resources.Limits[TPUResource] = chips
	}
}
