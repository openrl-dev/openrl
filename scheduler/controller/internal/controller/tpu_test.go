package controller

import (
	"context"
	"maps"
	"strings"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	resourcev1 "k8s.io/api/resource/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"sigs.k8s.io/controller-runtime/pkg/client"

	openrlv1alpha1 "github.com/openrl-dev/openrl/scheduler/controller/api/v1alpha1"
	"github.com/openrl-dev/openrl/scheduler/controller/internal/placement"
)

// tpuNode is an enabled four-chip node as GKE's TPU device plugin presents
// it: the chips as an allocatable resource, the accelerator and topology as
// labels, and no ResourceSlice.
func tpuNode(name, accelerator string) []client.Object {
	return tpuNodeOf(name, accelerator, "2x2", 4)
}

func tpuNodeOf(name, accelerator, topology string, chips int64) []client.Object {
	return []client.Object{&corev1.Node{
		ObjectMeta: metav1.ObjectMeta{Name: name, Labels: map[string]string{
			NodeLabelEnabled:        "true",
			NodeLabelTPUAccelerator: accelerator,
			NodeLabelTPUTopology:    topology,
		}},
		Status: corev1.NodeStatus{Allocatable: corev1.ResourceList{
			corev1.ResourceMemory: resource.MustParse("700Gi"),
			TPUResource:           *resource.NewQuantity(chips, resource.DecimalSI),
		}},
	}}
}

func tpuWorker(name, modelID string) *openrlv1alpha1.Workload {
	w := trainerWorker(name, modelID)
	w.Spec.Accelerator.Type = openrlv1alpha1.AcceleratorTypeTPU
	return w
}

// tpuChips is the worker container's TPU request, which must equal its limit.
func tpuChips(t *testing.T, pod *corev1.Pod) int64 {
	t.Helper()
	resources := pod.Spec.Containers[0].Resources
	request, limit := resources.Requests[TPUResource], resources.Limits[TPUResource]
	if !request.Equal(limit) {
		t.Errorf("TPU request %s != limit %s", request.String(), limit.String())
	}
	return request.Value()
}

// On a mixed fleet a GPU workload gets a claim priced only against GPU nodes,
// and a TPU workload gets no claim: its pod selects the smallest TPU node
// shape that holds it.
func TestMixedFleetPlacesEachTypeOnItsOwnNodes(t *testing.T) {
	objects := append(enabledNode(), tpuNode("tpu-a", "tpu-v6e-slice")...)
	objects = append(objects, tpuNode("tpu-b", "tpu-v5-lite-podslice")...)
	objects = append(objects, worker("g", "model-a", openrlv1alpha1.RoleTrainer, "12Gi"), tpuWorker("t", "model-b"))
	r := newReconciler(t, objects...)
	settle(t, r, "g", "t")

	var tiers []string
	for _, sub := range claimFor(t, r, "g").Spec.Devices.Requests[0].FirstAvailable {
		tiers = append(tiers, sub.Name)
	}
	if strings.Join(tiers, ",") != "t1x96" {
		t.Errorf("GPU tiers = %v, want t1x96", tiers)
	}
	// 24Gi does not fit a 16Gi v5e chip.
	if got := getPod(t, r, "orw-t").Spec.NodeSelector[NodeLabelTPUAccelerator]; got != "tpu-v6e-slice" {
		t.Errorf("t selects accelerator %q, want tpu-v6e-slice", got)
	}
	if claim := getWorker(t, r, "t").Status.ClaimName; claim != "" {
		t.Errorf("TPU worker has claim %s", claim)
	}

	// A 12Gi TPU worker fits both chip sizes and takes the smaller.
	small := tpuWorker("t-small", "model-c")
	small.Spec.Accelerator.Memory = resource.MustParse("12Gi")
	if err := r.Create(context.Background(), small); err != nil {
		t.Fatal(err)
	}
	settle(t, r, "t-small")
	if got := getPod(t, r, "orw-t-small").Spec.NodeSelector[NodeLabelTPUAccelerator]; got != "tpu-v5-lite-podslice" {
		t.Errorf("t-small selects accelerator %q, want tpu-v5-lite-podslice", got)
	}
}

// readFleet tags every node with its type and counts each type apart. TPU
// chips are counted from the node's allocatable and sized from the memory
// table; chips of an accelerator the table lacks still count, but size
// nothing.
func TestFleetCountsCapacityPerType(t *testing.T) {
	objects := append(enabledNode(), tpuNode("tpu-a", "tpu-v6e-slice")...)
	objects = append(objects, tpuNode("tpu-b", "tpu-v4")...)
	r := newReconciler(t, append(objects, tpuWorker("t", "model-b"))...)

	fleet, err := r.readFleet(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if nodes, devices := fleet.Capacity("GPU"); nodes != 1 || devices != 2 {
		t.Errorf("GPU capacity = %d nodes, %d devices; want 1, 2", nodes, devices)
	}
	if nodes, devices := fleet.Capacity("TPU"); nodes != 2 || devices != 8 {
		t.Errorf("TPU capacity = %d nodes, %d devices; want 2, 8", nodes, devices)
	}
	if got := fleet.Nodes[testNode].Type; got != "GPU" {
		t.Errorf("%s type = %q, want GPU", testNode, got)
	}
	if got := fleet.Nodes["tpu-a"].DeviceMemoryBytes; got != 32*placement.GiB {
		t.Errorf("tpu-a device memory = %d, want 32Gi from the table", got)
	}
	if got := fleet.Nodes["tpu-b"].DeviceMemoryBytes; got != 0 {
		t.Errorf("tpu-b device memory = %d, want 0: tpu-v4 is not in the table", got)
	}

	runReconcile(t, r, "t")
	if pod := getPod(t, r, "orw-t"); pod == nil || pod.Spec.NodeSelector[NodeLabelTPUAccelerator] != "tpu-v6e-slice" {
		t.Errorf("pod = %+v, want one on the table-sized chips", pod)
	}
}

// With no node of its type a workload waits like any other unplaced worker,
// and its reason names the missing type.
func TestNoNodeOfTheTypeWaitsNamingTheType(t *testing.T) {
	for _, tc := range []struct {
		name    string
		fleet   []client.Object
		worker  *openrlv1alpha1.Workload
		mention string
	}{
		{"TPU on GPU-only", enabledNode(), tpuWorker("w", "model-a"), "no enabled node has TPU devices"},
		{"GPU on TPU-only", tpuNode("tpu-a", "tpu-v6e-slice"), trainerWorker("w", "model-a"), "no enabled node has GPU devices"},
	} {
		t.Run(tc.name, func(t *testing.T) {
			r := newReconciler(t, append(tc.fleet, tc.worker)...)
			if result := runReconcile(t, r, "w"); result.RequeueAfter == 0 {
				t.Errorf("requeueAfter = 0, want a retry")
			}
			after := getWorker(t, r, "w")
			if after.Status.Phase != openrlv1alpha1.PhasePending || !strings.Contains(after.Status.Reason, tc.mention) {
				t.Fatalf("status = %+v, want Pending with %q", after.Status, tc.mention)
			}
			if after.Status.ClaimName != "" {
				t.Errorf("a claim was cut: %s", after.Status.ClaimName)
			}
		})
	}
}

// A TPU worker's pod requests every chip of its node shape and selects that
// shape by the accelerator and topology labels, which is what GKE admits. It
// has no claim, no ledger seat and no time-slice group, and teardown still
// releases the workload.
func TestTPUWorkerRequestsTheWholeNode(t *testing.T) {
	r := newReconciler(t, append(tpuNode("tpu-a", "tpu-v6e-slice"), tpuWorker("t", "model-a"))...)

	runReconcile(t, r, "t")
	pod := getPod(t, r, "orw-t")
	if pod == nil {
		t.Fatal("no pod after one reconcile")
	}
	if got := tpuChips(t, pod); got != 4 {
		t.Errorf("pod requests %d chips, want the node's 4", got)
	}
	wantSelector := map[string]string{NodeLabelTPUAccelerator: "tpu-v6e-slice", NodeLabelTPUTopology: "2x2"}
	if !maps.Equal(pod.Spec.NodeSelector, wantSelector) {
		t.Errorf("node selector = %v, want %v", pod.Spec.NodeSelector, wantSelector)
	}
	if !requiresNodeLabels(pod, NodeLabelEnabled, NodeLabelTrainer) {
		t.Errorf("pod does not require an enabled trainer node")
	}
	container := pod.Spec.Containers[0]
	if len(pod.Spec.ResourceClaims) != 0 || len(container.Resources.Claims) != 0 {
		t.Errorf("pod references claims: %+v", pod.Spec.ResourceClaims)
	}
	if envOf(container, timeSliceGroupEnv) != "" || envOf(container, "KEEP_ME") != "1" {
		t.Errorf("env = %+v, want the template's and no time-slice group", container.Env)
	}
	var claims resourcev1.ResourceClaimList
	if err := r.List(context.Background(), &claims); err != nil || len(claims.Items) != 0 {
		t.Errorf("claims = %d (err %v), want none", len(claims.Items), err)
	}
	var ledgers openrlv1alpha1.ClaimLedgerList
	if err := r.List(context.Background(), &ledgers); err != nil || len(ledgers.Items) != 0 {
		t.Errorf("ledgers = %d (err %v), want none", len(ledgers.Items), err)
	}

	pod.Spec.NodeName = "tpu-a"
	if err := r.Update(context.Background(), pod); err != nil {
		t.Fatal(err)
	}
	pod.Status.Phase = corev1.PodRunning
	if err := r.Status().Update(context.Background(), pod); err != nil {
		t.Fatal(err)
	}
	runReconcile(t, r, "t")
	running := getWorker(t, r, "t").Status
	if running.Phase != openrlv1alpha1.PhaseRunning || running.NodeName != "tpu-a" || running.ClaimName != "" {
		t.Fatalf("status = %+v, want Running on tpu-a with no claim", running)
	}

	if err := r.Delete(context.Background(), getWorker(t, r, "t")); err != nil {
		t.Fatal(err)
	}
	runReconcile(t, r, "t") // deletes the pod
	runReconcile(t, r, "t") // pod gone: finalizer removed
	var gone openrlv1alpha1.Workload
	if err := r.Get(context.Background(), types.NamespacedName{Namespace: testNamespace, Name: "t"}, &gone); !apierrors.IsNotFound(err) {
		t.Fatalf("worker still present after teardown: %v", err)
	}
}

// The chip count and the selector are the chosen node's own, whatever its
// shape: a one-chip v7 node is requested as one chip.
func TestTPUWorkerRequestMatchesTheNodeShape(t *testing.T) {
	objects := append(tpuNode("tpu-a", "tpu-v6e-slice"), tpuNodeOf("tpu-b", "tpu7x", "1x1x1", 1)...)
	big := tpuWorker("t", "model-a")
	big.Spec.Accelerator.Memory = resource.MustParse("100Gi")
	r := newReconciler(t, append(objects, big)...)

	runReconcile(t, r, "t")
	pod := getPod(t, r, "orw-t")
	if pod == nil {
		t.Fatal("no pod after one reconcile")
	}
	wantSelector := map[string]string{NodeLabelTPUAccelerator: "tpu7x", NodeLabelTPUTopology: "1x1x1"}
	if got := tpuChips(t, pod); got != 1 || !maps.Equal(pod.Spec.NodeSelector, wantSelector) {
		t.Errorf("pod requests %d chips on %v, want 1 on %v", got, pod.Spec.NodeSelector, wantSelector)
	}
}

// A TPU worker too big for every chip gets no pod and a reason naming what
// the fleet offers; one kube-scheduler cannot place yet waits as Pending.
func TestTPUWorkerWaitsWithoutAFreeOrFittingNode(t *testing.T) {
	huge := tpuWorker("huge", "model-a")
	huge.Spec.Accelerator.Memory = resource.MustParse("64Gi")
	r := newReconciler(t, append(tpuNode("tpu-a", "tpu-v6e-slice"), huge, tpuWorker("t", "model-b"))...)

	if result := runReconcile(t, r, "huge"); result.RequeueAfter == 0 {
		t.Errorf("requeueAfter = 0, want a retry")
	}
	if status := getWorker(t, r, "huge").Status; status.Phase != openrlv1alpha1.PhasePending || !strings.Contains(status.Reason, "32Gi x 4") {
		t.Errorf("status = %+v, want Pending naming the 32Gi x 4 pool", status)
	}
	if pod := getPod(t, r, "orw-huge"); pod != nil {
		t.Errorf("a pod was created for a worker no node holds")
	}

	runReconcile(t, r, "t")
	markUnschedulable(t, r, "t", time.Now())
	if result := runReconcile(t, r, "t"); result.RequeueAfter == 0 {
		t.Errorf("requeueAfter = 0, want a retry")
	}
	if status := getWorker(t, r, "t").Status; status.Phase != openrlv1alpha1.PhasePending || !strings.Contains(status.Reason, "Unschedulable") {
		t.Errorf("status = %+v, want Pending and Unschedulable", status)
	}
}
