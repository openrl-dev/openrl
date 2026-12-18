package controller

import (
	"context"
	"slices"
	"strings"
	"testing"
	"time"

	corev1 "k8s.io/api/core/v1"
	resourcev1 "k8s.io/api/resource/v1"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"sigs.k8s.io/controller-runtime/pkg/client"

	openrlv1alpha1 "github.com/openrl-dev/openrl/scheduler/controller/api/v1alpha1"
)

func pluginReconciler(t *testing.T, objects ...client.Object) *WorkloadReconciler {
	t.Helper()
	r := newReconciler(t, objects...)
	r.GPUResource = "nvidia.com/gpu"
	r.RequiredQueue = "openrl-lq"
	return r
}

func TestDevicePluginGangZeroExtraLabels(t *testing.T) {
	ctx := context.Background()
	trainer := hungryWorker("trainer", "job", "32Gi")
	trainer.Spec.Accelerator.Mode = openrlv1alpha1.AcceleratorModeMultiDevice
	trainer.Spec.Accelerator.Devices = 2
	trainer.Spec.WorkerContainerName = "train"
	trainer.Spec.Template.Spec.Containers[0].Name = "train"
	trainer.Spec.Template.Spec.Containers = append([]corev1.Container{{Name: "sidecar", Image: "logger"}}, trainer.Spec.Template.Spec.Containers...)
	sampler := worker("sampler", "job", openrlv1alpha1.RoleSampler, "8193Ki")
	for _, w := range []*openrlv1alpha1.Workload{trainer, sampler} {
		w.Spec.Exclusive = true
		w.Spec.QueueName = "openrl-lq"
		w.Spec.PodGroup = "gang-job"
		w.Spec.PodGroupSize = 2
		w.Spec.PriorityClassName = "interactive"
	}
	// Scale-to-zero: Kueue needs both requests before a node exists.
	r := pluginReconciler(t, trainer, sampler)
	settle(t, r, trainer.Name, sampler.Name)
	for _, tc := range []struct {
		name    string
		index   int
		devices int64
	}{{"trainer", 1, 2}, {"sampler", 0, 1}} {
		pod := getPod(t, r, "orw-"+tc.name)
		if pod == nil {
			t.Fatalf("missing %s pod", tc.name)
		}
		if pod.Labels[kueueQueueLabel] != "openrl-lq" || pod.Labels[kueuePodGroupLabel] != "gang-job" ||
			pod.Annotations[kueuePodGroupTotalCountAnno] != "2" || pod.Spec.PriorityClassName != "interactive" {
			t.Fatalf("wrong gang metadata: %+v", pod.ObjectMeta)
		}
		if !slices.Equal(pod.Spec.SchedulingGates, []corev1.PodSchedulingGate{{Name: "kueue.x-k8s.io/admission"}}) || !isSchedulingGated(getWorker(t, r, tc.name)) {
			t.Fatalf("%s did not wait for admission", tc.name)
		}
		c := pod.Spec.Containers[tc.index]
		req, lim := c.Resources.Requests[r.GPUResource], c.Resources.Limits[r.GPUResource]
		if req.Value() != tc.devices || !req.Equal(lim) || len(c.Resources.Claims) > 0 || len(pod.Spec.ResourceClaims) > 0 ||
			pod.Labels[LabelClaim] != "" || envOf(c, timeSliceGroupEnv) != "" {
			t.Fatalf("wrong device allocation for %s: %+v", tc.name, c.Resources)
		}
		if tc.index == 1 && (len(pod.Spec.Containers[0].Resources.Requests) > 0 || c.Resources.Requests.Memory().Cmp(resource.MustParse("32Gi")) != 0) {
			t.Fatal("worker memory or sidecar resources changed")
		}
		// Queued device-plugin pods leave node selection to Kueue's ResourceFlavor
		// when GPUMemoryLabel is unset.
		if pod.Spec.Affinity != nil {
			t.Fatalf("expected nil affinity for queued plugin pod without GPUMemoryLabel, got %+v", pod.Spec.Affinity)
		}
	}
	var claims resourcev1.ResourceClaimList
	var templates resourcev1.ResourceClaimTemplateList
	var ledgers openrlv1alpha1.ClaimLedgerList
	for _, list := range []client.ObjectList{&claims, &templates, &ledgers} {
		if err := r.List(ctx, list); err != nil {
			t.Fatal(err)
		}
	}
	if len(claims.Items)+len(templates.Items)+len(ledgers.Items) != 0 {
		t.Fatal("device plugin created DRA or ledger state")
	}

	// A long wait for quota must not consume the placement deadline.
	w := getWorker(t, r, trainer.Name)
	w.Status.Conditions[0].LastTransitionTime = metav1.NewTime(time.Now().Add(-2 * time.Hour))
	if err := r.Status().Update(ctx, w); err != nil {
		t.Fatal(err)
	}
	pod := getPod(t, r, "orw-trainer")
	pod.Spec.SchedulingGates = nil
	if err := r.Update(ctx, pod); err != nil {
		t.Fatal(err)
	}
	markUnschedulable(t, r, trainer.Name, time.Now())
	settle(t, r, trainer.Name)
	if st := getWorker(t, r, trainer.Name).Status; st.Phase != openrlv1alpha1.PhasePending || st.Reason != "Unschedulable: 0 nodes fit" {
		t.Fatalf("post-admission status: %+v", st)
	}
	if err := r.Create(ctx, &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: "gpu-a"}}); err != nil {
		t.Fatal(err)
	}
	pod = getPod(t, r, "orw-trainer")
	pod.Spec.NodeName = "gpu-a"
	if err := r.Update(ctx, pod); err != nil {
		t.Fatal(err)
	}
	pod.Status = corev1.PodStatus{Phase: corev1.PodRunning}
	if err := r.Status().Update(ctx, pod); err != nil {
		t.Fatal(err)
	}
	runReconcile(t, r, trainer.Name)
	w = getWorker(t, r, trainer.Name)
	if st := w.Status; st.Phase != openrlv1alpha1.PhaseRunning || st.NodeName != "gpu-a" || st.DeviceCount != 2 || st.MemoryPerDevice != "24Gi" || st.ClaimName != "" {
		t.Fatalf("running status: %+v", st)
	}
	if err := r.Delete(ctx, w); err != nil {
		t.Fatal(err)
	}
	settle(t, r, trainer.Name)
	if err := r.Get(ctx, client.ObjectKeyFromObject(w), w); !apierrors.IsNotFound(err) || getPod(t, r, "orw-trainer") != nil {
		t.Fatalf("teardown did not release worker: %v", err)
	}
}

func TestDevicePluginOptionalMemoryLabelAffinity(t *testing.T) {
	// Queued mode with GPUMemoryLabel set adds only the memory floor requirement.
	queued := hungryWorker("queued", "job", "32Gi")
	queued.Spec.Exclusive = true
	queued.Spec.QueueName = "openrl-lq"
	r := pluginReconciler(t, queued)
	r.GPUMemoryLabel = "nvidia.com/gpu.memory"
	settle(t, r, queued.Name)
	pod := getPod(t, r, "orw-queued")
	if pod == nil || pod.Spec.Affinity == nil || pod.Spec.Affinity.NodeAffinity == nil {
		t.Fatalf("expected memory affinity on queued pod when GPUMemoryLabel is set")
	}
	terms := pod.Spec.Affinity.NodeAffinity.RequiredDuringSchedulingIgnoredDuringExecution.NodeSelectorTerms
	if len(terms) != 1 || len(terms[0].MatchExpressions) != 1 {
		t.Fatalf("expected single memory-only selector term, got %+v", terms)
	}
	expr := terms[0].MatchExpressions[0]
	if expr.Key != "nvidia.com/gpu.memory" || expr.Operator != corev1.NodeSelectorOpGt || !slices.Equal(expr.Values, []string{"24575"}) {
		t.Fatalf("wrong memory expression: %+v", expr)
	}

	// Non-queued mode keeps openrl.io role affinity and appends the memory floor to both terms.
	unqueued := worker("unqueued", "job", openrlv1alpha1.RoleSampler, "8193Ki")
	unqueued.Spec.Exclusive = true
	r2 := newReconciler(t, unqueued)
	r2.GPUResource = "nvidia.com/gpu"
	r2.GPUMemoryLabel = "nvidia.com/gpu.memory"
	settle(t, r2, unqueued.Name)
	pod2 := getPod(t, r2, "orw-unqueued")
	if pod2 == nil || pod2.Spec.Affinity == nil {
		t.Fatalf("expected role+memory affinity on non-queued plugin pod")
	}
	terms2 := pod2.Spec.Affinity.NodeAffinity.RequiredDuringSchedulingIgnoredDuringExecution.NodeSelectorTerms
	if len(terms2) != 2 {
		t.Fatalf("expected 2 role terms, got %+v", terms2)
	}
	for _, term := range terms2 {
		var hasMem, hasEnabled bool
		for _, e := range term.MatchExpressions {
			if e.Key == "nvidia.com/gpu.memory" && e.Operator == corev1.NodeSelectorOpGt && slices.Equal(e.Values, []string{"8"}) {
				hasMem = true
			}
			if e.Key == NodeLabelEnabled && e.Operator == corev1.NodeSelectorOpIn && slices.Equal(e.Values, []string{"true"}) {
				hasEnabled = true
			}
		}
		if !hasMem || !hasEnabled {
			t.Fatalf("missing memory or openrl.io/enabled expression: %+v", term)
		}
	}
}

func TestPluginRejectsQueueBypassAndSharing(t *testing.T) {
	for _, tc := range []struct {
		queue     string
		exclusive bool
		reason    string
	}{
		{"", true, "queueName"}, {"team-b", true, "queueName"}, {"", false, "time slicing"},
	} {
		w := trainerWorker("trainer", "job")
		w.Spec.QueueName = tc.queue
		w.Spec.Exclusive = tc.exclusive
		r := pluginReconciler(t, w)
		if !tc.exclusive {
			r.RequiredQueue = ""
		}
		runReconcile(t, r, w.Name)
		if st := getWorker(t, r, w.Name).Status; st.Phase != openrlv1alpha1.PhaseFailed || !strings.Contains(st.Reason, tc.reason) || getPod(t, r, "orw-trainer") != nil {
			t.Fatalf("case %+v status %+v", tc, st)
		}
	}
}

func TestQueuedTPUUsesPluginAdmission(t *testing.T) {
	w := tpuWorker("trainer", "job")
	w.Spec.Exclusive = true
	w.Spec.QueueName = "openrl-lq"
	w.Spec.PodGroup = "gang-job"
	w.Spec.PodGroupSize = 2
	nodes := tpuNode("tpu", "tpu-v6e-slice")
	nodes[0].(*corev1.Node).Labels[NodeLabelKueue] = "true"
	r := pluginReconciler(t, append(nodes, w)...)
	settle(t, r, w.Name)
	pod := getPod(t, r, "orw-trainer")
	if pod == nil || tpuChips(t, pod) != 4 || pod.Labels[kueueQueueLabel] != "openrl-lq" || pod.Labels[kueuePodGroupLabel] != "gang-job" || !isSchedulingGated(getWorker(t, r, w.Name)) {
		t.Fatal("TPU trainer did not join the queued group")
	}
}

func TestPluginStandaloneSampler(t *testing.T) {
	sampler := worker("eval", "job", openrlv1alpha1.RoleSampler, "10Gi")
	sampler.Spec.Exclusive = true
	sampler.Spec.QueueName = "openrl-lq"
	sampler.Spec.Template.Labels = map[string]string{kueueQueueLabel: "team-b", kueuePodGroupLabel: "old-group"}
	sampler.Spec.Template.Annotations = map[string]string{kueuePodGroupTotalCountAnno: "2"}
	sampler.Spec.Template.Spec.SchedulingGates = []corev1.PodSchedulingGate{{Name: "kueue.x-k8s.io/admission"}}
	r := pluginReconciler(t, sampler)
	r.GPUResource = "example.com/gpu"
	settle(t, r, sampler.Name)
	pod := getPod(t, r, "orw-eval")
	if pod == nil || pod.Labels[kueueQueueLabel] != "openrl-lq" || pod.Labels[kueuePodGroupLabel] != "" ||
		pod.Annotations[kueuePodGroupTotalCountAnno] != "" || len(pod.Spec.SchedulingGates) != 1 {
		t.Fatal("standalone sampler must use its own queue and a single admission gate")
	}
	req := pod.Spec.Containers[0].Resources.Requests[r.GPUResource]
	if req.Value() != 1 {
		t.Fatalf("custom plugin request = %s", req.String())
	}
}

func TestPluginRejectsTemplateDeviceRequests(t *testing.T) {
	trainer := trainerWorker("trainer", "job")
	trainer.Spec.Exclusive = true
	trainer.Spec.QueueName = "openrl-lq"
	trainer.Spec.Template.Spec.InitContainers = []corev1.Container{{
		Name: "setup", Image: "setup", Resources: corev1.ResourceRequirements{
			Limits: corev1.ResourceList{"nvidia.com/gpu": resource.MustParse("2")},
		},
	}}
	r := pluginReconciler(t, trainer)
	runReconcile(t, r, trainer.Name)
	if st := getWorker(t, r, trainer.Name).Status; st.Phase != openrlv1alpha1.PhaseFailed || !strings.Contains(st.Reason, "setup") {
		t.Fatalf("unexpected template validation result: %+v", st)
	}
}

func startPluginPod(t *testing.T, r *WorkloadReconciler, name, node string) *corev1.Pod {
	t.Helper()
	ctx := context.Background()
	settle(t, r, name)
	pod := getPod(t, r, "orw-"+name)
	if pod == nil {
		t.Fatalf("missing pod for %s", name)
	}
	if err := r.Create(ctx, &corev1.Node{ObjectMeta: metav1.ObjectMeta{Name: node}}); err != nil && !apierrors.IsAlreadyExists(err) {
		t.Fatal(err)
	}
	pod.Spec.SchedulingGates = nil
	pod.Spec.NodeName = node
	if err := r.Update(ctx, pod); err != nil {
		t.Fatal(err)
	}
	pod.Status = corev1.PodStatus{Phase: corev1.PodRunning}
	if err := r.Status().Update(ctx, pod); err != nil {
		t.Fatal(err)
	}
	runReconcile(t, r, name)
	return getPod(t, r, "orw-"+name)
}

func TestDevicePluginPreemptedTrainerFailsFastWithoutRespawn(t *testing.T) {
	ctx := context.Background()
	trainer := trainerWorker("trainer", "job")
	trainer.Spec.Exclusive = true
	trainer.Spec.QueueName = "openrl-lq"
	r := pluginReconciler(t, trainer)
	pod := startPluginPod(t, r, trainer.Name, "gpu-a")

	// Kueue marks DisruptionTarget before deleting the pod; fail immediately.
	pod.Status.Conditions = append(pod.Status.Conditions, corev1.PodCondition{
		Type:    corev1.DisruptionTarget,
		Status:  corev1.ConditionTrue,
		Reason:  "PreemptedByKueue",
		Message: "Preempted to accommodate a higher priority Workload",
	})
	if err := r.Status().Update(ctx, pod); err != nil {
		t.Fatal(err)
	}
	runReconcile(t, r, trainer.Name)
	st := getWorker(t, r, trainer.Name).Status
	if st.Phase != openrlv1alpha1.PhaseFailed || !strings.Contains(st.Reason, "PreemptedByKueue") {
		t.Fatalf("expected Failed with PreemptedByKueue, got %+v", st)
	}

	// Once the pod is gone, clear placement and do not respawn a blank trainer pod.
	if err := r.Delete(ctx, pod); err != nil {
		t.Fatal(err)
	}
	runReconcile(t, r, trainer.Name)
	if getPod(t, r, "orw-trainer") != nil {
		t.Fatal("preempted trainer pod was respawned")
	}
	if after := getWorker(t, r, trainer.Name).Status; after.Phase != openrlv1alpha1.PhaseFailed || !strings.Contains(after.Reason, "PreemptedByKueue") || after.NodeName != "" || after.ReleasedAt == nil {
		t.Fatalf("lost preemption failure status after pod deletion: %+v", after)
	}
}

func TestDevicePluginPreemptedGangSamplerDoesNotRespawn(t *testing.T) {
	ctx := context.Background()
	sampler := worker("sampler", "job", openrlv1alpha1.RoleSampler, "10Gi")
	sampler.Spec.Exclusive = true
	sampler.Spec.QueueName = "openrl-lq"
	sampler.Spec.PodGroup = "gang-job"
	sampler.Spec.PodGroupSize = 2
	r := pluginReconciler(t, sampler)
	pod := startPluginPod(t, r, sampler.Name, "gpu-a")

	if err := r.Delete(ctx, pod); err != nil {
		t.Fatal(err)
	}
	runReconcile(t, r, sampler.Name)
	if getPod(t, r, "orw-sampler") != nil {
		t.Fatal("preempted gang sampler pod was respawned into a dead PodGroup")
	}
	if st := getWorker(t, r, sampler.Name).Status; st.Phase != openrlv1alpha1.PhaseFailed || !strings.Contains(st.Reason, "preempted") {
		t.Fatalf("expected gang sampler Failed after pod loss, got %+v", st)
	}
}

func TestDevicePluginPreemptedStandaloneSamplerRespawns(t *testing.T) {
	ctx := context.Background()
	sampler := worker("eval", "job", openrlv1alpha1.RoleSampler, "10Gi")
	sampler.Spec.Exclusive = true
	sampler.Spec.QueueName = "openrl-lq"
	r := pluginReconciler(t, sampler)
	pod := startPluginPod(t, r, sampler.Name, "gpu-a")

	if err := r.Delete(ctx, pod); err != nil {
		t.Fatal(err)
	}
	settle(t, r, sampler.Name)
	respawned := getPod(t, r, "orw-eval")
	if respawned == nil || !slices.Equal(respawned.Spec.SchedulingGates, []corev1.PodSchedulingGate{{Name: "kueue.x-k8s.io/admission"}}) {
		t.Fatalf("expected stateless standalone sampler to respawn gated in Kueue, got %+v", respawned)
	}
}
