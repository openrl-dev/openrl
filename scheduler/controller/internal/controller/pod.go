package controller

import (
	"crypto/sha256"
	"encoding/hex"
	"fmt"
	"regexp"
	"slices"
	"strconv"
	"strings"
	"time"

	corev1 "k8s.io/api/core/v1"
	resourcev1 "k8s.io/api/resource/v1"
	"k8s.io/apimachinery/pkg/api/resource"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"sigs.k8s.io/controller-runtime/pkg/controller/controllerutil"

	openrlv1alpha1 "github.com/openrl-dev/openrl/scheduler/controller/api/v1alpha1"
	"github.com/openrl-dev/openrl/scheduler/controller/internal/placement"
)

// Time-slicer contract, mirrored from src/accel_timeslicer/workload.py. A pod
// label so other pods can discover the workload, an env var so the process
// itself knows which ledger and owner it belongs to. All of them must agree.
const (
	timeSliceEnabledLabel = "accel-timeslicer"
	timeSliceGroupLabel   = "timeslice.io/group"
	timeSliceOwnerLabel   = "timeslice.io/owner"
	timeSliceJobIDLabel   = "timeslice.io/job-id"
	timeSliceJobIDEnv     = "OPEN_RL_TIME_SLICE_JOB_ID"
	timeSliceGroupEnv     = "OPEN_RL_TIME_SLICE_GROUP"
	timeSliceOwnerEnv     = "OPEN_RL_TIME_SLICE_OWNER"
	claimLedgerEnv        = "OPEN_RL_CLAIM_LEDGER"
	assignmentIDEnv       = "OPEN_RL_ASSIGNMENT_ID"
)

// The name the pod and the claim agree to call the allocation.
const podClaimName = "gpu"

// Standard Kueue pod labels and annotations for queueing and PodGroup gang
// admission. retriable-in-group="false" tells Kueue to release the PodGroup
// finalizer and finish the Workload automatically once pods terminate.
const (
	kueueQueueLabel             = "kueue.x-k8s.io/queue-name"
	kueuePodGroupLabel          = "kueue.x-k8s.io/pod-group-name"
	kueuePodGroupTotalCountAnno = "kueue.x-k8s.io/pod-group-total-count"
	kueuePodGroupRetriableAnno  = "kueue.x-k8s.io/retriable-in-group"
)

// labelUnsafe matches everything a DNS-1123 label value may not contain.
var labelUnsafe = regexp.MustCompile(`[^a-z0-9-]+`)

// sanitizeLabel reduces an arbitrary id to something usable as a label value.
// Empty in, empty out.
func sanitizeLabel(value string) string {
	cleaned := strings.Trim(labelUnsafe.ReplaceAllString(strings.ToLower(value), "-"), "-")
	if len(cleaned) > 63 {
		cleaned = strings.TrimRight(cleaned[:63], "-")
	}
	return cleaned
}

// workerPodName derives the pod from the CR name -- the one identity
// Kubernetes already guarantees unique. A truncated name keeps a hash of the
// full one so two long names cannot collide.
func workerPodName(worker *openrlv1alpha1.Workload) string {
	name := "orw-" + worker.Name
	if len(name) <= 253 {
		return name
	}
	sum := sha256.Sum256([]byte(name))
	return name[:245] + "-" + hex.EncodeToString(sum[:])[:7]
}

// claimNameFor is UID-derived: unique per incarnation, stable across
// reconciles, truncated to survive as a label value.
func claimNameFor(worker *openrlv1alpha1.Workload) string {
	name := worker.Name
	if len(name) > 48 {
		name = strings.TrimRight(name[:48], "-.")
	}
	uid := string(worker.UID)
	if uid == "" {
		// Objects always carry a UID in a real cluster; bare fixtures don't.
		return "claim-" + name
	}
	if len(uid) > 8 {
		uid = uid[:8]
	}
	return "claim-" + name + "-" + uid
}

// buildClaim renders the tiers as ordered firstAvailable alternatives, each
// bounded by a CEL memory floor and ceiling. The floor is written in exact
// bytes because devices report fractional sizes (an 80GB A100 is ~79.65Gi)
// and a floor rounded up to whole GiB could exceed the device. The ceiling
// rounds up, which admits nothing new. There is no node selector; that is
// kube-scheduler's call.
func (r *WorkloadReconciler) buildClaimSpec(tiers []placement.Tier) resourcev1.ResourceClaimSpec {
	subrequests := make([]resourcev1.DeviceSubRequest, len(tiers))
	for i, tier := range tiers {
		subrequests[i] = resourcev1.DeviceSubRequest{
			Name:            tier.Name,
			DeviceClassName: r.DeviceClass,
			AllocationMode:  resourcev1.DeviceAllocationModeExactCount,
			Count:           int64(tier.Count),
			Selectors: []resourcev1.DeviceSelector{{
				CEL: &resourcev1.CELDeviceSelector{Expression: tierBounds(r.DeviceDriver, tier)},
			}},
		}
	}
	return resourcev1.ResourceClaimSpec{
		Devices: resourcev1.DeviceClaim{
			Requests: []resourcev1.DeviceRequest{{
				Name:           podClaimName,
				FirstAvailable: subrequests,
			}},
		},
	}
}

func (r *WorkloadReconciler) buildClaim(claimName string, tiers []placement.Tier) *resourcev1.ResourceClaim {
	return &resourcev1.ResourceClaim{
		ObjectMeta: metav1.ObjectMeta{
			Name:      claimName,
			Namespace: r.Namespace,
			// No role, owner, or shape labels: seating is the ledger's record,
			// and the allocated shape is DRA's answer in status.
			Labels: map[string]string{LabelManaged: "true"},
		},
		Spec: r.buildClaimSpec(tiers),
	}
}

// buildClaimTemplate builds a GA DRA ResourceClaimTemplate for an exclusive
// workload. Core Kubernetes instantiates the Pod-owned ResourceClaim and GCs
// it when the pod terminates; Kueue DRA inspects templates natively.
func (r *WorkloadReconciler) buildClaimTemplate(worker *openrlv1alpha1.Workload, name string, tiers []placement.Tier) (*resourcev1.ResourceClaimTemplate, error) {
	tmpl := &resourcev1.ResourceClaimTemplate{
		ObjectMeta: metav1.ObjectMeta{
			Name:      name,
			Namespace: r.Namespace,
			Labels:    map[string]string{LabelManaged: "true", LabelWorker: sanitizeLabel(worker.Name)},
		},
		Spec: resourcev1.ResourceClaimTemplateSpec{
			ObjectMeta: metav1.ObjectMeta{
				Labels: map[string]string{LabelManaged: "true"},
			},
			Spec: r.buildClaimSpec(tiers),
		},
	}
	if err := controllerutil.SetControllerReference(worker, tmpl, r.Scheme()); err != nil {
		return nil, fmt.Errorf("set owner of claim template %s: %w", name, err)
	}
	return tmpl, nil
}

// tierBounds is the CEL admitting the devices a tier was priced on: memory
// capacity between the tier's floor and ceiling.
func tierBounds(driver string, tier placement.Tier) string {
	return fmt.Sprintf(`device.capacity["%s"].memory.compareTo(quantity("%d")) >= 0 && device.capacity["%s"].memory.compareTo(quantity("%dGi")) <= 0`,
		driver, tier.FloorBytes, driver, placement.CeilGiB(tier.CeilingBytes))
}

// workerContainerName is the container in the template that consumes the
// accelerator: where the claim reference and time-slice group land.
func workerContainerName(worker *openrlv1alpha1.Workload) string {
	if worker.Spec.WorkerContainerName != "" {
		return worker.Spec.WorkerContainerName
	}
	return "worker"
}

// validateTemplate rejects placement-owned fields in the inline template:
// they are placement's to decide, so they are refused rather than merged.
// (CRD CEL catches the pod-level ones at admission; this is the backstop.)
func validateTemplate(worker *openrlv1alpha1.Workload) error {
	spec := &worker.Spec.Template.Spec
	switch {
	case len(spec.Containers) == 0:
		return fmt.Errorf("template declares no containers")
	case spec.NodeName != "":
		return fmt.Errorf("template sets nodeName; node choice is placement's")
	case spec.NodeSelector != nil:
		return fmt.Errorf("template sets nodeSelector; node choice is placement's")
	case spec.Affinity != nil:
		return fmt.Errorf("template sets affinity; node choice is placement's")
	case len(spec.ResourceClaims) > 0:
		return fmt.Errorf("template references resource claims; the claim is placement's")
	}

	workerName := workerContainerName(worker)
	if !slices.ContainsFunc(spec.Containers, func(c corev1.Container) bool { return c.Name == workerName }) {
		return fmt.Errorf("template has no container named %q (spec.workerContainerName)", workerName)
	}
	if err := validateContainers(spec.Containers); err != nil {
		return err
	}
	return validateContainers(spec.InitContainers)
}

func validateContainers(containers []corev1.Container) error {
	for i := range containers {
		c := &containers[i]
		if len(c.Resources.Claims) > 0 {
			return fmt.Errorf("container %s references resource claims; the claim is placement's", c.Name)
		}
		for name := range c.Resources.Requests {
			if strings.Contains(string(name), "/") {
				return fmt.Errorf("container %s requests extended resource %s; accelerators are set by the scheduler", c.Name, name)
			}
		}
		for name := range c.Resources.Limits {
			if strings.Contains(string(name), "/") {
				return fmt.Errorf("container %s limits extended resource %s; accelerators are set by the scheduler", c.Name, name)
			}
		}
		for _, env := range c.Env {
			if env.Name == timeSliceGroupEnv {
				return fmt.Errorf("container %s sets %s; the ledger is the claim name and is stamped by the controller", c.Name, timeSliceGroupEnv)
			}
		}
	}
	return nil
}

// renderPod builds the worker pod: the spec's inline template for everything
// knowable before placement, the controller's stamps for everything
// placement decided. The template was already validated at the top of
// place(), the only path here.
func (r *WorkloadReconciler) renderPod(worker *openrlv1alpha1.Workload, podName, claimName string, useTemplate bool, prefs []placement.NodePreference) (*corev1.Pod, error) {
	pod, err := r.basePod(worker, podName, prefs)
	if err != nil {
		return nil, err
	}
	if useTemplate {
		attachClaimTemplate(pod, worker, claimName)
	} else {
		attachClaim(pod, worker, claimName)
		attachTimeSliceGroup(pod, worker, claimName)
		pod.Labels[LabelClaim] = claimName
	}
	return pod, nil
}

// basePod is the worker pod before it is given an accelerator: the inline
// template, the identity labels, the node affinity and the owner reference.
func (r *WorkloadReconciler) basePod(worker *openrlv1alpha1.Workload, podName string, prefs []placement.NodePreference) (*corev1.Pod, error) {
	return r.renderBasePod(worker, podName, prefs, true)
}

func (r *WorkloadReconciler) renderBasePod(worker *openrlv1alpha1.Workload, podName string, prefs []placement.NodePreference, withAffinity bool) (*corev1.Pod, error) {
	template := worker.Spec.Template.DeepCopy()
	pod := &corev1.Pod{
		ObjectMeta: metav1.ObjectMeta{
			Name:        podName,
			Namespace:   r.Namespace,
			Labels:      template.Labels,
			Annotations: template.Annotations,
		},
		Spec: template.Spec,
	}
	if pod.Labels == nil {
		pod.Labels = map[string]string{}
	}
	if worker.Spec.PriorityClassName != "" {
		pod.Spec.PriorityClassName = worker.Spec.PriorityClassName
	}

	pod.Labels["app"] = "open-rl-" + string(worker.Spec.Role) + "-worker"
	// Label values cap at 63 characters and forbid dots; names do neither.
	// Labels carry sanitized identities, env vars carry the full ones.
	pod.Labels[LabelWorker] = sanitizeLabel(worker.Name)
	pod.Labels[LabelRole] = string(worker.Spec.Role)
	delete(pod.Labels, LabelClaim)
	// Queue and gang identity always come from the immutable Workload spec.
	delete(pod.Labels, kueueQueueLabel)
	delete(pod.Labels, kueuePodGroupLabel)
	delete(pod.Annotations, kueuePodGroupTotalCountAnno)
	delete(pod.Annotations, kueuePodGroupRetriableAnno)
	attachKueueMetadata(pod, worker)
	if r.GPUResource != "" && worker.Spec.QueueName != "" {
		// Fail closed if Kueue's pod webhook skips this namespace. Only
		// Kueue removes the admission gate, after reserving quota.
		gate := corev1.PodSchedulingGate{Name: "kueue.x-k8s.io/admission"}
		if !slices.Contains(pod.Spec.SchedulingGates, gate) {
			pod.Spec.SchedulingGates = append(pod.Spec.SchedulingGates, gate)
		}
	}

	if withAffinity {
		// Constraining the pod is what constrains where its claim can land.
		// Two ORed terms, because a node selector cannot say "or unlabeled":
		// the documented default is that a node naming no role labels takes both.
		// Pool isolation is symmetric: queued workloads require openrl.io/kueue=true,
		// while non-queued workloads (including shared FFT) exclude it.
		kueueReq := corev1.NodeSelectorRequirement{
			Key:      NodeLabelKueue,
			Operator: corev1.NodeSelectorOpNotIn,
			Values:   []string{"true"},
		}
		if worker.Spec.QueueName != "" {
			kueueReq.Operator = corev1.NodeSelectorOpIn
		}
		roleMatched := []corev1.NodeSelectorRequirement{
			{Key: NodeLabelEnabled, Operator: corev1.NodeSelectorOpIn, Values: []string{"true"}},
			{Key: nodeRoleLabel[worker.Spec.Role], Operator: corev1.NodeSelectorOpIn, Values: []string{"true"}},
			kueueReq,
		}
		unlabeledRole := []corev1.NodeSelectorRequirement{
			{Key: NodeLabelEnabled, Operator: corev1.NodeSelectorOpIn, Values: []string{"true"}},
			{Key: NodeLabelTrainer, Operator: corev1.NodeSelectorOpDoesNotExist},
			{Key: NodeLabelSampler, Operator: corev1.NodeSelectorOpDoesNotExist},
			kueueReq,
		}
		pod.Spec.Affinity = &corev1.Affinity{NodeAffinity: &corev1.NodeAffinity{
			RequiredDuringSchedulingIgnoredDuringExecution: &corev1.NodeSelector{
				NodeSelectorTerms: []corev1.NodeSelectorTerm{
					{MatchExpressions: roleMatched},
					{MatchExpressions: unlabeledRole},
				},
			},
			// The tiers order device sizes inside the claim, but firstAvailable
			// only ranks alternatives within one node's inventory; the node
			// choice itself is kube-scheduler's, and its scoring is size-blind.
			// These weights carry the same order across nodes. Preferences never
			// gate: a full or vanished node just scores zero. matchFields
			// requires exactly one value, hence one term per node.
			PreferredDuringSchedulingIgnoredDuringExecution: preferredTerms(prefs),
		}}
	}

	if err := controllerutil.SetControllerReference(worker, pod, r.Scheme()); err != nil {
		return nil, fmt.Errorf("set owner of pod %s: %w", podName, err)
	}
	return pod, nil
}

// Device-plugin resources are indivisible. Set both fields explicitly so
// Kueue and kube-scheduler see the same count before any defaulting.
func requestDevices(c *corev1.Container, name corev1.ResourceName, count int) {
	if c.Resources.Requests == nil {
		c.Resources.Requests = corev1.ResourceList{}
	}
	if c.Resources.Limits == nil {
		c.Resources.Limits = corev1.ResourceList{}
	}
	quantity := *resource.NewQuantity(int64(count), resource.DecimalSI)
	c.Resources.Requests[name] = quantity
	c.Resources.Limits[name] = quantity
}

// attachPluginGPU asks for whole devices on just the worker container.
// When GPUMemoryLabel is configured, enforce the estimator's per-device memory
// floor via node affinity; when empty, rely on Kueue's ResourceFlavor or
// homogeneous pool selection.
func (r *WorkloadReconciler) attachPluginGPU(pod *corev1.Pod, worker *openrlv1alpha1.Workload, request placement.Request) {
	for i := range pod.Spec.Containers {
		c := &pod.Spec.Containers[i]
		if c.Name == workerContainerName(worker) {
			requestDevices(c, r.GPUResource, max(1, request.Devices))
			break
		}
	}
	if r.GPUMemoryLabel == "" {
		return
	}
	// Gt is strict. Subtract one byte before converting to MiB so an
	// exact fit is accepted and a fractional MiB rounds up.
	floor := corev1.NodeSelectorRequirement{
		Key:      r.GPUMemoryLabel,
		Operator: corev1.NodeSelectorOpGt,
		Values:   []string{strconv.FormatInt((request.Memory-1)/(1<<20), 10)},
	}
	if pod.Spec.Affinity == nil || pod.Spec.Affinity.NodeAffinity == nil ||
		pod.Spec.Affinity.NodeAffinity.RequiredDuringSchedulingIgnoredDuringExecution == nil {
		pod.Spec.Affinity = &corev1.Affinity{NodeAffinity: &corev1.NodeAffinity{
			RequiredDuringSchedulingIgnoredDuringExecution: &corev1.NodeSelector{
				NodeSelectorTerms: []corev1.NodeSelectorTerm{{MatchExpressions: []corev1.NodeSelectorRequirement{floor}}},
			},
		}}
		return
	}
	terms := pod.Spec.Affinity.NodeAffinity.RequiredDuringSchedulingIgnoredDuringExecution.NodeSelectorTerms
	for i := range terms {
		terms[i].MatchExpressions = append(terms[i].MatchExpressions, floor)
	}
}

// preferredTerms renders the tight-fit rungs as weighted scheduling terms.
func preferredTerms(prefs []placement.NodePreference) []corev1.PreferredSchedulingTerm {
	var terms []corev1.PreferredSchedulingTerm
	for _, pref := range prefs {
		for _, name := range pref.Nodes {
			terms = append(terms, corev1.PreferredSchedulingTerm{
				Weight: pref.Weight,
				Preference: corev1.NodeSelectorTerm{
					MatchFields: []corev1.NodeSelectorRequirement{{
						Key: "metadata.name", Operator: corev1.NodeSelectorOpIn, Values: []string{name},
					}},
				},
			})
		}
	}
	return terms
}

// setEnv merges one variable by name, overwriting whatever the template had.
func setEnv(container *corev1.Container, want corev1.EnvVar) {
	for i := range container.Env {
		if container.Env[i].Name == want.Name {
			container.Env[i] = want
			return
		}
	}
	container.Env = append(container.Env, want)
}

// attachClaim points the pod at its ResourceClaim: the pod-level entry, and
// the consumption reference on the worker container -- the one the spec
// named as the accelerator consumer.
func attachClaim(pod *corev1.Pod, worker *openrlv1alpha1.Workload, claimName string) {
	pod.Spec.ResourceClaims = []corev1.PodResourceClaim{{
		Name:              podClaimName,
		ResourceClaimName: &claimName,
	}}
	attachWorkerContainerClaim(pod, worker)
}

// attachClaimTemplate points an exclusive pod at its DRA ResourceClaimTemplate.
func attachClaimTemplate(pod *corev1.Pod, worker *openrlv1alpha1.Workload, templateName string) {
	pod.Spec.ResourceClaims = []corev1.PodResourceClaim{{
		Name:                      podClaimName,
		ResourceClaimTemplateName: &templateName,
	}}
	attachWorkerContainerClaim(pod, worker)
}

func attachWorkerContainerClaim(pod *corev1.Pod, worker *openrlv1alpha1.Workload) {
	name := workerContainerName(worker)
	for i := range pod.Spec.Containers {
		if pod.Spec.Containers[i].Name == name {
			pod.Spec.Containers[i].Resources.Claims = []corev1.ResourceClaim{{Name: podClaimName}}
		}
	}
}

// attachKueueMetadata stamps optional queue and PodGroup metadata onto an
// exclusive pod.
func attachKueueMetadata(pod *corev1.Pod, worker *openrlv1alpha1.Workload) {
	if worker.Spec.QueueName == "" {
		return
	}
	if pod.Labels == nil {
		pod.Labels = map[string]string{}
	}
	pod.Labels[kueueQueueLabel] = worker.Spec.QueueName
	if worker.Spec.PodGroup != "" {
		pod.Labels[kueuePodGroupLabel] = worker.Spec.PodGroup
		if pod.Annotations == nil {
			pod.Annotations = map[string]string{}
		}
		pod.Annotations[kueuePodGroupTotalCountAnno] = strconv.Itoa(int(worker.Spec.PodGroupSize))
		pod.Annotations[kueuePodGroupRetriableAnno] = "false"
	}
}

// attachTimeSliceGroup stamps what only placement knows: the time-slice
// ledger (the claim name) and the booking identity. Owner/workload-id env
// rides in the template the API server authored.
func attachTimeSliceGroup(pod *corev1.Pod, worker *openrlv1alpha1.Workload, claimName string) {
	if pod.Labels == nil {
		pod.Labels = map[string]string{}
	}
	request := requestFrom(worker)

	pod.Labels[timeSliceEnabledLabel] = "true"
	pod.Labels[timeSliceGroupLabel] = claimName
	pod.Labels[timeSliceOwnerLabel] = sanitizeLabel(request.OwnerKey())
	pod.Labels[timeSliceJobIDLabel] = sanitizeLabel(request.WorkerID)
	name := workerContainerName(worker)
	for i := range pod.Spec.Containers {
		if pod.Spec.Containers[i].Name == name {
			setEnv(&pod.Spec.Containers[i], corev1.EnvVar{Name: timeSliceGroupEnv, Value: claimName})
			// The booking's identity, so the runtime can refuse a pod whose
			// assignment has been superseded. place() guarantees a live seat
			// before any pod is created, so these are always set.
			setEnv(&pod.Spec.Containers[i], corev1.EnvVar{Name: claimLedgerEnv, Value: ledgerNameFor(claimName)})
			setEnv(&pod.Spec.Containers[i], corev1.EnvVar{Name: assignmentIDEnv, Value: worker.Status.AssignmentID})
		}
	}
}

// unschedulableSince is when kube-scheduler first refused the pod, or zero.
func unschedulableSince(pod *corev1.Pod) time.Time {
	if pod.Status.Phase != corev1.PodPending && pod.Status.Phase != "" {
		return time.Time{}
	}
	for _, condition := range pod.Status.Conditions {
		if condition.Type == corev1.PodScheduled && condition.Status == corev1.ConditionFalse {
			return condition.LastTransitionTime.Time
		}
	}
	return time.Time{}
}

// unschedulableMessage is the scheduler's reason a pod cannot be placed, if it
// gave one.
func unschedulableMessage(pod *corev1.Pod) string {
	if pod.Status.Phase != corev1.PodPending && pod.Status.Phase != "" {
		return ""
	}
	for _, condition := range pod.Status.Conditions {
		if condition.Type != corev1.PodScheduled || condition.Status != corev1.ConditionFalse {
			continue
		}
		detail := condition.Message
		if detail == "" {
			detail = condition.Reason
		}
		if detail != "" {
			return "Unschedulable: " + detail
		}
	}
	return ""
}
