package controller

import (
	"context"
	"errors"
	"fmt"
	"maps"
	"strings"
	"time"

	corev1 "k8s.io/api/core/v1"
	resourcev1 "k8s.io/api/resource/v1"
	apiequality "k8s.io/apimachinery/pkg/api/equality"
	apierrors "k8s.io/apimachinery/pkg/api/errors"
	apimeta "k8s.io/apimachinery/pkg/api/meta"
	metav1 "k8s.io/apimachinery/pkg/apis/meta/v1"
	"k8s.io/apimachinery/pkg/types"
	"k8s.io/client-go/tools/record"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/builder"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/controller"
	"sigs.k8s.io/controller-runtime/pkg/controller/controllerutil"
	"sigs.k8s.io/controller-runtime/pkg/event"
	"sigs.k8s.io/controller-runtime/pkg/handler"
	"sigs.k8s.io/controller-runtime/pkg/log"
	"sigs.k8s.io/controller-runtime/pkg/predicate"
	"sigs.k8s.io/controller-runtime/pkg/reconcile"

	openrlv1alpha1 "github.com/openrl-dev/openrl/scheduler/controller/api/v1alpha1"
	"github.com/openrl-dev/openrl/scheduler/controller/internal/placement"
)

// WorkloadReconciler turns Workload requests into ResourceClaims
// and pods; the decision lives in internal/placement. Seat booking is
// CAS-arbitrated on the ClaimLedger, so reconciles run concurrently. A TPU
// workload gets a pod and no claim.
type WorkloadReconciler struct {
	client.Client
	Recorder record.EventRecorder

	// Namespace is where workers, claims and pods live.
	Namespace string
	// DeviceClass is the DRA DeviceClass generated claims request.
	DeviceClass string
	// DeviceDriver is the driver publishing the ResourceSlices, and the CEL
	// domain its capacities live under. Distinct from DeviceClass in principle,
	// identical for NVIDIA's driver.
	DeviceDriver string
	// GPUResource switches dedicated GPUs from DRA to a device plugin.
	// GPUMemoryLabel optionally enforces each node's minimum memory per GPU in MiB.
	GPUResource    corev1.ResourceName
	GPUMemoryLabel string
	// RequiredQueue pins this namespace to a LocalQueue when configured.
	RequiredQueue string
	// TPUMemory is the memory per TPU chip by the node's accelerator label.
	// TPU workloads use no DRA: their pods request a node's chips from GKE's
	// TPU device plugin.
	TPUMemory map[string]int64
	// RetryInterval is how often a worker that could not be placed is retried.
	RetryInterval time.Duration
	// PlacementTimeout is how long a worker may go unplaced before the request
	// is declared unsatisfiable. Without it an impossible request waits
	// forever, indistinguishable from one that is merely queued.
	PlacementTimeout time.Duration
	// PlacementStrategy orders the two placement moves; the zero value reads
	// as binpack.
	PlacementStrategy placement.Strategy
	// MaxSeatsPerClaim caps how many workers share one claim; zero means no
	// limit, one is exclusive placement. A worker that finds every eligible
	// ledger at the limit cuts its own claim and, if no device is free, waits
	// on capacity like any other: Pending until one is added or a seat
	// frees, Failed if PlacementTimeout runs out first. It bounds a
	// time-sliced step at the limit times the single-worker time, and it
	// turns a full fleet into standing claims an autoscaler can see.
	MaxSeatsPerClaim int
	// MaxConcurrentReconciles is how many workers place at once.
	MaxConcurrentReconciles int

	// reader bypasses the informer cache for fleet claims/ledgers and
	// read-modify-write paths (seat CAS and claim adoption). Nil (in tests)
	// falls back to the regular client.
	reader client.Reader
}

// fleetReader is the consistent reader for fleet state.
func (r *WorkloadReconciler) fleetReader() client.Reader {
	if r.reader != nil {
		return r.reader
	}
	return r.Client
}

// +kubebuilder:rbac:groups=openrl.io,resources=workloads,verbs=get;list;watch;update
// +kubebuilder:rbac:groups=openrl.io,resources=workloads/status,verbs=get;update;patch
// +kubebuilder:rbac:groups=openrl.io,resources=claimledgers,verbs=get;list;watch;create;update;delete
// +kubebuilder:rbac:groups=resource.k8s.io,resources=resourceclaims,verbs=get;list;watch;create;delete
// +kubebuilder:rbac:groups=resource.k8s.io,resources=resourceclaimtemplates,verbs=get;list;watch;create;delete
// +kubebuilder:rbac:groups=resource.k8s.io,resources=resourceslices,verbs=get;list;watch
// +kubebuilder:rbac:groups=core,resources=pods,verbs=get;list;watch;create;delete
// +kubebuilder:rbac:groups=core,resources=nodes,verbs=get;list;watch
// +kubebuilder:rbac:groups=core,resources=events,verbs=create;patch
// +kubebuilder:rbac:groups=coordination.k8s.io,resources=leases,verbs=get;list;watch;create;update;patch;delete

// Reconcile places one worker, deciding against a fresh read of the fleet.
func (r *WorkloadReconciler) Reconcile(ctx context.Context, req ctrl.Request) (ctrl.Result, error) {
	// The pod informer also sees pods in other namespaces in DRA mode.
	if req.Namespace != r.Namespace {
		return ctrl.Result{}, nil
	}
	// Read through the consistent reader: deciding against a stale copy of
	// your own status is how seats get handed out twice.
	var worker openrlv1alpha1.Workload
	if err := r.fleetReader().Get(ctx, req.NamespacedName, &worker); err != nil {
		if apierrors.IsNotFound(err) {
			return ctrl.Result{}, nil
		}
		return ctrl.Result{}, err
	}
	if !worker.DeletionTimestamp.IsZero() {
		return r.teardown(ctx, &worker)
	}
	// The finalizer is the seat guarantee: teardown releases the ledger seat
	// only after the pod is verifiably gone, so the CR must outlive its pod
	// or the seat frees while the process still holds the device.
	if controllerutil.AddFinalizer(&worker, workerFinalizer) {
		if err := r.Update(ctx, &worker); err != nil {
			return ctrl.Result{}, err
		}
	}

	if r.RequiredQueue != "" && worker.Spec.QueueName != r.RequiredQueue {
		return ctrl.Result{}, r.fail(ctx, &worker, "InvalidSpec", fmt.Sprintf("spec.queueName must be %q for this namespace", r.RequiredQueue))
	}
	request := requestFrom(&worker)
	if outcome, err := r.validateWorkerSpec(ctx, &worker, request); err != nil || outcome.done {
		return outcome.result, err
	}
	if r.GPUResource != "" && acceleratorType(&worker) == openrlv1alpha1.AcceleratorTypeGPU {
		if request.Shareable {
			return ctrl.Result{}, r.fail(ctx, &worker, "InvalidSpec", "GPU time slicing requires DRA; set openrl.exclusive=true for device-plugin workers")
		}
		// Submit even when the pool is scaled to zero. Kueue accounts the
		// explicit request and selects the hardware pool via ResourceFlavor.
		return r.placeExclusive(ctx, &worker, request, placement.NewFleet())
	}

	fleet, err := r.readFleet(ctx)
	if err != nil {
		return ctrl.Result{}, fmt.Errorf("cannot read the fleet, placing nothing this pass: %w", err)
	}

	eligibleFleet := fleetForWorkload(fleet, worker.Spec.QueueName != "", request.Type)
	if request.Type == string(openrlv1alpha1.AcceleratorTypeTPU) {
		return r.placeTPU(ctx, &worker, request, eligibleFleet)
	}
	request.MaxSeats = r.MaxSeatsPerClaim
	if !request.Shareable {
		return r.placeExclusive(ctx, &worker, request, eligibleFleet)
	}
	return r.place(ctx, &worker, request, eligibleFleet)
}

func validateExclusiveQueue(worker *openrlv1alpha1.Workload) error {
	if worker.Spec.PodGroup != "" {
		if worker.Spec.QueueName == "" {
			return fmt.Errorf("spec.podGroup requires spec.queueName")
		}
		if worker.Spec.PodGroupSize < 2 {
			return fmt.Errorf("spec.podGroup requires spec.podGroupSize >= 2")
		}
	}
	return nil
}

func (r *WorkloadReconciler) validateWorkerSpec(ctx context.Context, worker *openrlv1alpha1.Workload, request placement.Request) (placementPhaseResult, error) {
	// The spec is immutable, so these failures are terminal, not retried.
	if request.Memory <= 0 {
		return placementPhaseResult{done: true}, r.fail(ctx, worker, "InvalidSpec", "spec.accelerator.memory must be a positive quantity")
	}
	if err := validateTemplate(worker); err != nil {
		return placementPhaseResult{done: true}, r.fail(ctx, worker, "InvalidTemplate", err.Error())
	}
	if !worker.Spec.Exclusive && (worker.Spec.QueueName != "" || worker.Spec.PodGroup != "") {
		return placementPhaseResult{done: true}, r.fail(ctx, worker, "InvalidSpec", "queueName and podGroup require exclusive: true")
	}
	if err := validateExclusiveQueue(worker); err != nil {
		return placementPhaseResult{done: true}, r.fail(ctx, worker, "InvalidSpec", err.Error())
	}
	return placementPhaseResult{}, nil
}

// handleLostPod fails stateful trainers and non-retriable PodGroup members on
// preemption or pod deletion instead of respawning them.
func (r *WorkloadReconciler) handleLostPod(ctx context.Context, worker *openrlv1alpha1.Workload, pod *corev1.Pod, podName string) (bool, ctrl.Result, error) {
	if worker.Spec.Role != openrlv1alpha1.RoleTrainer && worker.Spec.PodGroup == "" {
		return false, ctrl.Result{}, nil
	}
	needsConfirm := pod == nil && ((worker.Status.Phase == openrlv1alpha1.PhaseFailed && (worker.Status.NodeName != "" || worker.Status.ClaimName != "")) ||
		(worker.Status.Phase != openrlv1alpha1.PhaseFailed && lostPodReason(worker, nil) != ""))
	if needsConfirm {
		// findPod reads the cached informer; confirm NotFound against the API server before failing or clearing.
		if live, err := r.readPod(ctx, r.fleetReader(), podName); err != nil {
			return true, ctrl.Result{}, err
		} else if live != nil {
			return true, ctrl.Result{RequeueAfter: r.RetryInterval}, nil
		}
	}
	if worker.Status.Phase == openrlv1alpha1.PhaseFailed {
		if pod == nil && (worker.Status.NodeName != "" || worker.Status.ClaimName != "") {
			return true, ctrl.Result{}, r.patchStatus(ctx, worker, func(s *openrlv1alpha1.WorkloadStatus) {
				s.ClaimName, s.NodeName, s.GPUUUIDs = "", "", nil
			})
		}
		return true, ctrl.Result{}, nil
	}
	reason := lostPodReason(worker, pod)
	if reason == "" && pod != nil && pod.Status.Phase != corev1.PodFailed && pod.Status.Phase != corev1.PodSucceeded && pod.Spec.NodeName != "" {
		var node corev1.Node
		err := r.Get(ctx, types.NamespacedName{Name: pod.Spec.NodeName}, &node)
		if err != nil && !apierrors.IsNotFound(err) {
			return true, ctrl.Result{}, fmt.Errorf("read node %s: %w", pod.Spec.NodeName, err)
		}
		if apierrors.IsNotFound(err) {
			if liveErr := r.fleetReader().Get(ctx, types.NamespacedName{Name: pod.Spec.NodeName}, &node); liveErr == nil {
				// The Node informer filters to openrl.io/enabled=true, so only a still-labeled node is cache lag.
				if node.Labels[NodeLabelEnabled] == "true" {
					return true, ctrl.Result{RequeueAfter: r.RetryInterval}, nil
				}
			} else if !apierrors.IsNotFound(liveErr) {
				return true, ctrl.Result{}, fmt.Errorf("read node %s: %w", pod.Spec.NodeName, liveErr)
			} else {
				reason = fmt.Sprintf("node %s no longer exists", pod.Spec.NodeName)
			}
		}
	}
	if reason != "" {
		if pod != nil {
			return true, ctrl.Result{}, r.fail(ctx, worker, "Preempted", reason)
		}
		if r.Recorder != nil {
			r.Recorder.Event(worker, corev1.EventTypeWarning, "Preempted", reason)
		}
		return true, ctrl.Result{}, r.patchStatus(ctx, worker, func(s *openrlv1alpha1.WorkloadStatus) {
			s.Phase, s.Reason = openrlv1alpha1.PhaseFailed, reason
			s.ClaimName, s.NodeName, s.GPUUUIDs = "", "", nil
			setCondition(s, metav1.ConditionFalse, "Preempted", reason)
		})
	}
	return false, ctrl.Result{}, nil
}

func (r *WorkloadReconciler) handleSchedulingGates(ctx context.Context, worker *openrlv1alpha1.Workload, pod *corev1.Pod, podName string) (bool, ctrl.Result, error) {
	if pod == nil || len(pod.Spec.SchedulingGates) == 0 {
		return false, ctrl.Result{}, nil
	}
	reason := "SchedulingGated"
	if worker.Spec.QueueName != "" {
		reason = "SchedulingGated: waiting for admission on " + worker.Spec.QueueName
	}
	return true, ctrl.Result{}, r.patchStatus(ctx, worker, func(status *openrlv1alpha1.WorkloadStatus) {
		status.Phase = openrlv1alpha1.PhasePending
		status.PodName = podName
		status.Reason = reason
		setCondition(status, metav1.ConditionFalse, "SchedulingGated", reason)
	})
}

// placeExclusive places a non-shareable workload (exclusive or MultiDevice) via a
// GA DRA ResourceClaimTemplate and a plain Pod (with optional queue / PodGroup
// metadata). Core Kubernetes creates and garbage-collects the Pod-owned
// ResourceClaim, and Kueue DRA accounts templates natively.
func (r *WorkloadReconciler) placeExclusive(ctx context.Context, worker *openrlv1alpha1.Workload, request placement.Request, fleet *placement.Fleet) (ctrl.Result, error) {
	if outcome, err := r.validateWorkerSpec(ctx, worker, request); err != nil || outcome.done {
		return outcome.result, err
	}

	podName := workerPodName(worker)
	pod, done, err := r.resolveWorkerPod(ctx, worker, podName)
	if done != nil {
		return *done, err
	}
	if err != nil {
		return ctrl.Result{}, err
	}

	// Stateful trainers cannot restart on blank weights, and PodGroup members
	// (retriable-in-group=false) cannot rejoin once lost, even before binding.
	if handled, res, err := r.handleLostPod(ctx, worker, pod, podName); handled {
		return res, err
	}

	templateName := claimNameFor(worker)
	if pod == nil {
		if r.GPUResource != "" {
			// Queued device-plugin pods delegate node selection and autoscaling to
			// Kueue's ResourceFlavor, so they omit openrl.io/* node affinity.
			pod, err = r.renderBasePod(worker, podName, nil, worker.Spec.QueueName == "")
			if err == nil {
				r.attachPluginGPU(pod, worker, request)
			}
			if err := r.submitPod(ctx, worker, podName, pod, err); err != nil {
				return ctrl.Result{}, err
			}
		} else {
			var existing resourcev1.ResourceClaimTemplate
			err := r.fleetReader().Get(ctx, types.NamespacedName{Namespace: r.Namespace, Name: templateName}, &existing)
			if err != nil && !apierrors.IsNotFound(err) {
				return ctrl.Result{}, fmt.Errorf("read claim template %s: %w", templateName, err)
			}
			if err == nil && existing.DeletionTimestamp != nil {
				reason := fmt.Sprintf("WaitingForPredecessorClaim: claim template %s is still terminating", templateName)
				return ctrl.Result{RequeueAfter: r.RetryInterval}, r.patchStatus(ctx, worker, func(status *openrlv1alpha1.WorkloadStatus) {
					status.Phase, status.Reason = openrlv1alpha1.PhasePending, reason
					setCondition(status, metav1.ConditionFalse, "WaitingForPredecessorClaim", reason)
				})
			}
			if apierrors.IsNotFound(err) {
				tiers := placement.Tiers(request, placement.Catalog(fleet, request))
				if len(tiers) == 0 {
					reason := placement.Explain(request, fleet, "")
					if r.expired(worker) {
						return ctrl.Result{}, r.fail(ctx, worker, "Unsatisfiable", reason)
					}
					return ctrl.Result{RequeueAfter: r.RetryInterval}, r.markPending(ctx, worker, reason)
				}
				tmpl, err := r.buildClaimTemplate(worker, templateName, tiers)
				if err != nil {
					return ctrl.Result{}, err
				}
				if err := r.Create(ctx, tmpl); err != nil && !apierrors.IsAlreadyExists(err) {
					return ctrl.Result{}, fmt.Errorf("create claim template %s: %w", templateName, err)
				}
			}
			if err := r.createPod(ctx, worker, podName, templateName, true, placement.PreferTightFit(fleet, request)); err != nil {
				return ctrl.Result{}, err
			}
		}
		return ctrl.Result{}, r.patchStatus(ctx, worker, func(status *openrlv1alpha1.WorkloadStatus) {
			status.Phase = openrlv1alpha1.PhasePlacing
			status.ClaimName, status.NodeName, status.GPUUUIDs = "", "", nil
			status.PodName = podName
			status.Reason = "PodCreated"
			if worker.Spec.QueueName != "" {
				setCondition(status, metav1.ConditionFalse, "SchedulingGated", "SchedulingGated: waiting for admission on "+worker.Spec.QueueName)
			}
		})
	}

	if handled, res, err := r.handleSchedulingGates(ctx, worker, pod, podName); handled {
		return res, err
	}

	claimName := generatedClaimName(pod)
	if detail := unschedulableMessage(pod); detail != "" {
		reason := detail
		if r.GPUResource == "" || acceleratorType(worker) != openrlv1alpha1.AcceleratorTypeGPU {
			reason = placement.Explain(request, fleet, detail)
		}
		wasGated := isSchedulingGated(worker)
		if !wasGated && r.expired(worker) {
			return ctrl.Result{}, r.fail(ctx, worker, "Unschedulable", reason)
		}
		return ctrl.Result{RequeueAfter: r.RetryInterval}, r.patchStatus(ctx, worker, func(status *openrlv1alpha1.WorkloadStatus) {
			status.Phase = openrlv1alpha1.PhasePending
			status.ClaimName, status.PodName, status.Reason = claimName, podName, reason
			setCondition(status, metav1.ConditionFalse, "Unschedulable", reason)
		})
	}

	return ctrl.Result{}, r.reportPod(ctx, worker, fleet, pod, claimName, podName)
}

func generatedClaimName(pod *corev1.Pod) string {
	for _, st := range pod.Status.ResourceClaimStatuses {
		if st.Name == podClaimName && st.ResourceClaimName != nil && *st.ResourceClaimName != "" {
			return *st.ResourceClaimName
		}
	}
	return ""
}

type placementScope struct {
	worker  *openrlv1alpha1.Workload
	request placement.Request
	fleet   *placement.Fleet

	pod       *corev1.Pod
	podName   string
	claimName string
}

type placementPhaseResult struct {
	done   bool
	result ctrl.Result
}

type placementPhase func(context.Context, *placementScope) (placementPhaseResult, error)

// place drives one worker through an ordered lifecycle of independently testable phases.
func (r *WorkloadReconciler) place(ctx context.Context, worker *openrlv1alpha1.Workload, request placement.Request, fleet *placement.Fleet) (ctrl.Result, error) {
	scope := &placementScope{
		worker:    worker,
		request:   request,
		fleet:     fleet,
		podName:   workerPodName(worker),
		claimName: worker.Status.ClaimName,
	}

	// Reconcile through ordered phases, mirroring the structure used by mature Kubernetes controllers.
	phases := []placementPhase{
		r.validatePlacement,
		r.resolvePlacementPod,
		r.repairPlacementAssignment,
		r.applyPlacementFallbacks,
		r.ensurePlacementClaim,
		r.reconcilePlacementPod,
		r.reportPlacement,
	}
	for _, phase := range phases {
		outcome, err := phase(ctx, scope)
		if err != nil || outcome.done {
			return outcome.result, err
		}
	}
	return ctrl.Result{}, nil
}

func (r *WorkloadReconciler) validatePlacement(ctx context.Context, scope *placementScope) (placementPhaseResult, error) {
	return r.validateWorkerSpec(ctx, scope.worker, scope.request)
}

func (r *WorkloadReconciler) resolvePlacementPod(ctx context.Context, scope *placementScope) (placementPhaseResult, error) {
	pod, done, err := r.resolveWorkerPod(ctx, scope.worker, scope.podName)
	if done != nil {
		return placementPhaseResult{done: true, result: *done}, err
	}
	scope.pod = pod
	return placementPhaseResult{}, err
}

func (r *WorkloadReconciler) repairPlacementAssignment(ctx context.Context, scope *placementScope) (placementPhaseResult, error) {
	worker := scope.worker
	logger := log.FromContext(ctx)

	if scope.pod != nil && scope.pod.Labels[LabelClaim] != "" && scope.pod.Labels[LabelClaim] != scope.claimName {
		// The running pod is the truth; adopting it recovers from a restart
		// that lost an unpatched status.
		scope.claimName = scope.pod.Labels[LabelClaim]
	}
	if scope.claimName != "" {
		if _, live := scope.fleet.Claims[scope.claimName]; !live {
			// The fleet is read from the cache and can lag a claim created
			// last pass. Confirm first, or a false "gone" deletes a live claim.
			if r.claimExists(ctx, scope.claimName) {
				return placementPhaseResult{done: true, result: ctrl.Result{RequeueAfter: r.RetryInterval}}, nil
			}
			// The ledger can outlive its claim, and a booking held there would
			// count against the node's host memory forever.
			logger.Info("assigned claim no longer exists; releasing the seat and re-placing", "claim", scope.claimName, "worker", worker.Name)
			if err := r.releaseSeatAndReclaim(ctx, scope.claimName, worker.Name); err != nil {
				return placementPhaseResult{}, err
			}
			scope.claimName = ""
			// Record the loss now. A re-cut reuses the claim's name, and the
			// later Pending or Failed patches touch neither claim nor node,
			// so this is the only transition that releases the placement.
			if err := r.patchStatus(ctx, worker, func(status *openrlv1alpha1.WorkloadStatus) {
				status.Phase = openrlv1alpha1.PhasePending
				status.ClaimName, status.AssignmentID, status.NodeName = "", "", ""
				status.Reason = "ReplacingLostClaim: the assigned claim no longer exists"
			}); err != nil {
				return placementPhaseResult{}, err
			}
		}
	}
	// One seat per worker. Any other seat under this name is stale, left by
	// a lost status write after a move or by an earlier workload with the
	// same name.
	seated, err := r.seatedClaims(ctx, worker.Name)
	if err != nil {
		return placementPhaseResult{}, err
	}
	for _, stray := range seated {
		if stray == scope.claimName {
			continue
		}
		// Unassigned but seated on our own claim means the status write
		// after the cut was lost. The re-cut below adopts it, so leave it.
		if scope.claimName == "" && stray == claimNameFor(worker) {
			continue
		}
		logger.Info("releasing a stray seat", "claim", stray, "worker", worker.Name)
		if err := r.releaseSeatAndReclaim(ctx, stray, worker.Name); err != nil {
			return placementPhaseResult{}, err
		}
	}
	return placementPhaseResult{}, nil
}

// claimExists reads one claim past the cache. Terminating counts as gone.
func (r *WorkloadReconciler) claimExists(ctx context.Context, claimName string) bool {
	var claim resourcev1.ResourceClaim
	err := r.fleetReader().Get(ctx, types.NamespacedName{Namespace: r.Namespace, Name: claimName}, &claim)
	return err == nil && claim.DeletionTimestamp == nil
}

func (r *WorkloadReconciler) applyPlacementFallbacks(ctx context.Context, scope *placementScope) (placementPhaseResult, error) {
	abandoned, err := r.abandonWedgedClaim(ctx, scope.worker, scope.fleet, scope.claimName, scope.pod)
	if err != nil {
		return placementPhaseResult{}, err
	}
	if abandoned {
		return placementPhaseResult{done: true, result: ctrl.Result{RequeueAfter: r.RetryInterval}}, nil
	}

	scope.claimName, err = r.fallBackToSharing(ctx, scope.worker, scope.request, scope.fleet, scope.claimName, scope.pod)
	return placementPhaseResult{}, err
}

func (r *WorkloadReconciler) ensurePlacementClaim(ctx context.Context, scope *placementScope) (placementPhaseResult, error) {
	worker := scope.worker
	if scope.claimName == "" {
		claim, seat, verb, err := r.assign(ctx, worker, scope.request, scope.fleet)
		if errors.Is(err, errClaimTerminating) {
			// This is a wait, not a capacity verdict, so the placement
			// timeout does not apply.
			reason := "WaitingForPredecessorClaim: " + err.Error()
			return placementPhaseResult{done: true, result: ctrl.Result{RequeueAfter: r.RetryInterval}}, r.patchStatus(ctx, worker, func(status *openrlv1alpha1.WorkloadStatus) {
				status.Phase, status.Reason = openrlv1alpha1.PhasePending, reason
				setCondition(status, metav1.ConditionFalse, "WaitingForPredecessorClaim", reason)
			})
		}
		if err != nil {
			return placementPhaseResult{}, err
		}
		if claim == nil {
			reason := placement.Explain(scope.request, scope.fleet, "")
			if r.expired(worker) {
				return placementPhaseResult{done: true}, r.fail(ctx, worker, "Unsatisfiable", reason)
			}
			return placementPhaseResult{done: true, result: ctrl.Result{RequeueAfter: r.RetryInterval}}, r.markPending(ctx, worker, reason)
		}
		scope.claimName = claim.Name

		return placementPhaseResult{}, r.patchStatus(ctx, worker, func(status *openrlv1alpha1.WorkloadStatus) {
			status.Phase = openrlv1alpha1.PhasePlacing
			status.ClaimName = scope.claimName
			status.AssignmentID = seat.AssignmentID
			status.Reason = verb
		})
	}
	// Adopt the recorded seat. This also heals a retained or pod-adopted claim.
	_, seat, err := r.ensureSeat(ctx, scope.claimName, newSeat(worker, scope.request), true)
	if err == errBookingContended {
		reason := "SeatLost: the ledger is contended; the booking will be retried"
		return placementPhaseResult{done: true, result: ctrl.Result{RequeueAfter: r.RetryInterval}}, r.markPending(ctx, worker, reason)
	}
	if err != nil {
		return placementPhaseResult{}, err
	}
	if worker.Status.AssignmentID == seat.AssignmentID && worker.Status.ClaimName == scope.claimName {
		return placementPhaseResult{}, nil
	}
	return placementPhaseResult{}, r.patchStatus(ctx, worker, func(status *openrlv1alpha1.WorkloadStatus) {
		status.ClaimName = scope.claimName
		status.AssignmentID = seat.AssignmentID
	})
}

func (r *WorkloadReconciler) reconcilePlacementPod(ctx context.Context, scope *placementScope) (placementPhaseResult, error) {
	worker := scope.worker
	if scope.pod != nil && scope.pod.Labels[LabelClaim] != "" && scope.pod.Labels[LabelClaim] != scope.claimName {
		// A pod's spec.resourceClaims is immutable, so a re-placed worker's
		// old pod can never reach the new claim: delete it and rebuild next pass.
		log.FromContext(ctx).Info("pod is bound to a stale claim; recreating it", "pod", scope.podName, "was", scope.pod.Labels[LabelClaim], "now", scope.claimName, "worker", worker.Name)
		if err := r.Delete(ctx, scope.pod); err != nil && !apierrors.IsNotFound(err) {
			return placementPhaseResult{}, err
		}
		return placementPhaseResult{done: true}, r.patchStatus(ctx, worker, func(status *openrlv1alpha1.WorkloadStatus) {
			status.Phase = openrlv1alpha1.PhasePlacing
			status.ClaimName = scope.claimName
			status.Reason = "RecreatingPodOnNewClaim"
		})
	}

	if scope.pod == nil {
		if err := r.createPod(ctx, worker, scope.podName, scope.claimName, false, placement.PreferTightFit(scope.fleet, scope.request)); err != nil {
			return placementPhaseResult{}, err
		}
		return placementPhaseResult{done: true}, r.patchStatus(ctx, worker, func(status *openrlv1alpha1.WorkloadStatus) {
			status.Phase = openrlv1alpha1.PhasePlacing
			status.ClaimName = scope.claimName
			status.PodName = scope.podName
			status.Reason = "PodCreated"
		})
	}
	return placementPhaseResult{}, nil
}

func (r *WorkloadReconciler) reportPlacement(ctx context.Context, scope *placementScope) (placementPhaseResult, error) {
	if detail := unschedulableMessage(scope.pod); detail != "" {
		reason := placement.Explain(scope.request, scope.fleet, detail)
		if !isSchedulingGated(scope.worker) && r.expired(scope.worker) {
			return placementPhaseResult{done: true}, r.fail(ctx, scope.worker, "Unschedulable", reason)
		}
		return placementPhaseResult{done: true, result: ctrl.Result{RequeueAfter: r.RetryInterval}}, r.patchStatus(ctx, scope.worker, func(status *openrlv1alpha1.WorkloadStatus) {
			status.Phase = openrlv1alpha1.PhasePending
			status.ClaimName, status.PodName, status.Reason = scope.claimName, scope.podName, reason
			setCondition(status, metav1.ConditionFalse, "Unschedulable", reason)
		})
	}

	err := r.reportPod(ctx, scope.worker, scope.fleet, scope.pod, scope.claimName, scope.podName)
	return placementPhaseResult{done: true}, err
}

// resolveWorkerPod fetches the worker's pod and checks it belongs to this
// worker. A pod with this name but another worker's label is a naming
// collision: the workload is marked Failed and the pod is left alone. A pod
// owned by an earlier incarnation of this worker is deleted, because its
// seat and assignment belonged to the old CR; the next pass creates a fresh
// one. If done is non-nil, place() returns it immediately.
func (r *WorkloadReconciler) resolveWorkerPod(ctx context.Context, worker *openrlv1alpha1.Workload, podName string) (*corev1.Pod, *ctrl.Result, error) {
	pod, err := r.findPod(ctx, podName)
	if err != nil {
		return nil, &ctrl.Result{}, err
	}
	if pod == nil {
		return nil, nil, nil
	}
	if pod.Labels[LabelWorker] != "" && pod.Labels[LabelWorker] != sanitizeLabel(worker.Name) {
		return nil, &ctrl.Result{}, r.fail(ctx, worker, "PodConflict",
			fmt.Sprintf("pod %s belongs to worker %s", podName, pod.Labels[LabelWorker]))
	}
	if owner := metav1.GetControllerOf(pod); owner != nil && owner.UID != worker.UID {
		log.FromContext(ctx).Info("pod belongs to a previous incarnation; replacing it", "pod", podName, "worker", worker.Name)
		if err := r.Delete(ctx, pod, client.Preconditions{UID: &pod.UID}); err != nil && !apierrors.IsNotFound(err) {
			return nil, &ctrl.Result{}, err
		}
		// No requeue: the deletion event re-enqueues through Owns.
		return nil, &ctrl.Result{}, r.patchStatus(ctx, worker, func(status *openrlv1alpha1.WorkloadStatus) {
			status.Phase = openrlv1alpha1.PhasePlacing
			status.Reason = "ReplacingPredecessorPod"
		})
	}
	return pod, nil, nil
}

// wedgeGracePeriod is how long an *allocated* claim's pod may sit
// unschedulable before the claim is declared wedged and abandoned. Not an
// autoscaler wait: it only distinguishes a stuck pod from pod-turnover
// transients -- a terminating predecessor holds its memory request until it
// is gone, and abandoning an allocated claim over that would churn a GPU.
// The pending-claim fallback takes the same verdict with no debounce: a
// misread there costs a detour onto a shared seat, not a freed device.
const wedgeGracePeriod = 2 * time.Minute

// abandonWedgedClaim frees a worker whose *allocated* claim can no longer
// host its pod. The claim pins one node; if kube-scheduler has refused the
// pod there past the wedge grace (host memory taken between pod
// incarnations, the node gone -- Spot preemption), nothing else can unpin
// it. The pod never started, so no process holds the device: delete the pod
// and claim, free the seat, clear the assignment, and the next pass starts
// over with fresh tiers.
func (r *WorkloadReconciler) abandonWedgedClaim(ctx context.Context, worker *openrlv1alpha1.Workload, fleet *placement.Fleet, claimName string, pod *corev1.Pod) (bool, error) {
	if claimName == "" || pod == nil {
		return false, nil
	}
	if claim := fleet.Claims[claimName]; claim == nil || !claim.Allocated() {
		return false, nil // pending claims are fallBackToSharing's to handle
	}
	stuck := unschedulableSince(pod)
	if stuck.IsZero() || time.Since(stuck) < wedgeGracePeriod {
		return false, nil
	}

	log.FromContext(ctx).Info("abandoning a wedged allocated claim",
		"worker", worker.Name, "claim", claimName, "unschedulable", time.Since(stuck).Round(time.Second), "detail", unschedulableMessage(pod))
	if err := r.Delete(ctx, pod, client.Preconditions{UID: &pod.UID}); err != nil && !apierrors.IsNotFound(err) {
		return false, err
	}
	// releaseSeatAndReclaim deletes the claim only when this was its last
	// seat: a shared claim still backs its co-tenants, who lose nothing but us.
	if err := r.releaseSeatAndReclaim(ctx, claimName, worker.Name); err != nil {
		return false, err
	}
	return true, r.patchStatus(ctx, worker, func(status *openrlv1alpha1.WorkloadStatus) {
		status.Phase = openrlv1alpha1.PhasePending
		status.ClaimName, status.PodName, status.AssignmentID, status.NodeName = "", "", "", ""
		status.Reason = "ReplacingWedgedClaim: the allocated node refused the pod past the grace"
	})
}

// fallBackToSharing is the fall-back-to-sharing move, triggered by
// kube-scheduler's verdict and nothing else: a dedicated claim DRA has not
// satisfied, whose pod is marked unschedulable, moves its worker onto an
// allocated claim -- new seat booked first, then the old one released; the
// stale-pod branch swaps the pod. No timer: on a fixed fleet waiting is dead
// time, and the verdict is the event that says the cluster has no free
// device now. Returns the (possibly new) claim.
func (r *WorkloadReconciler) fallBackToSharing(ctx context.Context, worker *openrlv1alpha1.Workload, request placement.Request, fleet *placement.Fleet, claimName string, pod *corev1.Pod) (string, error) {
	if claimName == "" {
		return claimName, nil
	}
	if fleet.Claims[claimName].Allocated() {
		return claimName, nil // a satisfied claim is home, not a fallback case
	}
	// Only an unschedulable pod falls back: a finished pod's deallocated
	// claim is terminal, not pending, and a pod without kube-scheduler's
	// verdict yet is not stuck.
	if pod == nil || unschedulableMessage(pod) == "" {
		return claimName, nil
	}
	target, seat, err := r.joinExistingClaim(ctx, worker, request, fleet, claimName)
	if err != nil {
		return "", err
	}
	if target == nil {
		return claimName, nil // no eligible ledger, or lost the booking race
	}
	// Recheck the dedicated claim past the cache: if it allocated while the
	// seat was booked, prefer it and give the speculative seat back.
	var fresh resourcev1.ResourceClaim
	if err := r.fleetReader().Get(ctx, types.NamespacedName{Namespace: r.Namespace, Name: claimName}, &fresh); err == nil && fresh.Status.Allocation != nil {
		if err := r.releaseSeatAndReclaim(ctx, target.Name, worker.Name); err != nil {
			return "", err
		}
		return claimName, nil
	}
	log.FromContext(ctx).Info("moving pending worker to a shared claim",
		"worker", worker.Name, "from", claimName, "to", target.Name)
	if err := r.patchStatus(ctx, worker, func(status *openrlv1alpha1.WorkloadStatus) {
		status.Phase = openrlv1alpha1.PhasePlacing
		status.ClaimName = target.Name
		status.AssignmentID = seat.AssignmentID
		status.Reason = "SharedOnUnschedulable"
	}); err != nil {
		return "", err
	}
	// Reclaiming the abandoned dedicated claim inline also retracts the
	// autoscale signal the moment we stop wanting the node.
	if err := r.releaseSeatAndReclaim(ctx, claimName, worker.Name); err != nil {
		return "", err
	}
	return target.Name, nil
}

// workerFinalizer is the deleted-worker seat guarantee: the CR -- and with
// it, the memory booking -- survives until its pod is verifiably gone.
const workerFinalizer = "openrl.io/placement"

// teardown drives a deleting worker: delete its pod, wait until it is gone,
// release its seats, then remove the finalizer.
func (r *WorkloadReconciler) teardown(ctx context.Context, worker *openrlv1alpha1.Workload) (ctrl.Result, error) {
	if !controllerutil.ContainsFinalizer(worker, workerFinalizer) {
		return ctrl.Result{}, nil
	}
	pod, err := r.findPod(ctx, workerPodName(worker))
	if err != nil {
		return ctrl.Result{}, err
	}
	if pod != nil && pod.Labels[LabelWorker] == sanitizeLabel(worker.Name) {
		if pod.DeletionTimestamp.IsZero() {
			if err := r.Delete(ctx, pod); err != nil && !apierrors.IsNotFound(err) {
				return ctrl.Result{}, err
			}
		}
		// Still terminating: the seat stays booked until it is gone.
		return ctrl.Result{RequeueAfter: r.RetryInterval}, nil
	}
	if r.GPUResource != "" || acceleratorType(worker) == openrlv1alpha1.AcceleratorTypeTPU {
		// Device-plugin GPUs and TPUs own no ResourceClaimTemplate or ClaimLedger seats.
	} else if !requestFrom(worker).Shareable {
		tmpl := &resourcev1.ResourceClaimTemplate{
			ObjectMeta: metav1.ObjectMeta{Name: claimNameFor(worker), Namespace: r.Namespace},
		}
		if err := r.Delete(ctx, tmpl); err != nil && !apierrors.IsNotFound(err) {
			return ctrl.Result{}, err
		}
	} else {
		// Release every ClaimLedger seat under this worker name, not just
		// status.ClaimName: an earlier move may have left a seat behind.
		seated, err := r.seatedClaims(ctx, worker.Name)
		if err != nil {
			return ctrl.Result{}, err
		}
		if worker.Status.ClaimName != "" {
			seated = append(seated, worker.Status.ClaimName)
		}
		for _, claimName := range seated {
			if err := r.releaseSeatAndReclaim(ctx, claimName, worker.Name); err != nil {
				return ctrl.Result{}, err
			}
		}
	}
	if err := r.patchStatus(ctx, worker, func(status *openrlv1alpha1.WorkloadStatus) {
		if status.PlacedAt != nil && status.ReleasedAt == nil {
			now := metav1.Now()
			status.ReleasedAt = &now
		}
	}); err != nil {
		return ctrl.Result{}, err
	}
	controllerutil.RemoveFinalizer(worker, workerFinalizer)
	return ctrl.Result{}, r.Update(ctx, worker)
}

// joinExistingClaim books a seat on the claim SelectClaim proposes, re-reads
// the fleet to verify concurrent bookings did not overcommit the node, and
// keeps the caller's fleet snapshot current. A ledger that refuses the
// booking -- full, retiring, or holding an exclusive resident -- is dropped
// from the candidates and selection runs again, so losing one race does not
// cut a dedicated claim while another ledger has room.
//
// Because both racers write their seat before either re-reads, at least the
// second reader sees the union across all claims on the node and yields.
// Simultaneous racers may both observe the overcommit and both release their
// seats; that double yield is benign and intentional.
func (r *WorkloadReconciler) joinExistingClaim(ctx context.Context, worker *openrlv1alpha1.Workload, request placement.Request, fleet *placement.Fleet, current string) (*placement.Claim, *openrlv1alpha1.Seat, error) {
	candidates := *fleet
	candidates.Claims = maps.Clone(fleet.Claims)
	var target *placement.Claim
	var seat *openrlv1alpha1.Seat
	for {
		target = placement.SelectClaim(request, &candidates)
		if target == nil || target.Name == current {
			return nil, nil, nil
		}
		var err error
		_, seat, err = r.ensureSeat(ctx, target.Name, newSeat(worker, request), false)
		if err == errBookingContended {
			delete(candidates.Claims, target.Name)
			continue
		}
		if err != nil {
			return nil, nil, err
		}
		break
	}
	fresh, err := r.readFleet(ctx)
	if err != nil {
		return nil, nil, errors.Join(err, r.releaseSeatAndReclaim(ctx, target.Name, worker.Name))
	}
	joined := fresh.Claims[target.Name]
	var node *placement.Node
	if joined != nil {
		node = fresh.Nodes[joined.Node]
	}
	if joined == nil || (node != nil && node.HostMemoryBytes > 0 && fresh.NodeHostBytes(node) > node.HostMemoryBytes) {
		if err := r.releaseSeatAndReclaim(ctx, target.Name, worker.Name); err != nil {
			return nil, nil, err
		}
		return nil, nil, nil
	}
	*fleet = *fresh
	return joined, seat, nil
}

// assign orders joining and claim creation according to the configured strategy.
func (r *WorkloadReconciler) assign(ctx context.Context, worker *openrlv1alpha1.Workload, request placement.Request, fleet *placement.Fleet) (*placement.Claim, *openrlv1alpha1.Seat, string, error) {
	switch r.PlacementStrategy {
	case placement.StrategySpread:
		return r.cutDedicatedClaim(ctx, worker, request, fleet)
	case "", placement.StrategyBinPack:
		target, seat, err := r.joinExistingClaim(ctx, worker, request, fleet, "")
		if err != nil {
			return nil, nil, "", err
		}
		if target != nil {
			log.FromContext(ctx).Info("packing onto an existing claim", "claim", target.Name, "worker", worker.Name)
			return target, seat, "JoinedClaim: " + target.Name, nil
		}
		return r.cutDedicatedClaim(ctx, worker, request, fleet)
	default:
		return nil, nil, "", fmt.Errorf("unsupported placement strategy %q", r.PlacementStrategy)
	}
}

// errClaimTerminating means the worker's previous dedicated claim is still
// being deleted. It is a wait, not a capacity verdict.
var errClaimTerminating = errors.New("the worker's previous claim is still being deleted")

// cutDedicatedClaim books the first seat, then creates an ordered set of DRA alternatives.
func (r *WorkloadReconciler) cutDedicatedClaim(ctx context.Context, worker *openrlv1alpha1.Workload, request placement.Request, fleet *placement.Fleet) (*placement.Claim, *openrlv1alpha1.Seat, string, error) {
	tiers := placement.Tiers(request, placement.Catalog(fleet, request))
	if len(tiers) == 0 {
		return nil, nil, "", nil
	}

	name := claimNameFor(worker)
	// The name is UID-derived, so an existing claim is this worker's own,
	// either created earlier or abandoned and still terminating. Check before
	// booking a seat, so a wait does not leave a ledger with no claim.
	var existing resourcev1.ResourceClaim
	err := r.fleetReader().Get(ctx, types.NamespacedName{Namespace: r.Namespace, Name: name}, &existing)
	switch {
	case err == nil && existing.DeletionTimestamp != nil:
		return nil, nil, "", errClaimTerminating
	case err != nil && !apierrors.IsNotFound(err):
		return nil, nil, "", fmt.Errorf("read claim %s: %w", name, err)
	}
	found := err == nil

	claim := &placement.Claim{Name: name}
	claim.Book(request.WorkerID, request.OwnerKey(), request.HostRequestBytes, request.Shareable)
	claimLedger, seat, err := r.ensureSeat(ctx, name, newSeat(worker, request), true)
	if err != nil {
		return nil, nil, "", err
	}

	summary := tierSummary(tiers)
	verb := "CreatedClaim: " + summary
	if found {
		// Adopt the cluster's copy -- it may already be allocated.
		adopted := claimFrom(&existing)
		adopted.Book(request.WorkerID, request.OwnerKey(), request.HostRequestBytes, request.Shareable)
		fleet.Claims[adopted.Name] = adopted
		return adopted, seat, verb, nil
	}
	log.FromContext(ctx).Info("cutting a claim", "claim", name, "worker", worker.Name, "tiers", summary)

	body := r.buildClaim(name, tiers)
	// The ledger owns the claim. Retirement still deletes the ledger first --
	// its absence stays the tombstone joiners honor -- and if the controller
	// crashes before the follow-up claim delete, garbage collection finishes
	// the job instead of leaving an allocated device orphaned.
	body.OwnerReferences = []metav1.OwnerReference{{
		APIVersion: openrlv1alpha1.GroupVersion.String(),
		Kind:       "ClaimLedger",
		Name:       claimLedger.Name,
		UID:        claimLedger.UID,
	}}
	// The consistent read above said absent and one worker never reconciles
	// concurrently, so AlreadyExists here is a real error.
	if err := r.Create(ctx, body); err != nil {
		return nil, nil, "", fmt.Errorf("create claim %s: %w", name, err)
	}
	fleet.Claims[name] = claim
	return claim, seat, verb, nil
}

// tierSummary renders the ordered alternatives for logs and status.
func tierSummary(tiers []placement.Tier) string {
	names := make([]string, len(tiers))
	for i, tier := range tiers {
		names[i] = tier.Name
	}
	return strings.Join(names, "|")
}

func (r *WorkloadReconciler) createPod(ctx context.Context, worker *openrlv1alpha1.Workload, podName, claimName string, useTemplate bool, prefs []placement.NodePreference) error {
	pod, err := r.renderPod(worker, podName, claimName, useTemplate, prefs)
	return r.submitPod(ctx, worker, podName, pod, err)
}

// submitPod creates a rendered pod, or records why it could not be rendered.
func (r *WorkloadReconciler) submitPod(ctx context.Context, worker *openrlv1alpha1.Workload, podName string, pod *corev1.Pod, err error) error {
	if err != nil {
		// Record the failure, then still return the error: a nil return here
		// would read as "pod created" and nothing would retry the render.
		if patchErr := r.fail(ctx, worker, "TemplateError", err.Error()); patchErr != nil {
			return patchErr
		}
		return err
	}
	if err := r.Create(ctx, pod); err != nil && !apierrors.IsAlreadyExists(err) {
		return fmt.Errorf("create pod %s: %w", podName, err)
	}
	return nil
}

// findPod returns the worker's pod from the cached client, or nil if it has none.
func (r *WorkloadReconciler) findPod(ctx context.Context, podName string) (*corev1.Pod, error) {
	return r.readPod(ctx, r.Client, podName)
}

func (r *WorkloadReconciler) readPod(ctx context.Context, reader client.Reader, podName string) (*corev1.Pod, error) {
	var pod corev1.Pod
	err := reader.Get(ctx, types.NamespacedName{Namespace: r.Namespace, Name: podName}, &pod)
	if apierrors.IsNotFound(err) {
		return nil, nil
	}
	if err != nil {
		return nil, fmt.Errorf("read pod %s: %w", podName, err)
	}
	return &pod, nil
}

func (r *WorkloadReconciler) reportPod(ctx context.Context, worker *openrlv1alpha1.Workload, fleet *placement.Fleet, pod *corev1.Pod, claimName, podName string) error {
	phase := openrlv1alpha1.PhasePlacing
	reason := ""
	switch pod.Status.Phase {
	case corev1.PodRunning:
		phase = openrlv1alpha1.PhaseRunning
	case corev1.PodSucceeded:
		phase = openrlv1alpha1.PhaseSucceeded
	case corev1.PodFailed:
		phase, reason = openrlv1alpha1.PhaseFailed, "PodFailed"
	}

	node := pod.Spec.NodeName
	if node == "" {
		if claim, ok := fleet.Claims[claimName]; ok {
			node = claim.Node
		}
	}
	var uuids []string
	if node != "" && claimName != "" && len(worker.Status.GPUUUIDs) == 0 {
		var err error
		if uuids, err = r.gpuUUIDs(ctx, claimName); err != nil {
			return err
		}
	}

	return r.patchStatus(ctx, worker, func(status *openrlv1alpha1.WorkloadStatus) {
		status.Phase, status.ClaimName, status.PodName, status.NodeName, status.Reason = phase, claimName, podName, node, reason
		if len(uuids) > 0 {
			status.GPUUUIDs = uuids
		}
		// Plugin requests have a fixed shape. DRA reports the allocated tier.
		if node != "" && r.GPUResource != "" && acceleratorType(worker) == openrlv1alpha1.AcceleratorTypeGPU {
			status.DeviceCount = max(1, worker.Spec.Accelerator.Devices)
			status.MemoryPerDevice = worker.Spec.Accelerator.Memory.String()
		} else if claim, ok := fleet.Claims[claimName]; ok && claim.DeviceCount > 0 {
			status.DeviceCount = int32(claim.DeviceCount)
			status.MemoryPerDevice = gibQuantity(requestFrom(worker).PerDeviceBytes(claim.DeviceCount))
		}
		if phase == openrlv1alpha1.PhaseRunning {
			on := claimName
			if on == "" {
				on = "node " + node
			}
			setCondition(status, metav1.ConditionTrue, "Placed", "worker is running on "+on)
		} else if phase == openrlv1alpha1.PhasePlacing && isSchedulingGated(worker) {
			setCondition(status, metav1.ConditionFalse, "Placing", "scheduling gates cleared")
		}
	})
}

// -- status -------------------------------------------------------------------

func (r *WorkloadReconciler) patchStatus(ctx context.Context, worker *openrlv1alpha1.Workload, mutate func(*openrlv1alpha1.WorkloadStatus)) error {
	before := worker.Status.DeepCopy()
	mutate(&worker.Status)
	trackPlacement(before, &worker.Status, metav1.Now())
	worker.Status.ObservedGeneration = worker.Generation
	// Skip no-op writes: they would re-trigger the watch forever.
	if apiequality.Semantic.DeepEqual(before, &worker.Status) {
		return nil
	}
	if err := r.Status().Update(ctx, worker); err != nil {
		if apierrors.IsConflict(err) {
			// Someone else wrote first; the next reconcile recomputes from scratch.
			return nil
		}
		return fmt.Errorf("patch status of %s: %w", worker.Name, err)
	}
	return nil
}

// trackPlacement stamps the placement interval on every status write. A worker
// is placed when NodeName is set and released when NodeName clears or its claim
// changes. Teardown releases it explicitly, since nothing else changes there.
func trackPlacement(before, after *openrlv1alpha1.WorkloadStatus, now metav1.Time) {
	held := before.NodeName != "" && before.PlacedAt != nil && before.ReleasedAt == nil
	if held && (after.NodeName == "" || (before.ClaimName != "" && after.ClaimName != before.ClaimName)) {
		after.NodeName, after.GPUUUIDs, after.ReleasedAt = "", nil, &now
		return
	}
	if after.NodeName != "" && (after.NodeName != before.NodeName || after.PlacedAt == nil) {
		after.PlacedAt, after.ReleasedAt = &now, nil
	}
}

func (r *WorkloadReconciler) markPending(ctx context.Context, worker *openrlv1alpha1.Workload, reason string) error {
	return r.patchStatus(ctx, worker, func(status *openrlv1alpha1.WorkloadStatus) {
		status.Phase, status.Reason = openrlv1alpha1.PhasePending, reason
		setCondition(status, metav1.ConditionFalse, "WaitingForCapacity", reason)
	})
}

func (r *WorkloadReconciler) fail(ctx context.Context, worker *openrlv1alpha1.Workload, reason, message string) error {
	if r.Recorder != nil {
		r.Recorder.Event(worker, corev1.EventTypeWarning, reason, message)
	}
	return r.patchStatus(ctx, worker, func(status *openrlv1alpha1.WorkloadStatus) {
		status.Phase, status.Reason = openrlv1alpha1.PhaseFailed, message
		setCondition(status, metav1.ConditionFalse, reason, message)
	})
}

func workerExitedCleanly(worker *openrlv1alpha1.Workload, pod *corev1.Pod) bool {
	if pod.Status.Phase == corev1.PodSucceeded {
		return true
	}
	if pod.Spec.RestartPolicy != corev1.RestartPolicyOnFailure && pod.Spec.RestartPolicy != corev1.RestartPolicyNever {
		return false
	}
	name := workerContainerName(worker)
	for _, cs := range pod.Status.ContainerStatuses {
		if cs.Name == name && cs.State.Terminated != nil && cs.State.Terminated.ExitCode == 0 {
			return true
		}
	}
	return false
}

func lostPodReason(worker *openrlv1alpha1.Workload, pod *corev1.Pod) string {
	if pod != nil {
		for _, c := range pod.Status.Conditions {
			if c.Type == corev1.DisruptionTarget && c.Status == corev1.ConditionTrue {
				if c.Message != "" {
					return fmt.Sprintf("%s: %s", c.Reason, c.Message)
				}
				if c.Reason != "" {
					return c.Reason
				}
				return string(corev1.DisruptionTarget)
			}
		}
		if worker.Spec.PodGroup != "" && workerExitedCleanly(worker, pod) {
			return "gang member pod exited cleanly (exit code 0)"
		}
	}
	nonRetriable := worker.Status.PlacedAt != nil || (worker.Spec.PodGroup != "" && worker.Status.PodName != "")
	if nonRetriable && (pod == nil || !pod.DeletionTimestamp.IsZero()) {
		return "worker pod was preempted or deleted"
	}
	return ""
}

// expired reports whether this worker has been waiting past the point where
// "not yet" should be called "no". A placed worker never expires: a True
// condition's age is time spent running, not waiting, so the clock reads
// only time spent continuously unplaced.
func (r *WorkloadReconciler) expired(worker *openrlv1alpha1.Workload) bool {
	if r.PlacementTimeout <= 0 {
		return false
	}
	since := worker.CreationTimestamp.Time
	if condition := apimeta.FindStatusCondition(worker.Status.Conditions, openrlv1alpha1.ConditionPlaced); condition != nil {
		if condition.Status == metav1.ConditionTrue {
			return false
		}
		since = condition.LastTransitionTime.Time
	}
	return time.Since(since) > r.PlacementTimeout
}

func isSchedulingGated(worker *openrlv1alpha1.Workload) bool {
	c := apimeta.FindStatusCondition(worker.Status.Conditions, openrlv1alpha1.ConditionPlaced)
	return c != nil && c.Status == metav1.ConditionFalse && c.Reason == "SchedulingGated"
}

func setCondition(status *openrlv1alpha1.WorkloadStatus, state metav1.ConditionStatus, reason, message string) {
	// Kubernetes rejects condition messages over 32KiB; SetStatusCondition
	// does not truncate.
	if len(message) > 32768 {
		message = message[:32768]
	}
	// Reset LastTransitionTime when leaving SchedulingGated so time spent
	// queued in an external scheduler does not eat into PlacementTimeout.
	if existing := apimeta.FindStatusCondition(status.Conditions, openrlv1alpha1.ConditionPlaced); existing != nil && existing.Reason == "SchedulingGated" && reason != "SchedulingGated" {
		apimeta.RemoveStatusCondition(&status.Conditions, openrlv1alpha1.ConditionPlaced)
	}
	apimeta.SetStatusCondition(&status.Conditions, metav1.Condition{
		Type:    openrlv1alpha1.ConditionPlaced,
		Status:  state,
		Reason:  reason,
		Message: message,
	})
}

// -- wiring --------------------------------------------------------------------

// managedClaims restricts the ResourceClaim watch to the ones this controller
// created, so unrelated DRA traffic does not wake every worker.
func managedClaims() predicate.Predicate {
	return predicate.NewPredicateFuncs(func(obj client.Object) bool {
		return obj.GetLabels()[LabelManaged] == "true"
	})
}

// seatFreed passes ledger events that free a seat: a seat dropped from the
// list, or the ledger retired. A seat added never unblocks a waiting worker,
// so bookings and new ledgers do not wake the fleet.
func seatFreed() predicate.Predicate {
	return predicate.Funcs{
		CreateFunc: func(event.CreateEvent) bool { return false },
		UpdateFunc: func(e event.UpdateEvent) bool {
			before, okBefore := e.ObjectOld.(*openrlv1alpha1.ClaimLedger)
			after, okAfter := e.ObjectNew.(*openrlv1alpha1.ClaimLedger)
			return okBefore && okAfter && len(after.Spec.Seats) < len(before.Spec.Seats)
		},
	}
}

// SetupWithManager registers the reconciler.
func (r *WorkloadReconciler) SetupWithManager(mgr ctrl.Manager) error {
	r.reader = mgr.GetAPIReader()

	// Capacity changes are fleet-wide: a freed claim might unblock any
	// pending worker, so these events wake every worker rather than one.
	wakeAll := handler.EnqueueRequestsFromMapFunc(func(ctx context.Context, _ client.Object) []reconcile.Request {
		var workers openrlv1alpha1.WorkloadList
		if err := mgr.GetClient().List(ctx, &workers, client.InNamespace(r.Namespace)); err != nil {
			return nil
		}
		requests := make([]reconcile.Request, 0, len(workers.Items))
		for i := range workers.Items {
			requests = append(requests, reconcile.Request{
				NamespacedName: types.NamespacedName{Namespace: workers.Items[i].Namespace, Name: workers.Items[i].Name},
			})
		}
		return requests
	})

	// Kubelet heartbeats rewrite node status every few seconds; only label
	// and allocatable-memory changes are capacity events worth waking for.
	nodeCapacityChanged := predicate.Or(
		predicate.LabelChangedPredicate{},
		predicate.Funcs{
			UpdateFunc: func(e event.UpdateEvent) bool {
				before, okBefore := e.ObjectOld.(*corev1.Node)
				after, okAfter := e.ObjectNew.(*corev1.Node)
				return okBefore && okAfter && !before.Status.Allocatable.Memory().Equal(*after.Status.Allocatable.Memory())
			},
		},
	)

	b := ctrl.NewControllerManagedBy(mgr).
		For(&openrlv1alpha1.Workload{}).
		Owns(&corev1.Pod{})
	if r.GPUResource == "" {
		b = b.Owns(&resourcev1.ResourceClaimTemplate{}).
			Watches(&resourcev1.ResourceClaim{}, wakeAll, builder.WithPredicates(managedClaims())).
			Watches(&openrlv1alpha1.ClaimLedger{}, wakeAll, builder.WithPredicates(managedClaims(), seatFreed()))
	}
	return b.Watches(&corev1.Node{}, wakeAll, builder.WithPredicates(nodeCapacityChanged)).
		WithOptions(controller.Options{MaxConcurrentReconciles: max(1, r.MaxConcurrentReconciles)}).
		Complete(r)
}
