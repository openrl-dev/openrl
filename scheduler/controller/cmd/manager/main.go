// Command manager runs the Open-RL placement controller.
//
// Each Workload becomes a pod with a DRA claim or a device-plugin
// resource request. Kubernetes picks the devices and the node.
package main

import (
	"flag"
	"fmt"
	"os"
	"strconv"
	"strings"
	"time"

	corev1 "k8s.io/api/core/v1"
	"k8s.io/apimachinery/pkg/labels"
	"k8s.io/apimachinery/pkg/runtime"
	utilruntime "k8s.io/apimachinery/pkg/util/runtime"
	"k8s.io/apimachinery/pkg/util/validation"
	clientgoscheme "k8s.io/client-go/kubernetes/scheme"
	ctrl "sigs.k8s.io/controller-runtime"
	"sigs.k8s.io/controller-runtime/pkg/cache"
	"sigs.k8s.io/controller-runtime/pkg/client"
	"sigs.k8s.io/controller-runtime/pkg/healthz"
	"sigs.k8s.io/controller-runtime/pkg/log/zap"
	metricsserver "sigs.k8s.io/controller-runtime/pkg/metrics/server"

	openrlv1alpha1 "github.com/openrl-dev/openrl/scheduler/controller/api/v1alpha1"
	"github.com/openrl-dev/openrl/scheduler/controller/internal/controller"
	"github.com/openrl-dev/openrl/scheduler/controller/internal/placement"
)

var scheme = runtime.NewScheme()

func init() {
	utilruntime.Must(clientgoscheme.AddToScheme(scheme))
	utilruntime.Must(openrlv1alpha1.AddToScheme(scheme))
	// +kubebuilder:scaffold:scheme
}

func main() {
	var (
		metricsAddr      string
		probeAddr        string
		leaderElection   bool
		namespace        string
		deviceClass      string
		deviceDriver     string
		gpuResource      string
		gpuMemoryLabel   string
		requiredQueue    string
		retryInterval    time.Duration
		placementTimeout time.Duration
		strategy         string
		maxSeats         int
		maxConcurrent    int
	)

	flag.StringVar(&metricsAddr, "metrics-bind-address", "0", "Address the metric endpoint binds to; 0 disables it.")
	flag.StringVar(&probeAddr, "health-probe-bind-address", ":8081", "Address the probe endpoint binds to.")
	flag.BoolVar(&leaderElection, "leader-elect", true,
		"Hold a lease before placing. Two controllers placing at once would each decide against a fleet missing the other's bookings.")
	flag.StringVar(&namespace, "namespace", env("OPEN_RL_WORKER_NAMESPACE", "openrl-system"), "Namespace holding workers, claims and pods.")
	flag.StringVar(&deviceClass, "device-class", env("OPEN_RL_DEVICE_CLASS", "gpu.nvidia.com"), "DeviceClass generated claims request.")
	flag.StringVar(&deviceDriver, "device-driver", env("OPEN_RL_DEVICE_DRIVER", ""), "Driver publishing the ResourceSlices. Defaults to the device class.")
	flag.StringVar(&gpuResource, "gpu-resource", env("OPEN_RL_GPU_RESOURCE", ""), "Device-plugin extended resource for dedicated GPUs (e.g. nvidia.com/gpu). Empty uses DRA and supports sharing.")
	flag.StringVar(&gpuMemoryLabel, "gpu-memory-label", env("OPEN_RL_GPU_MEMORY_LABEL", ""), "Optional node label with minimum per-GPU memory in MiB in device-plugin mode (e.g. nvidia.com/gpu.memory). Empty skips memory node affinity.")
	flag.StringVar(&requiredQueue, "required-queue", env("OPEN_RL_KUEUE_QUEUE", ""), "Only accept workers targeting this LocalQueue. Empty allows any queue or none.")
	flag.DurationVar(&retryInterval, "retry-interval", envDuration("OPEN_RL_RECONCILE_INTERVAL", 10*time.Second), "How often an unplaced worker is retried.")
	flag.DurationVar(&placementTimeout, "placement-timeout", envDuration("OPEN_RL_PLACEMENT_TIMEOUT", 15*time.Minute),
		"How long a worker may go unplaced before the request is declared unsatisfiable. 0 waits forever.")
	flag.StringVar(&strategy, "placement-strategy", env("OPEN_RL_PLACEMENT_STRATEGY", string(placement.StrategyBinPack)),
		"binpack shares eligible FFT claims first; spread requests a GPU first, then falls back to FFT sharing. LoRA never shares.")
	flag.IntVar(&maxSeats, "max-seats-per-claim", envInt("OPEN_RL_MAX_SEATS_PER_CLAIM", 0),
		"Most workers that may share one claim; 0 is no limit, 1 is exclusive placement. A worker that finds every eligible claim full cuts its own and waits Pending until a GPU is added or a seat frees, or fails at the placement timeout.")
	flag.IntVar(&maxConcurrent, "max-concurrent-reconciles", envInt("OPEN_RL_MAX_CONCURRENT_RECONCILES", 4),
		"How many workers place at once. Seat booking is CAS-arbitrated, so concurrency risks only transient over-cut claims, which the sharing fallback drains.")

	opts := zap.Options{Development: false}
	opts.BindFlags(flag.CommandLine)
	flag.Parse()

	ctrl.SetLogger(zap.New(zap.UseFlagOptions(&opts)))
	setupLog := ctrl.Log.WithName("setup")

	if gpuResource != "" {
		domain, _, qualified := strings.Cut(gpuResource, "/")
		if !qualified || strings.HasPrefix(gpuResource, "requests.") || strings.HasSuffix(domain, "kubernetes.io") ||
			len(validation.IsQualifiedName(gpuResource)) != 0 ||
			(gpuMemoryLabel != "" && len(validation.IsQualifiedName(gpuMemoryLabel)) != 0) {
			setupLog.Error(fmt.Errorf("invalid GPU resource %q or memory label %q", gpuResource, gpuMemoryLabel), "check device plugin configuration")
			os.Exit(1)
		}
	}
	if requiredQueue != "" && (len(requiredQueue) > 63 || len(validation.IsDNS1123Subdomain(requiredQueue)) != 0) {
		setupLog.Error(fmt.Errorf("invalid required queue %q", requiredQueue), "LocalQueue name must fit a pod label")
		os.Exit(1)
	}

	if deviceDriver == "" {
		deviceDriver = deviceClass
	}
	parsedStrategy, err := placement.ParseStrategy(strategy)
	if err != nil {
		setupLog.Error(err, "invalid placement strategy")
		os.Exit(1)
	}
	if maxSeats < 0 {
		setupLog.Error(fmt.Errorf("max-seats-per-claim is %d", maxSeats), "the seat limit must be 0 (no limit) or positive")
		os.Exit(1)
	}

	// Time-slice seat accounting needs every pod's host memory request.
	// In device-plugin mode kube-scheduler checks capacity, so a team's
	// scheduler only needs to watch pods in its own namespace.
	byObject := map[client.Object]cache.ByObject{
		&corev1.Node{}: {Label: labels.SelectorFromSet(labels.Set{controller.NodeLabelEnabled: "true"})},
	}
	if gpuResource == "" {
		byObject[&corev1.Pod{}] = cache.ByObject{Namespaces: map[string]cache.Config{cache.AllNamespaces: {}}}
	}
	mgr, err := ctrl.NewManager(ctrl.GetConfigOrDie(), ctrl.Options{
		Scheme:                  scheme,
		Metrics:                 metricsserver.Options{BindAddress: metricsAddr},
		HealthProbeBindAddress:  probeAddr,
		LeaderElection:          leaderElection,
		LeaderElectionNamespace: namespace,
		LeaderElectionID:        "placement.openrl.io",
		// Workers, claims, pods and ConfigMaps are all namespaced; nodes and
		// ResourceSlices are cluster-scoped. Nodes are cached only if the
		// operator opted them in: placement never reads any other node, and an
		// unfiltered informer would deliver every kubelet heartbeat in the
		// cluster to this controller's watch.
		Cache: cache.Options{
			DefaultNamespaces: map[string]cache.Config{namespace: {}},
			ByObject:          byObject,
		},
	})
	if err != nil {
		setupLog.Error(err, "cannot start manager")
		os.Exit(1)
	}

	reconciler := &controller.WorkloadReconciler{
		Client:                  mgr.GetClient(),
		Recorder:                mgr.GetEventRecorderFor("scheduler"),
		Namespace:               namespace,
		DeviceClass:             deviceClass,
		DeviceDriver:            deviceDriver,
		GPUResource:             corev1.ResourceName(gpuResource),
		GPUMemoryLabel:          gpuMemoryLabel,
		RequiredQueue:           requiredQueue,
		TPUMemory:               controller.DefaultTPUMemory,
		RetryInterval:           retryInterval,
		PlacementTimeout:        placementTimeout,
		PlacementStrategy:       parsedStrategy,
		MaxSeatsPerClaim:        maxSeats,
		MaxConcurrentReconciles: maxConcurrent,
	}
	if err := reconciler.SetupWithManager(mgr); err != nil {
		setupLog.Error(err, "cannot set up the Workload controller")
		os.Exit(1)
	}
	// +kubebuilder:scaffold:builder

	if err := mgr.AddHealthzCheck("healthz", healthz.Ping); err != nil {
		setupLog.Error(err, "cannot add health check")
		os.Exit(1)
	}
	if err := mgr.AddReadyzCheck("readyz", healthz.Ping); err != nil {
		setupLog.Error(err, "cannot add ready check")
		os.Exit(1)
	}

	setupLog.Info("placing workers", "namespace", namespace, "deviceClass", deviceClass, "deviceDriver", deviceDriver,
		"gpuResource", gpuResource, "gpuMemoryLabel", gpuMemoryLabel, "requiredQueue", requiredQueue, "strategy", strategy, "maxSeatsPerClaim", maxSeats)
	if err := mgr.Start(ctrl.SetupSignalHandler()); err != nil {
		setupLog.Error(err, "manager exited")
		os.Exit(1)
	}
}

func env(key, fallback string) string {
	if value := os.Getenv(key); value != "" {
		return value
	}
	return fallback
}

// envDuration reads a Go duration ("30s", "15m") from the environment.
func envDuration(key string, fallback time.Duration) time.Duration {
	if parsed, err := time.ParseDuration(os.Getenv(key)); err == nil {
		return parsed
	}
	return fallback
}

// envInt reads an integer from the environment.
func envInt(key string, fallback int) int {
	if parsed, err := strconv.Atoi(os.Getenv(key)); err == nil {
		return parsed
	}
	return fallback
}
