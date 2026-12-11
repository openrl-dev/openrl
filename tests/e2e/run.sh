#!/usr/bin/env bash
# Build, deploy, and run E2E pytest suites against any GKE/Kubernetes cluster.
#
#   ./tests/e2e/run.sh status
#   ./tests/e2e/run.sh test --suite gpu                     # dev loop against e2e-dev
#   ./tests/e2e/run.sh test --build --deploy --suite gpu    # rebuild + deploy + test
#   ./tests/e2e/run.sh test --ci --suite gpu                # fresh ns, build, deploy, test, teardown
#   ./tests/e2e/run.sh test --ci --suite gpu --project P --cluster C --zone Z
set -euo pipefail

REPO_ROOT="${REPO_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}"
UPSTREAM="ghcr.io/openrl-dev/openrl"
BUILDER="openrl-fast"

usage() {
  cat <<'EOF'
Usage: ./tests/e2e/run.sh <status|build|render|up|test|down> [flags] [-- pytest-args...]

Flags:
  --project PROJ       GCP project (default: inferred from GKE kubectl context)
  --cluster NAME       GKE cluster (fetches credentials via gcloud)
  --zone LOC           GKE zone/region for --cluster (default: $GCP_ZONE / us-central1-a)
  --context CTX        kubectl context (default: current-context)
  --registry REG       Docker registry (default: <region>-docker.pkg.dev/<proj>/open-rl)
  --namespace NS       Isolated namespace (default: e2e-dev)
  --overlay NAME       lora | fft | base (auto-set to fft for --suite fft/tpu-full/full)
  --suite NAME         gpu | tpu | fft | tpu-full | full
  --ci                 Fresh ephemeral namespace, --build --deploy, teardown on exit
  --components LIST    Comma-separated images (default: api-server,server)
  --tag TAG            Image tag (default: dev-MMDDHHMMSS)
  --build / --deploy   Build images and/or deploy overlay before running tests
  --full               Force full Dockerfile build (skip COPY --link overlay)
EOF
}

[[ $# -gt 0 ]] || { usage >&2; exit 2; }
[[ "$1" != "-h" && "$1" != "--help" ]] || { usage; exit 0; }
CMD="$1"; shift

CONTEXT="${KUBE_CONTEXT:-}"; PROJECT="${GCP_PROJECT:-}"; CLUSTER=""; ZONE="${GCP_ZONE:-}"
REGION="${GCP_REGION:-us-central1}"; REGISTRY="${CLOUD_REGISTRY:-}"; AR_REPO="${AR_REPO:-open-rl}"
NAMESPACE="${NAMESPACE:-e2e-dev}"; OVERLAY="${OVERLAY:-lora}"; SUITE=""
COMPONENTS="${COMPONENTS:-}"; TAG="${TAG:-dev-$(date +%m%d%H%M%S)}"
FULL=0; DO_BUILD=0; DO_DEPLOY=0; CI_MODE=0; NS_EXPLICIT=0; OVERLAY_EXPLICIT=0
IMAGES=(); PYTEST_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    --) shift; PYTEST_ARGS=("$@"); break ;;
    --project) PROJECT="$2"; shift 2 ;;       --cluster) CLUSTER="$2"; shift 2 ;;
    --zone) ZONE="$2"; shift 2 ;;             --context) CONTEXT="$2"; shift 2 ;;
    --registry) REGISTRY="$2"; shift 2 ;;     --namespace) NAMESPACE="$2"; NS_EXPLICIT=1; shift 2 ;;
    --overlay) OVERLAY="$2"; OVERLAY_EXPLICIT=1; shift 2 ;; --suite) SUITE="$2"; shift 2 ;;
    --components) COMPONENTS="$2"; shift 2 ;; --tag) TAG="$2"; shift 2 ;;
    --full) FULL=1; shift ;;                  --build) DO_BUILD=1; shift ;;
    --deploy) DO_DEPLOY=1; shift ;;           --ci) CI_MODE=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) echo "Unknown flag: $1" >&2; exit 2 ;;
  esac
done

[[ $OVERLAY_EXPLICIT -eq 0 && ( "$SUITE" == "fft" || "$SUITE" == "tpu-full" || "$SUITE" == "full" ) ]] && OVERLAY="fft"
[[ "$OVERLAY" =~ ^(lora|fft|base)$ ]] || { echo "Invalid --overlay '$OVERLAY'" >&2; exit 2; }
if [[ $CI_MODE -eq 1 ]]; then
  DO_BUILD=1; DO_DEPLOY=1
  [[ $NS_EXPLICIT -eq 1 ]] || NAMESPACE="e2e-ci-$(date +%m%d%H%M%S)"
  [[ "$TAG" == dev-* ]] && TAG="ci-$(date +%m%d%H%M%S)"
  export STEPS="${STEPS:-$([[ "$SUITE" == "full" ]] && echo 15 || echo 5)}"
fi
if [[ -z "$COMPONENTS" ]]; then
  COMPONENTS=$([[ "$SUITE" == "tpu" || "$SUITE" == "tpu-full" ]] && echo "api-server,tpu-trainer,tpu-sampler" || echo "api-server,server")
fi
[[ ( "$SUITE" == "tpu" || "$SUITE" == "tpu-full" ) && -z "${VLLM_ENFORCE_EAGER:-}" ]] && VLLM_ENFORCE_EAGER=0

deps_hash() {
  local name="$1" df="$2" cmd="sha256sum"
  command -v sha256sum >/dev/null 2>&1 || cmd="shasum -a 256"
  case "$name" in
    client)    (cd "$REPO_ROOT" && cat "$df" pyproject.toml uv.lock examples/pyproject.toml examples/uv.lock | $cmd | cut -c1-12) ;;
    scheduler) (cd "$REPO_ROOT" && cat "$df" scheduler/controller/go.mod scheduler/controller/go.sum | $cmd | cut -c1-12) ;;
    *)         (cd "$REPO_ROOT" && cat "$df" pyproject.toml uv.lock | $cmd | cut -c1-12) ;;
  esac
}

component_meta() {
  case "$1" in
    api-server)  echo "src/server/Dockerfile.api_server|.|src" ;;
    server)      echo "src/server/Dockerfile|.|src" ;;
    tpu-trainer) echo "src/server/Dockerfile.tpu|.|src" ;;
    tpu-sampler) echo "src/server/Dockerfile.tpu_sampler|.|src" ;;
    client)      echo "src/server/Dockerfile.client|.|client" ;;
    scheduler)   echo "scheduler/controller/Dockerfile|scheduler/controller|" ;;
    *) echo "Unknown component: $1" >&2; return 1 ;;
  esac
}

resolve_target() {
  if [[ -n "$CLUSTER" ]]; then
    [[ -n "$PROJECT" ]] || { echo "--cluster requires --project" >&2; exit 2; }
    local loc="${ZONE:-$REGION}" flag="--region"
    [[ "$loc" =~ -[a-z]$ ]] && flag="--zone"
    gcloud container clusters get-credentials "$CLUSTER" --project "$PROJECT" "$flag" "$loc" >/dev/null
    CONTEXT="gke_${PROJECT}_${loc}_${CLUSTER}"
  fi
  [[ -n "$CONTEXT" ]] || CONTEXT="$(kubectl config current-context 2>/dev/null || true)"
  if [[ "$CONTEXT" =~ ^gke_([^_]+)_([^_]+)_(.+)$ ]]; then
    PROJECT="${PROJECT:-${BASH_REMATCH[1]}}"
    REGION="${BASH_REMATCH[2]%-[a-z]}"
  elif [[ -n "$ZONE" ]]; then
    REGION="${ZONE%-[a-z]}"
  fi
  REGISTRY="${REGISTRY:-${PROJECT:+${REGION}-docker.pkg.dev/${PROJECT}/${AR_REPO}}}"
  REGISTRY="${REGISTRY%/}"
}

git_main_ref() {
  local r
  for r in upstream/main origin/main main; do
    if (cd "$REPO_ROOT" && git rev-parse --verify "$r" >/dev/null 2>&1); then echo "$r"; return; fi
  done
}

build_one() {
  local name="$1" df ctx stage base="" dhash ref t0 cand main_ref
  IFS='|' read -r df ctx stage <<< "$(component_meta "$name")"
  dhash="deps-$(deps_hash "$name" "$df")"
  ref="${REGISTRY}/${name}:${TAG}"
  main_ref="$(git_main_ref)"

  local overlay_paths=(src/)
  [[ "$stage" == "client" ]] && overlay_paths+=(examples/ tests/ scripts/)
  local dep_files=("$df" pyproject.toml uv.lock examples/pyproject.toml examples/uv.lock)

  local has_deletes=0 deps_changed=0
  if (cd "$REPO_ROOT" && git diff --diff-filter=DR --name-only HEAD -- "${overlay_paths[@]}" 2>/dev/null | grep -q .) || \
     { [[ -n "$main_ref" ]] && (cd "$REPO_ROOT" && git diff --diff-filter=DR --name-only "${main_ref}...HEAD" -- "${overlay_paths[@]}" 2>/dev/null | grep -q .); }; then
    has_deletes=1
  fi
  if (cd "$REPO_ROOT" && git status --porcelain -- "${dep_files[@]}" 2>/dev/null | grep -q .) || \
     { [[ -n "$main_ref" ]] && (cd "$REPO_ROOT" && git diff --name-only "${main_ref}...HEAD" -- "${dep_files[@]}" 2>/dev/null | grep -q .); }; then
    deps_changed=1
  fi

  if [[ $FULL -eq 0 && -n "$stage" && $has_deletes -eq 0 && -f "$REPO_ROOT/src/server/Dockerfile.overlay" ]]; then
    local cands=("${REGISTRY}/${name}:${dhash}")
    [[ $deps_changed -eq 0 ]] && cands+=("${REGISTRY}/${name}:latest" "${UPSTREAM}/${name}:latest")
    for cand in "${cands[@]}"; do
      if docker buildx imagetools inspect "$cand" >/dev/null 2>&1; then base="$cand"; break; fi
    done
  fi

  t0="$(date +%s)"
  if [[ -n "$base" ]]; then
    echo "[e2e] build ${name} (overlay on ${base}) -> ${ref}"
    (cd "$REPO_ROOT" && docker buildx build --builder "$BUILDER" --progress=plain --provenance=false \
      -f src/server/Dockerfile.overlay --target "$stage" \
      --build-arg "BASE_IMAGE=${base}" --build-arg "OPEN_RL_VERSION=${TAG}" -t "$ref" --push .)
  else
    echo "[e2e] build ${name} (full, ${dhash}) -> ${ref}"
    (cd "$REPO_ROOT" && docker buildx build --builder "$BUILDER" --progress=plain --provenance=false \
      -f "$df" --build-arg "OPEN_RL_VERSION=${TAG}" \
      -t "$ref" -t "${REGISTRY}/${name}:${dhash}" -t "${REGISTRY}/${name}:latest" --push "$ctx")
  fi
  echo "[e2e] built ${name} in $(($(date +%s) - t0))s"
}

build_images() {
  [[ -n "$REGISTRY" ]] || { echo "Cannot infer registry; pass --registry or --project" >&2; exit 1; }
  if [[ "$REGISTRY" =~ ^([a-z0-9-]+-docker\.pkg\.dev)/([^/]+)/([^/]+)$ ]]; then
    local host="${BASH_REMATCH[1]}" proj="${BASH_REMATCH[2]}" repo="${BASH_REMATCH[3]}"
    gcloud artifacts repositories describe "$repo" --project="$proj" --location="${host%-docker.pkg.dev}" >/dev/null 2>&1 || \
      gcloud artifacts repositories create "$repo" --project="$proj" --location="${host%-docker.pkg.dev}" --repository-format=docker >/dev/null
    grep -q "$host" "$HOME/.docker/config.json" 2>/dev/null || gcloud auth configure-docker "$host" --quiet
  fi
  docker buildx inspect "$BUILDER" >/dev/null 2>&1 || \
    docker buildx create --name "$BUILDER" --driver docker-container --bootstrap >/dev/null

  local names=() pids=() n p rc=0
  IFS=',' read -r -a names <<< "$COMPONENTS"
  for n in "${names[@]}"; do
    [[ -n "$n" ]] || continue
    build_one "$n" & pids+=("$!"); IMAGES+=("${n}=${REGISTRY}/${n}:${TAG}")
  done
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  [[ $rc -eq 0 ]] || exit "$rc"
}

render_manifests() {
  local tmp rel
  tmp="$(mktemp -d "${TMPDIR:-/tmp}/openrl-kust.XXXXXX")"
  trap 'rm -rf "$tmp"' RETURN
  rel="$(python3 -c 'import os,sys; print(os.path.relpath(os.path.realpath(sys.argv[1]), os.path.realpath(sys.argv[2])))' "$REPO_ROOT/k8s/deploy/$OVERLAY" "$tmp")"
  {
    printf 'apiVersion: kustomize.config.k8s.io/v1beta1\nkind: Kustomization\nnamespace: %s\nresources:\n  - %s\n' "$NAMESPACE" "$rel"
    if [[ ${#IMAGES[@]} -gt 0 ]]; then
      printf 'images:\n'
      for pair in "${IMAGES[@]}"; do
        local k="${pair%%=*}" ref="${pair#*=}"
        printf '  - name: %s/%s\n    newName: %s\n    newTag: %s\n' "$UPSTREAM" "$k" "${ref%:*}" "${ref##*:}"
      done
    fi
    if [[ "$NAMESPACE" != "openrl-system" || -n "${STORAGE_SIZE:-}" ]]; then printf 'patches:\n'; fi
    if [[ "$NAMESPACE" != "openrl-system" ]]; then
      for crb in open-rl-fleet-reader snapshot-agent; do
        [[ "$crb" == "snapshot-agent" && "${SKIP_SNAPSHOT_AGENT:-0}" == "1" ]] && continue
        printf '  - target: {kind: ClusterRoleBinding, name: %s}\n    patch: |-\n      - {op: replace, path: /metadata/name, value: %s-%s}\n      - {op: replace, path: /subjects/0/namespace, value: %s}\n' \
          "$crb" "$crb" "$NAMESPACE" "$NAMESPACE"
      done
      if [[ "$OVERLAY" == "lora" || "$OVERLAY" == "fft" ]]; then
        printf '  - target: {kind: DaemonSet, name: nvidia-dcgm-exporter}\n    patch: |-\n      $patch: delete\n      apiVersion: apps/v1\n      kind: DaemonSet\n      metadata: {name: nvidia-dcgm-exporter}\n'
        printf '  - target: {kind: PodMonitoring, name: nvidia-dcgm-exporter-scraper}\n    patch: |-\n      $patch: delete\n      apiVersion: monitoring.googleapis.com/v1\n      kind: PodMonitoring\n      metadata: {name: nvidia-dcgm-exporter-scraper}\n'
      fi
      if [[ "$OVERLAY" == "fft" && "${SKIP_SNAPSHOT_AGENT:-0}" == "1" ]]; then
        printf '  - target: {kind: DaemonSet, name: snapshot-agent}\n    patch: |-\n      $patch: delete\n      apiVersion: apps/v1\n      kind: DaemonSet\n      metadata: {name: snapshot-agent}\n'
        printf '  - target: {kind: ClusterRoleBinding, name: snapshot-agent}\n    patch: |-\n      $patch: delete\n      apiVersion: rbac.authorization.k8s.io/v1\n      kind: ClusterRoleBinding\n      metadata: {name: snapshot-agent}\n'
      fi
      if [[ "$OVERLAY" == "fft" && "${SKIP_TIMESLICER:-0}" == "1" ]]; then
        printf '  - target: {kind: DaemonSet, name: open-rl-accel-timeslicer}\n    patch: |-\n      $patch: delete\n      apiVersion: apps/v1\n      kind: DaemonSet\n      metadata: {name: open-rl-accel-timeslicer}\n'
      fi
      if [[ "${VLLM_ENFORCE_EAGER:-1}" == "1" ]]; then
        printf "  - target: {kind: Deployment, name: open-rl-api-server}\n    patch: |-\n      - {op: add, path: /spec/template/spec/containers/0/env/-, value: {name: VLLM_ENFORCE_EAGER, value: '1'}}\n"
      fi
    fi
    if [[ -n "${STORAGE_SIZE:-}" ]]; then
      printf '  - target: {kind: PersistentVolumeClaim, name: open-rl-shared-pvc}\n    patch: |-\n      - {op: replace, path: /spec/resources/requests/storage, value: %s}\n' "$STORAGE_SIZE"
    fi
  } > "$tmp/kustomization.yaml"
  kubectl kustomize "$tmp"
}

deploy() {
  local t0 dep skip_sa=0 skip_ts=0 ds_list other_ds
  t0="$(date +%s)"
  if [[ "$NAMESPACE" != "openrl-system" && "$OVERLAY" == "fft" ]]; then
    ds_list="$(kubectl --context "$CONTEXT" get ds -A -o jsonpath='{range .items[*]}{.metadata.namespace}/{.metadata.name}{"\n"}{end}' 2>/dev/null || true)"
    other_ds="$(grep -vE "^(${NAMESPACE}/|e2e-ci-)" <<< "$ds_list" || true)"
    grep -q '/snapshot-agent$' <<< "$other_ds" && skip_sa=1
    grep -q '/open-rl-accel-timeslicer$' <<< "$other_ds" && skip_ts=1
  fi
  SKIP_SNAPSHOT_AGENT="$skip_sa" SKIP_TIMESLICER="$skip_ts" render_manifests | kubectl --context "$CONTEXT" apply --server-side --force-conflicts -f -
  for dep in redis-store open-rl-scheduler open-rl-api-server; do
    kubectl --context "$CONTEXT" -n "$NAMESPACE" rollout status "deployment/${dep}" --timeout=300s
  done
  echo "[e2e] deployed ${OVERLAY} to ${NAMESPACE} in $(($(date +%s) - t0))s"
}

_PF_FLAG=""; _PF_PID=""
cleanup_pf() {
  [[ -n "${_PF_FLAG:-}" ]] && rm -f "$_PF_FLAG" && _PF_FLAG=""
  if [[ -n "${_PF_PID:-}" ]]; then
    pkill -P "$_PF_PID" 2>/dev/null || true; kill "$_PF_PID" 2>/dev/null || true
    wait "$_PF_PID" 2>/dev/null || true; _PF_PID=""
  fi
}

cleanup_namespace() {
  [[ "$NAMESPACE" != "openrl-system" ]] || { echo "Refusing to delete openrl-system" >&2; exit 1; }
  kubectl --context "$CONTEXT" delete namespace "$NAMESPACE" --ignore-not-found
  kubectl --context "$CONTEXT" delete clusterrolebinding "open-rl-fleet-reader-${NAMESPACE}" "snapshot-agent-${NAMESPACE}" --ignore-not-found || true
}

on_exit() {
  local rc=$?
  cleanup_pf
  if [[ $rc -ne 0 && "$CMD" == "test" && -z "${BASE_URL:-${OPEN_RL_BASE_URL:-}}" ]]; then
    echo "=== [e2e] failure snapshot (ns=${NAMESPACE}) ===" >&2
    kubectl --context "$CONTEXT" -n "$NAMESPACE" get workloads.openrl.io,pods -o wide >&2 2>&1 || true
    kubectl --context "$CONTEXT" -n "$NAMESPACE" get events --sort-by=.lastTimestamp --field-selector type!=Normal 2>/dev/null | tail -n 15 >&2 || true
    for pod in $(kubectl --context "$CONTEXT" -n "$NAMESPACE" get pods -o jsonpath='{range .items[*]}{.metadata.name}{"\n"}{end}' 2>/dev/null); do
      [[ "$pod" == orw-* || "$pod" == open-rl-api-server-* ]] && kubectl --context "$CONTEXT" -n "$NAMESPACE" logs "$pod" --tail=25 >&2 2>&1 || true
    done
  fi
  [[ $CI_MODE -eq 1 && "$CMD" == "test" ]] && { echo "[ci] tearing down ${NAMESPACE}"; cleanup_namespace; }
  return "$rc"
}

run_tests() {
  local base_url="${BASE_URL:-${OPEN_RL_BASE_URL:-}}" port="${OPEN_RL_PORT_FORWARD:-}" p deadline t0 venv accel="${ACCEL:-gpu}" target="tests/e2e" arg
  local extra=()
  case "$SUITE" in
    gpu)
      extra=(-m "lora and not slow")
      local use_xdist=1
      for arg in "${PYTEST_ARGS[@]+"${PYTEST_ARGS[@]}"}"; do
        case "$arg" in
          -k|-k*|-s|--capture=no|-n|-n*|tests/*|*.py|*.py::*) use_xdist=0; break ;;
        esac
      done
      [[ $use_xdist -eq 1 ]] && extra=(-n 4 "${extra[@]}") ;;
    tpu)      accel="tpu"; target="tests/e2e/test_gsm8k.py"; extra=(-m "lora") ;;
    fft)      extra=(-m "fft and not slow") ;;
    tpu-full) accel="tpu"; extra=(-m "(lora or fft) and not slow and not gpu") ;;
    full|"")  ;;
    *) echo "Unknown --suite '$SUITE' (expected gpu, tpu, fft, tpu-full, full)" >&2; exit 2 ;;
  esac

  trap on_exit EXIT INT TERM
  if [[ -z "$base_url" ]]; then
    kubectl --context "$CONTEXT" -n "$NAMESPACE" get deploy/open-rl-api-server >/dev/null 2>&1 || \
      { echo "[e2e] no open-rl-api-server in '${NAMESPACE}'; re-run with --deploy" >&2; exit 1; }
    local ready_nodes svc_port
    if [[ "$accel" == "tpu" ]]; then
      ready_nodes="$(kubectl --context "$CONTEXT" get nodes -l openrl.io/enabled=true -o jsonpath='{range .items[*]}{.status.allocatable.google\.com/tpu}{"\n"}{end}' 2>/dev/null | grep -cE '^[1-9]' || true)"
      [[ "$ready_nodes" -ge 2 ]] || { echo "[e2e] found ${ready_nodes} enrolled TPU node(s) on '${CONTEXT}' (need >=2)" >&2; exit 1; }
    else
      ready_nodes="$(kubectl --context "$CONTEXT" get nodes -l openrl.io/enabled=true --no-headers 2>/dev/null | grep -c " Ready " || true)"
      [[ "$ready_nodes" -ge 1 ]] || { echo "[e2e] found 0 Ready nodes labeled openrl.io/enabled=true on '${CONTEXT}'" >&2; exit 1; }
    fi
    if [[ -z "$port" ]]; then
      for p in $(seq 23501 23599); do ! (exec 3<>/dev/tcp/127.0.0.1/"$p") 2>/dev/null && { port="$p"; break; }; done
      [[ -n "$port" ]] || { echo "No free port in 23501..23599" >&2; exit 1; }
    fi
    svc_port="$(kubectl --context "$CONTEXT" -n "$NAMESPACE" get svc open-rl-api-server-service -o jsonpath='{.spec.ports[0].port}' 2>/dev/null || true)"
    svc_port="${svc_port:-23500}"
    _PF_FLAG="$(mktemp "${TMPDIR:-/tmp}/openrl-pf.XXXXXX")"
    ( while [[ -f "$_PF_FLAG" ]]; do
        kubectl --context "$CONTEXT" -n "$NAMESPACE" port-forward svc/open-rl-api-server-service "${port}:${svc_port}" >/dev/null 2>&1 || true
        [[ -f "$_PF_FLAG" ]] && sleep 0.2
      done ) & _PF_PID=$!
    base_url="http://127.0.0.1:${port}"
    deadline=$(($(date +%s) + 30))
    until curl -sf --max-time 2 "${base_url}/api/v1/healthz" >/dev/null 2>&1; do
      [[ $(date +%s) -lt $deadline ]] || { echo "Timed out waiting for healthz on ${base_url}" >&2; exit 1; }
      sleep 0.5
    done
  fi
  t0="$(date +%s)"
  local targets=("$target")
  for arg in "${PYTEST_ARGS[@]+"${PYTEST_ARGS[@]}"}"; do
    if [[ "$arg" == tests/* || "$arg" == *.py || "$arg" == *.py::* ]]; then targets=(); break; fi
  done
  venv="${OPEN_RL_EXAMPLES_UV_PROJECT_ENVIRONMENT:-${UV_PROJECT_ENVIRONMENT:-$HOME/.cache/open-rl/examples-venv}}"
  ( cd "$REPO_ROOT" && ACCEL="$accel" BASE_URL="$base_url" UV_PROJECT_ENVIRONMENT="$venv" \
      uv --project examples run --extra test pytest -o addopts= -c pyproject.toml "${targets[@]+"${targets[@]}"}" \
      "${extra[@]+"${extra[@]}"}" "${PYTEST_ARGS[@]+"${PYTEST_ARGS[@]}"}" )
  echo "[e2e] pytest finished in $(($(date +%s) - t0))s"
  cleanup_pf
}

resolve_target
case "$CMD" in
  status)
    printf 'context=%s\nproject=%s\nregistry=%s\nnamespace=%s\n' "$CONTEXT" "$PROJECT" "$REGISTRY" "$NAMESPACE"
    kubectl --context "$CONTEXT" get nodes -l openrl.io/enabled=true -L cloud.google.com/gke-accelerator,cloud.google.com/gke-tpu-accelerator || true
    kubectl --context "$CONTEXT" -n "$NAMESPACE" get pods,pvc,workloads.openrl.io -o wide || true ;;
  build)  build_images ;;
  render) render_manifests ;;
  up)     [[ $DO_BUILD -eq 1 ]] && build_images; deploy ;;
  test)
    [[ $CI_MODE -eq 1 ]] && { echo "[ci] ns=${NAMESPACE} overlay=${OVERLAY} suite=${SUITE:-default} steps=${STEPS} tag=${TAG}"; trap on_exit EXIT INT TERM; }
    [[ $DO_BUILD -eq 1 ]] && build_images
    [[ $DO_DEPLOY -eq 1 ]] && deploy
    run_tests ;;
  down)   cleanup_namespace ;;
  *) echo "Unknown command: $CMD" >&2; usage >&2; exit 2 ;;
esac
