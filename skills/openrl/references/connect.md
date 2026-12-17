# Connecting

## URLs

| From | URL |
|---|---|
| A laptop | `kubectl -n openrl-system port-forward svc/open-rl-api-server-service 23500:23500` in a loop, then `http://127.0.0.1:23500` |
| A pod in the cluster | `http://open-rl-api-server-service.openrl-system.svc.cluster.local:23500` |

A port-forward loop that survives server restarts:

```bash
while true; do kubectl -n openrl-system port-forward svc/open-rl-api-server-service 23500:23500; sleep 1; done
```

The SDK reads `TINKER_BASE_URL`, or pass `base_url=` to `tinker.ServiceClient`. The server
does not check credentials; set `TINKER_API_KEY` to any string because the SDK refuses to
start without one.

## Which server you are talking to

```bash
curl -s http://127.0.0.1:23500/api/v1/get_server_capabilities | python3 -m json.tool
```

The `openrl` object holds `version` (the release tag, or `sha-<commit>` for a build from
main), `worker_launcher` (`scheduler` on Kubernetes, `process` or `single_process` for local
servers), `sampler_backend`, `fft_enabled`, `models`, `settings_schema_url` (the settings
are described once, as `components.schemas.OpenRLSettings` in `/openapi.json`), `limits` and, on releases, `skill_url` for the copy of this skill that
matches the server. A response without `openrl` is a server older than v0.0.7. The response names the
release but not the worker images; in particular it does not say which Automodel trainer
image a deployment runs, or whether one was set at all (see `lifecycle.md`).

## OpenRL-only endpoints

Not part of the Tinker API; plain HTTP GET/POST with JSON.

| Endpoint | Use |
|---|---|
| `GET /dashboard` | browser UI for cluster inventory, active runs, step metrics, and logs (served directly by the API server) |
| `GET /api/v1/inspect/inventory`, `/runs`, `/runs/{run_id}/summary`, `/runs/{run_id}/steps`, `/sessions/{session_id}/summary`, `/activity`, `/now`, `/logs`, `/query` | read-only cluster and run inspection APIs backing `/dashboard` (and live worker state at `/now`). For client logs via `/logs`, the server must configure `OPEN_RL_LOG_STORE`, client logs must be shipped with label `openrl_client=<id>` matching `openrl.client_log_id`, and requests must pass `run_id` and `pod=client` (otherwise `/logs` returns worker logs or reports the store unavailable; see `docs/configuration.md`) |
| `GET /api/v1/openrl/models/{model_id}` | one model: `settings`, `session_live` (a session that created or restored this model is live; on shared workers other jobs' sessions do not count), `shares_workers`, `workers` (below), `workers_error` (set, with `workers` empty, when the server could not ask the cluster; the rest of the view is still valid), and `summary`, one line that says what to know first |
| `POST /api/v1/delete_model` | `{"model_id": "..."}`; releases the model's workers now (an FFT or exclusive job) or frees its adapter (a shared LoRA runtime) |
| `GET /openapi.json`, `/docs` | the full API |

A worker entry in the model view:

| Field | Meaning |
|---|---|
| `role` | `trainer` or `sampler` |
| `state` | one of `waiting_for_placement`, `starting`, `ready`, `failed`, `stopped`; the same five on every server, branch on this. `ready` means the worker has its model loaded and is serving; until then it is `starting` with `loading the model` in `detail` |
| `detail` | free text for a human: the scheduler's own words (Workload phase and reason, node); wording can change, do not parse it |
| `workload`, `node` | names to give the platform owner; `null` on a server that runs workers as processes |
| `age_seconds` | since the worker was requested |
| `summary` | `role state: detail, age` in one line |

The SDK's training client exposes the model id as `trainer.model_id`. The model view is
scoped to one model: a model id is a random UUID the server minted for the client that
created it. The ID is not an access control — any caller that can reach the API server can
list run IDs from `/api/v1/inspect/runs` and pass one to `POST /api/v1/delete_model`.
Restrict network access to the API server, and use `/dashboard` or `/api/v1/inspect/*`
behind that restriction for cluster-wide inventory, active runs, and logs.
