import asyncio
import json
import os
import tempfile
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from server import api_server
from server.store import InMemoryStateStore, InMemoryStore
from server.training_requests_processor import external_weights_liveness_key
from server.worker_manager import LocalWorkerManager
from tests.api_client import asgi_client
from tests.test_session_lifecycle import RuntimeManager
from training import commands


class ApiServerTest(unittest.TestCase):
  """Requests go through the ASGI app, so routing, body validation and the
  error handlers are the ones the tinker client sees."""

  def setUp(self) -> None:
    self.enterContext(patch.object(api_server, "store", InMemoryStore()))
    self.enterContext(patch.object(api_server, "state", InMemoryStateStore()))
    # Otherwise whichever test runs first to mint one leaves it cached for every test after it,
    # since the cache is a plain module global independent of the state/store instances above.
    self.enterContext(patch.object(api_server, "_external_weights_secret_cache", None))
    self.client = TestClient(api_server.app)

  def post(self, path: str, body: dict, **kwargs):
    return self.client.post(f"/api/v1/{path}", json=body, **kwargs)

  def post_bytes(self, path: str, body: bytes, media_type: str):
    return self.client.post(f"/api/v1/{path}", content=body, headers={"Content-Type": media_type})

  def queued(self) -> list[dict]:
    return asyncio.run(api_server.store.get_requests())


class GetInfoTest(ApiServerTest):
  def test_get_info_uses_base_model_env(self) -> None:
    with patch.dict(os.environ, {"BASE_MODEL": "env-model"}, clear=True):
      info = self.post("get_info", {"model_id": "model-a"}).json()

    self.assertEqual(info["model_name"], "env-model")
    self.assertEqual(info["model_data"]["tokenizer_id"], "env-model")
    self.assertEqual(info["model_id"], "model-a")

  def test_get_info_prefers_the_models_own_base_model(self) -> None:
    meta = json.dumps({"base_model": "google/gemma-4-e2b", "fine_tuning_type": "full"})
    asyncio.run(api_server.state.set_value("open_rl:model_meta:model-g", meta))
    with patch.dict(os.environ, {"BASE_MODEL": "Qwen/Qwen2.5-0.5B"}, clear=True):
      info = self.post("get_info", {"model_id": "model-g"}).json()
      via_sampler_ref = self.post("get_info", {"model_id": "tinker://model-g/sampler_weights/sampler-1"}).json()
      unknown = self.post("get_info", {"model_id": "model-unknown"}).json()

    # The client loads its tokenizer from this name, so it must be the job's model.
    self.assertEqual(info["model_name"], "google/gemma-4-e2b")
    self.assertEqual(info["model_data"]["tokenizer_id"], "google/gemma-4-e2b")
    self.assertEqual(via_sampler_ref["model_name"], "google/gemma-4-e2b")
    self.assertEqual(unknown["model_name"], "Qwen/Qwen2.5-0.5B")

  def test_get_info_reports_the_lora_rank_the_job_was_created_with(self) -> None:
    lora = json.dumps({"base_model": "google/gemma-4-e2b", "lora_config": {"rank": 32}})
    full = json.dumps({"base_model": "google/gemma-4-e2b", "fine_tuning_type": "full", "lora_config": {"rank": 32}})
    asyncio.run(api_server.state.set_value("open_rl:model_meta:model-r32", lora))
    asyncio.run(api_server.state.set_value("open_rl:model_meta:model-full", full))
    with patch.dict(os.environ, {"BASE_MODEL": "Qwen/Qwen2.5-0.5B"}, clear=True):
      info = self.post("get_info", {"model_id": "model-r32"}).json()
      via_sampler_ref = self.post("get_info", {"model_id": "tinker://model-r32/sampler_weights/sampler-1"}).json()
      full_info = self.post("get_info", {"model_id": "model-full"}).json()
      unknown = self.post("get_info", {"model_id": "model-unknown"}).json()

    self.assertEqual(info["lora_rank"], 32)
    self.assertEqual(via_sampler_ref["lora_rank"], 32)
    # A full fine-tune has no adapter; the SDK still expects a rank, so it gets the default.
    self.assertEqual(full_info["lora_rank"], 16)
    self.assertEqual(unknown["lora_rank"], 16)

  def test_get_info_404s_without_base_model_env(self) -> None:
    with patch.dict(os.environ, {}, clear=True):
      response = self.post("get_info", {"model_id": "model-a"})
    self.assertEqual(response.status_code, 404)
    self.assertEqual(response.json(), {"error": "No base model is configured"})

  def test_create_model_requires_base_model_payload(self) -> None:
    response = self.post("create_model", {})
    self.assertEqual(response.status_code, 422)
    self.assertEqual(response.json()["detail"][0]["loc"], ["body", "base_model"])

  def test_a_missing_model_id_is_a_422_that_names_it(self) -> None:
    for path in ("delete_model", "optim_step", "save_weights", "save_weights_for_sampler", "load_weights"):
      with self.subTest(path=path):
        response = self.post(path, {})
        self.assertEqual(response.status_code, 422)
        self.assertIn(["body", "model_id"], [error["loc"] for error in response.json()["detail"]])

  def test_create_model_accepts_base_model_payload(self) -> None:
    model_id = self.post("create_model", {"base_model": "my-model"}).json()["request_id"]
    queued = self.queued()
    self.assertEqual(queued[0]["model_id"], model_id)
    self.assertEqual(queued[0]["payload"]["base_model"], "my-model")
    meta = json.loads(api_server.state.get_value_sync(f"open_rl:model_meta:{model_id}"))
    self.assertEqual(meta["base_model"], "my-model")


class ErrorShapeTest(ApiServerTest):
  """Every refused request answers {"error": ...}, whichever layer refused it."""

  def test_an_unknown_route_answers_the_shared_error_shape(self) -> None:
    response = self.client.get("/api/v1/no_such_endpoint")
    self.assertEqual(response.status_code, 404)
    self.assertEqual(response.json(), {"error": "Not Found"})

  def test_a_body_of_the_wrong_shape_is_a_422_that_names_the_field(self) -> None:
    response = self.post("get_info", {"model_id": ["not", "a", "string"]})
    self.assertEqual(response.status_code, 422)
    body = response.json()
    self.assertEqual(body["error"], "invalid request")
    self.assertEqual(body["detail"][0]["loc"], ["body", "model_id"])
    self.assertEqual(body["detail"][0]["input"], ["not", "a", "string"])

  def test_a_binary_body_on_a_json_route_is_a_422_not_a_500(self) -> None:
    response = self.post_bytes("optim_step", b"\x8a\xff", "application/x-protobuf")
    self.assertEqual(response.status_code, 422)
    self.assertEqual(response.json()["detail"][0]["input"], "<2 bytes>")

  def test_http_errors_keep_their_headers_and_body_rules(self) -> None:
    from fastapi import HTTPException

    throttled = asyncio.run(api_server.http_error(None, HTTPException(status_code=429, detail="slow down", headers={"Retry-After": "3"})))
    self.assertEqual((throttled.status_code, throttled.headers["retry-after"]), (429, "3"))
    self.assertEqual(json.loads(throttled.body), {"error": "slow down"})
    unchanged = asyncio.run(api_server.http_error(None, HTTPException(status_code=304)))
    self.assertEqual((unchanged.status_code, unchanged.body), (304, b""))


class AccelPrefsTest(ApiServerTest):
  """The client's openrl.trainer_accel_prefs and openrl.sampler_accel_prefs
  settings; the model's metadata record keeps them."""

  def setUp(self) -> None:
    super().setUp()
    self.enterContext(patch("server.worker_manager.get_state_store", return_value=api_server.state))
    self.enterContext(patch.object(api_server, "worker_manager", RuntimeManager()))

  def metadata(self, response) -> dict:
    return json.loads(api_server.state.get_value_sync(f"open_rl:model_meta:{response.json()['request_id']}"))

  def prefs(self, response) -> tuple[str, str]:
    meta = self.metadata(response)
    return meta["trainer_accel_prefs"], meta["sampler_accel_prefs"]

  def test_gpu_by_default(self) -> None:
    self.assertEqual(self.prefs(self.post("create_model", {"base_model": "m"})), ("gpu", "gpu"))

  def test_prefs_come_from_tags_and_user_metadata(self) -> None:
    session_id = self.post("create_session", {"tags": ["openrl.trainer_accel_prefs=tpu"]}).json()["session_id"]
    response = self.post("create_model", {"base_model": "m", "session_id": session_id, "user_metadata": {"openrl.sampler_accel_prefs": " TPU "}})
    self.assertEqual(self.prefs(response), ("tpu", "tpu"))

  def test_unknown_accelerators_and_lists_are_refused(self) -> None:
    for value in ("cuda", "tpu,gpu", "tpu|gpu", ["tpu"]):
      with self.subTest(value=value):
        response = self.post("create_model", {"base_model": "m", "user_metadata": {"openrl.trainer_accel_prefs": value}})
        self.assertEqual(response.status_code, 400)
        self.assertIn("openrl.trainer_accel_prefs: Input should be 'gpu' or 'tpu'", response.json()["error"])

  def test_shared_full_fine_tuning_on_tpu_is_refused(self) -> None:
    with patch.dict(os.environ, {"OPEN_RL_ENABLE_FFT": "true"}):
      response = self.post(
        "create_model",
        {"base_model": "m", "user_metadata": {"openrl.fine_tuning_type": "full", "openrl.sampler_accel_prefs": "tpu"}},
      )
    self.assertEqual(response.status_code, 400)
    self.assertIn("needs openrl.exclusive=true", response.json()["error"])

  def test_tpu_preferences_are_refused_without_a_pod_worker_manager(self) -> None:
    cases = (
      ("static", None, {"openrl.trainer_accel_prefs": "tpu"}),
      ("static-sampler", None, {"openrl.sampler_accel_prefs": "tpu"}),
      ("local-lora", object.__new__(LocalWorkerManager), {"openrl.trainer_accel_prefs": "tpu"}),
      (
        "local-exclusive-fft",
        object.__new__(LocalWorkerManager),
        {"openrl.fine_tuning_type": "full", "openrl.exclusive": "true", "openrl.sampler_accel_prefs": "tpu"},
      ),
    )
    for label, manager, user_metadata in cases:
      with self.subTest(case=label), patch.dict(os.environ, {"OPEN_RL_ENABLE_FFT": "true"}), patch.object(api_server, "worker_manager", manager):
        response = self.post("create_model", {"base_model": "m", "user_metadata": user_metadata})
        self.assertEqual(response.status_code, 400)
        self.assertIn("pods", response.json()["error"])
    self.assertEqual(api_server.state.kv_store, {})
    self.assertEqual(api_server.store.queues, {})


class SaveSeqIdZeroTest(ApiServerTest):
  def test_the_first_saves_zero_seq_id_is_kept(self) -> None:
    # The client's counter is 0-based; 0 must not fall back to a timestamp id.
    self.post("save_weights_for_sampler", {"model_id": "job-a", "sampling_session_seq_id": 0})
    self.post("save_weights", {"model_id": "job-a", "seq_id": 0})
    queued = self.queued()
    self.assertEqual(queued[0]["payload"]["sampling_session_id"], "tinker://job-a/sampler_weights/sampler-0")
    self.assertTrue(queued[1]["payload"]["state_path"].endswith("job-a-samp-0"))


class ApiServerPathTest(ApiServerTest):
  def test_checkpoint_state_paths_are_model_scoped(self) -> None:
    old_tmp_dir = api_server.TMP_DIR
    with tempfile.TemporaryDirectory() as tmp_dir:
      api_server.TMP_DIR = tmp_dir
      self.addCleanup(setattr, api_server, "TMP_DIR", old_tmp_dir)

      self.assertEqual(
        api_server.checkpoint_state_path("job-a", "final"),
        os.path.join(tmp_dir, "checkpoints", "job-a", "weights", "final"),
      )
      self.assertEqual(
        api_server.checkpoint_state_path("job-b", "final"),
        os.path.join(tmp_dir, "checkpoints", "job-b", "weights", "final"),
      )

  def test_a_tinker_path_names_the_model_that_saved_it(self) -> None:
    with tempfile.TemporaryDirectory() as tmp_dir, patch.object(api_server, "TMP_DIR", tmp_dir):
      state_dir = os.path.join(tmp_dir, "checkpoints", "job-a", "weights", "step-5")
      self.assertEqual(api_server.tinker_state_path(state_dir), "tinker://job-a/weights/step-5")
      # A resuming job passes the dead job's path under its own model id.
      self.assertEqual(api_server.checkpoint_state_path("job-b", "tinker://job-a/weights/step-5"), state_dir)
      self.assertEqual(api_server.tinker_state_path("/elsewhere/final"), "/elsewhere/final")
      # Only weights paths are checkpoints. A sampler path is refused, not resolved under the caller.
      self.assertIsNone(api_server.tinker_checkpoint_dir("tinker://job-a/sampler_weights/sampler-3"))
      refused = self.post("load_weights", {"model_id": "job-b", "path": "tinker://job-a/sampler_weights/sampler-3"})
      self.assertEqual(refused.status_code, 400)
      self.assertIn("is not a tinker://<model>/weights/<name> path", refused.json()["error"])

  def test_save_state_keeps_the_optimizer_and_answers_with_a_tinker_path(self) -> None:
    with tempfile.TemporaryDirectory() as tmp_dir, patch.object(api_server, "TMP_DIR", tmp_dir):
      self.post("save_weights", {"model_id": "job-a", "path": "step-5"})
      queued = self.queued()
      self.assertEqual(queued[0]["op"], "save_state")
      self.assertTrue(queued[0]["payload"]["include_optimizer"])
      saved = api_server.translate_future_result({"type": "state_saved", "path": queued[0]["payload"]["state_path"]})
    self.assertEqual(saved, {"type": "save_weights", "path": "tinker://job-a/weights/step-5"})

  def test_weights_info_reads_the_checkpoint_on_disk(self) -> None:
    with tempfile.TemporaryDirectory() as tmp_dir, patch.object(api_server, "TMP_DIR", tmp_dir):
      state_dir = os.path.join(tmp_dir, "checkpoints", "job-a", "weights", "step-5")
      os.makedirs(os.path.join(state_dir, "job-a"))
      with open(os.path.join(state_dir, "metadata.json"), "w") as f:
        json.dump({"base_model": "google/gemma-4-e2b", "model_id": "job-a", "has_optimizer": True}, f)
      with open(os.path.join(state_dir, "job-a", "adapter_config.json"), "w") as f:
        json.dump({"r": 8}, f)
      info = self.post("weights_info", {"tinker_path": "tinker://job-a/weights/step-5"}).json()
      missing = self.post("weights_info", {"tinker_path": "tinker://job-a/weights/never"})
    self.assertEqual(info["base_model"], "google/gemma-4-e2b")
    self.assertTrue(info["is_lora"])
    self.assertEqual(info["lora_rank"], 8)
    self.assertEqual(missing.status_code, 404)
    self.assertEqual(missing.json(), {"error": "No checkpoint at tinker://job-a/weights/never"})

  def test_checkpoint_state_paths_accept_explicit_output_directories(self) -> None:
    self.assertEqual(api_server.checkpoint_state_path("job-a", "/mnt/checkpoints/final"), "/mnt/checkpoints/final")


class ExternalWeightsTest(ApiServerTest):
  def make_checkpoint(self, model_id: str, checkpoint_id: str, files: dict[str, bytes], ttl_seconds: float | None = None) -> str:
    """What training_requests_processor.py's SaveWeightsExternal handler leaves behind: the files
    on disk plus the liveness marker that keeps get_external_weights_urls/download from reaping it."""
    checkpoint_dir = api_server.external_weights_dir(model_id, checkpoint_id)
    os.makedirs(checkpoint_dir)
    for name, content in files.items():
      with open(os.path.join(checkpoint_dir, name), "wb") as f:
        f.write(content)
    asyncio.run(api_server.state.set_value(external_weights_liveness_key(checkpoint_dir), "1", ttl_seconds=ttl_seconds))
    return checkpoint_dir

  def test_save_weights_external_queues_a_save_state_under_its_own_subtree(self) -> None:
    with tempfile.TemporaryDirectory() as tmp_dir, patch.object(api_server, "TMP_DIR", tmp_dir):
      self.post("save_weights_external", {"model_id": "job-a", "path": "ckpt-1", "ttl_seconds": 600})
      queued = self.queued()
      self.assertEqual(queued[0]["op"], "save_weights_external")
      self.assertEqual(queued[0]["payload"]["path"], os.path.join(tmp_dir, "checkpoints", "job-a", "external_weights", "ckpt-1"))
      self.assertEqual(queued[0]["payload"]["ttl_seconds"], 600)
      saved = api_server.translate_future_result({"type": "external_weights_saved", "path": queued[0]["payload"]["path"], "size_bytes": 123})
    self.assertEqual(saved, {"type": "save_weights_external", "path": "tinker://job-a/external_weights/ckpt-1"})

  def test_save_weights_external_refuses_age_encryption(self) -> None:
    # queued() blocks until something is enqueued, so it can't assert "nothing was queued" here;
    # the 501 (raised before the route calls enqueue) is the proof.
    response = self.post("save_weights_external", {"model_id": "job-a", "path": "ckpt-1", "age_encryption_recipients": ["age1..."]})
    self.assertEqual(response.status_code, 501)

  def test_external_weights_dir_is_model_scoped(self) -> None:
    with tempfile.TemporaryDirectory() as tmp_dir, patch.object(api_server, "TMP_DIR", tmp_dir):
      self.assertEqual(
        api_server.external_weights_dir("job-a", "ckpt-1"),
        os.path.join(tmp_dir, "checkpoints", "job-a", "external_weights", "ckpt-1"),
      )
      state_dir = os.path.join(tmp_dir, "checkpoints", "job-a", "external_weights", "ckpt-1")
      self.assertEqual(api_server.tinker_external_weights_path(state_dir), "tinker://job-a/external_weights/ckpt-1")
      self.assertEqual(api_server.tinker_external_weights_path("/elsewhere/ckpt-1"), "/elsewhere/ckpt-1")

  def test_external_weights_urls_404s_for_a_missing_checkpoint(self) -> None:
    with tempfile.TemporaryDirectory() as tmp_dir, patch.object(api_server, "TMP_DIR", tmp_dir):
      response = self.client.get("/api/v1/training_runs/job-a/checkpoints/never/external_weights_urls")
    self.assertEqual(response.status_code, 404)

  def test_external_weights_urls_sign_and_serve_every_saved_file(self) -> None:
    with tempfile.TemporaryDirectory() as tmp_dir, patch.object(api_server, "TMP_DIR", tmp_dir):
      self.make_checkpoint("job-a", "ckpt-1", {"adapter_model.safetensors": b"weights"})

      listing = self.client.get("/api/v1/training_runs/job-a/checkpoints/ckpt-1/external_weights_urls").json()
      self.assertEqual(list(listing["urls"].keys()), ["adapter_model.safetensors"])

      download = self.client.get(listing["urls"]["adapter_model.safetensors"])
      self.assertEqual(download.status_code, 200)
      self.assertEqual(download.content, b"weights")

  def test_external_weights_download_refuses_a_tampered_signature(self) -> None:
    with tempfile.TemporaryDirectory() as tmp_dir, patch.object(api_server, "TMP_DIR", tmp_dir):
      self.make_checkpoint("job-a", "ckpt-1", {"f.bin": b"data"})
      listing = self.client.get("/api/v1/training_runs/job-a/checkpoints/ckpt-1/external_weights_urls").json()
      tampered = listing["urls"]["f.bin"].replace("sig=", "sig=tampered")

      response = self.client.get(tampered)
    self.assertEqual(response.status_code, 403)

  def test_external_weights_download_refuses_an_expired_url(self) -> None:
    with tempfile.TemporaryDirectory() as tmp_dir, patch.object(api_server, "TMP_DIR", tmp_dir):
      self.make_checkpoint("job-a", "ckpt-1", {"f.bin": b"data"})
      sig = asyncio.run(api_server._sign_external_weights_download("job-a", "ckpt-1", "f.bin", expires=1))

      response = self.client.get(
        "/api/v1/external_weights_download", params={"model_id": "job-a", "checkpoint_id": "ckpt-1", "path": "f.bin", "expires": 1, "sig": sig}
      )
    self.assertEqual(response.status_code, 403)

  def test_external_weights_download_refuses_escaping_the_checkpoint_directory(self) -> None:
    with tempfile.TemporaryDirectory() as tmp_dir, patch.object(api_server, "TMP_DIR", tmp_dir):
      self.make_checkpoint("job-a", "ckpt-1", {})
      expires = int(time.time()) + 3600
      for path in ("../../etc/passwd", "/etc/passwd"):
        sig = asyncio.run(api_server._sign_external_weights_download("job-a", "ckpt-1", path, expires))
        response = self.client.get(
          "/api/v1/external_weights_download",
          params={"model_id": "job-a", "checkpoint_id": "ckpt-1", "path": path, "expires": expires, "sig": sig},
        )
        self.assertEqual(response.status_code, 400, path)

  def test_save_weights_external_rejects_a_traversal_name(self) -> None:
    with tempfile.TemporaryDirectory() as tmp_dir, patch.object(api_server, "TMP_DIR", tmp_dir):
      for bad_path in ("..", "../elsewhere", "/etc/passwd"):
        response = self.post("save_weights_external", {"model_id": "job-a", "path": bad_path})
        self.assertEqual(response.status_code, 400, bad_path)
      self.assertEqual(os.listdir(tmp_dir), [])

  def test_external_weights_urls_rejects_a_traversal_checkpoint_id_or_model_id(self) -> None:
    with tempfile.TemporaryDirectory() as tmp_dir, patch.object(api_server, "TMP_DIR", tmp_dir):
      # A real checkpoint under job-a/weights/ (not external_weights/) that a ".." checkpoint_id
      # would otherwise walk into and sign if external_weights_dir didn't reject it.
      sibling = os.path.join(tmp_dir, "checkpoints", "job-a", "weights", "final")
      os.makedirs(sibling)
      with open(os.path.join(sibling, "secret.bin"), "wb") as f:
        f.write(b"not an external-weights file")

      response = self.client.get("/api/v1/training_runs/job-a/checkpoints/%2e%2e/external_weights_urls")
      self.assertEqual(response.status_code, 400)

      response = self.client.get("/api/v1/training_runs/%2e%2e/checkpoints/ckpt-1/external_weights_urls")
      self.assertEqual(response.status_code, 400)

  def test_external_weights_download_rejects_a_traversal_checkpoint_id_or_model_id(self) -> None:
    with tempfile.TemporaryDirectory() as tmp_dir, patch.object(api_server, "TMP_DIR", tmp_dir):
      expires = int(time.time()) + 3600
      for model_id, checkpoint_id in (("..", "ckpt-1"), ("job-a", "..")):
        sig = asyncio.run(api_server._sign_external_weights_download(model_id, checkpoint_id, "f.bin", expires))
        response = self.client.get(
          "/api/v1/external_weights_download",
          params={"model_id": model_id, "checkpoint_id": checkpoint_id, "path": "f.bin", "expires": expires, "sig": sig},
        )
        self.assertEqual(response.status_code, 400, (model_id, checkpoint_id))

  def test_external_weights_urls_accepts_the_sdks_checkpoint_id_shape(self) -> None:
    # The pinned tinker 0.41.0 SDK's RestClient.get_external_weights_urls sends
    # checkpoint_id="external_weights/<name>" (it keeps the type segment from the tinker path), not
    # the bare name — a real SDK call uses this route shape, not the bare {checkpoint_id} one.
    with tempfile.TemporaryDirectory() as tmp_dir, patch.object(api_server, "TMP_DIR", tmp_dir):
      self.make_checkpoint("job-a", "ckpt-1", {"f.bin": b"data"})

      response = self.client.get("/api/v1/training_runs/job-a/checkpoints/external_weights/ckpt-1/external_weights_urls")

    self.assertEqual(response.status_code, 200)
    self.assertEqual(list(response.json()["urls"].keys()), ["f.bin"])

  def test_signing_secret_is_shared_across_replicas_via_state_store(self) -> None:
    # Simulates a second API server replica: a fresh process has no cached secret, but
    # set_value_if_absent on the (shared, e.g. Redis-backed in production) StateStore converges it
    # on the one the first replica already minted, instead of generating a competing one.
    first = asyncio.run(api_server._external_weights_signing_secret())
    api_server._external_weights_secret_cache = None
    second = asyncio.run(api_server._external_weights_signing_secret())
    self.assertEqual(first, second)

  def test_env_secret_overrides_the_state_store_one(self) -> None:
    with patch.dict(os.environ, {"OPEN_RL_EXTERNAL_WEIGHTS_SECRET": "a-fixed-secret"}):
      secret = asyncio.run(api_server._external_weights_signing_secret())
    self.assertEqual(secret, b"a-fixed-secret")

  def test_external_weights_urls_404s_and_reaps_a_checkpoint_past_its_ttl(self) -> None:
    with tempfile.TemporaryDirectory() as tmp_dir, patch.object(api_server, "TMP_DIR", tmp_dir):
      checkpoint_dir = self.make_checkpoint("job-a", "ckpt-1", {"f.bin": b"data"}, ttl_seconds=0.05)
      time.sleep(0.2)

      response = self.client.get("/api/v1/training_runs/job-a/checkpoints/ckpt-1/external_weights_urls")
      self.assertEqual(response.status_code, 404)
      self.assertFalse(os.path.isdir(checkpoint_dir), "expired checkpoint should be reaped from disk, not just hidden")

  def test_external_weights_download_404s_a_checkpoint_past_its_ttl_even_with_a_valid_signature(self) -> None:
    with tempfile.TemporaryDirectory() as tmp_dir, patch.object(api_server, "TMP_DIR", tmp_dir):
      expires = int(time.time()) + 3600
      sig = asyncio.run(api_server._sign_external_weights_download("job-a", "ckpt-1", "f.bin", expires))
      self.make_checkpoint("job-a", "ckpt-1", {"f.bin": b"data"}, ttl_seconds=0.05)
      time.sleep(0.2)

      response = self.client.get(
        "/api/v1/external_weights_download",
        params={"model_id": "job-a", "checkpoint_id": "ckpt-1", "path": "f.bin", "expires": expires, "sig": sig},
      )

    self.assertEqual(response.status_code, 404)

  def test_a_checkpoint_saved_with_no_ttl_never_expires(self) -> None:
    with tempfile.TemporaryDirectory() as tmp_dir, patch.object(api_server, "TMP_DIR", tmp_dir):
      checkpoint_dir = self.make_checkpoint("job-a", "ckpt-1", {"f.bin": b"data"}, ttl_seconds=None)

      response = self.client.get("/api/v1/training_runs/job-a/checkpoints/ckpt-1/external_weights_urls")
      self.assertEqual(response.status_code, 200)
      self.assertTrue(os.path.isdir(checkpoint_dir))


class ProtobufWireTest(unittest.TestCase):
  """Tinker SDK >= 0.25 sends forward_backward as protobuf and only reads
  forward_backward and sample results as protobuf."""

  FIXTURE = os.path.join(os.path.dirname(__file__), "fixtures", "fwdbwd_request_tinker_0.29.0.pb")

  def setUp(self) -> None:
    from fastapi.testclient import TestClient

    patcher = patch.object(api_server, "store", InMemoryStore())
    patcher.start()
    self.addCleanup(patcher.stop)
    self.enterContext(patch.object(api_server, "state", InMemoryStateStore()))
    self.client = TestClient(api_server.app)

  def _queued(self) -> list[dict]:
    return asyncio.run(api_server.store.get_requests())

  def test_protobuf_and_json_forward_backward_queue_the_same_request(self) -> None:
    with open(self.FIXTURE, "rb") as fh:
      body = fh.read()
    proto = self.client.post("/api/v1/forward_backward", content=body, headers={"Content-Type": "application/x-protobuf"})
    self.assertEqual(proto.status_code, 200, proto.text)
    from_proto = self._queued()[0]

    with open(self.FIXTURE[:-3] + ".json") as fh:
      json_body = json.load(fh)
    as_json = self.client.post("/api/v1/forward_backward", json=json_body)
    self.assertEqual(as_json.status_code, 200, as_json.text)
    from_json = self._queued()[0]

    self.assertEqual(from_proto["op"], "forward_backward")
    self.assertEqual(from_proto["model_id"], "model-abc")
    self.assertEqual(from_proto["payload"], from_json["payload"])
    self.assertEqual(from_proto["payload"]["loss_fn"], "importance_sampling")
    self.assertEqual(from_proto["payload"]["loss_config"], {"clip_range": 0.2, "kl_coeff": 0.01, "mode": "token"})

  def test_forward_only_reaches_the_worker_from_both_routes(self) -> None:
    from server.proto import tinker_public_pb2 as pb

    msg = pb.ForwardBackwardRequest(model_id="model-abc", seq_id=1, loss_fn="cross_entropy", forward_only=True)
    response = self.client.post("/api/v1/forward_backward", content=msg.SerializeToString(), headers={"Content-Type": "application/x-protobuf"})
    self.assertEqual(response.status_code, 200, response.text)
    queued = self._queued()[0]
    self.assertEqual(queued["op"], "forward_backward")
    self.assertTrue(queued["payload"]["forward_only"])

    legacy = self.client.post("/api/v1/forward", json={"model_id": "model-abc", "forward_input": {"data": [], "loss_fn": "cross_entropy"}})
    self.assertEqual(legacy.status_code, 200, legacy.text)
    self.assertTrue(self._queued()[0]["payload"]["forward_only"])

    train = self.client.post(
      "/api/v1/forward_backward", json={"model_id": "model-abc", "forward_backward_input": {"data": [], "loss_fn": "cross_entropy"}}
    )
    self.assertEqual(train.status_code, 200, train.text)
    self.assertFalse(self._queued()[0]["payload"]["forward_only"])

  def test_bad_bodies_are_client_errors_not_500s(self) -> None:
    garbage = self.client.post("/api/v1/forward_backward", content=b"\xff\xfe not proto", headers={"Content-Type": "application/x-protobuf"})
    self.assertEqual(garbage.status_code, 400, garbage.text)
    compressed = self.client.post(
      "/api/v1/forward_backward", content=b"x", headers={"Content-Type": "application/x-protobuf", "Content-Encoding": "zstd"}
    )
    self.assertEqual(compressed.status_code, 415, compressed.text)
    other = self.client.post("/api/v1/forward_backward", content=b"x", headers={"Content-Type": "text/plain"})
    self.assertEqual(other.status_code, 415, other.text)
    # A non-JSON body on a plain `req: dict` route used to crash FastAPI's 422
    # handler while it JSON-encoded the raw bytes, turning it into a 500.
    binary_to_dict_route = self.client.post("/api/v1/optim_step", content=b"\x8a\xff", headers={"Content-Type": "application/x-protobuf"})
    self.assertEqual(binary_to_dict_route.status_code, 422, binary_to_dict_route.text)
    self.assertNotIn("\x8a", binary_to_dict_route.text)

  def test_retrieve_future_answers_protobuf_only_when_asked_and_only_for_proto_types(self) -> None:
    from server.proto import tinker_public_pb2 as pb

    asyncio.run(
      api_server.store.set_result(
        "samp-1", {"type": "sample_completed", "sequences": [{"tokens": [1, 2], "logprobs": [-0.5, -1.0], "stop_reason": "stop"}]}
      )
    )
    asyncio.run(api_server.store.set_result("optim-1", {"type": "optim_step_completed", "metrics": {"grad_norm:mean": 0.0}}))

    as_json = self.client.post("/api/v1/retrieve_future", json={"request_id": "samp-1"})
    self.assertEqual(as_json.status_code, 200)
    self.assertTrue(as_json.headers["content-type"].startswith("application/json"))
    self.assertEqual(as_json.json()["type"], "sample")

    as_proto = self.client.post("/api/v1/retrieve_future", json={"request_id": "samp-1"}, headers={"Accept": "application/x-protobuf"})
    self.assertEqual(as_proto.status_code, 200)
    self.assertEqual(as_proto.headers["content-type"], "application/x-protobuf")
    msg = pb.SampleResponse()
    msg.ParseFromString(as_proto.content)
    self.assertEqual(msg.sequences[0].stop_reason, pb.STOP_REASON_STOP)

    optim = self.client.post("/api/v1/retrieve_future", json={"request_id": "optim-1"}, headers={"Accept": "application/x-protobuf"})
    self.assertTrue(optim.headers["content-type"].startswith("application/json"))
    self.assertEqual(optim.json()["type"], "optim_step")


class SampleSequenceIdsTest(ApiServerTest):
  """Tinker SDK >= 0.25 asserts that every asample promise carries one
  sequence id per requested sample."""

  def test_asample_promise_carries_one_id_per_sample(self) -> None:
    with patch.object(api_server, "get_sampler_backend", return_value="torch"):
      promise = self.post("asample", {"model_id": "job-a", "prompt": {"chunks": [{"tokens": [1, 2]}]}, "num_samples": 3}).json()
    self.assertEqual(len(promise["sample_sequence_ids"]), 3)
    self.assertEqual(len(set(promise["sample_sequence_ids"])), 3)
    self.assertTrue(all(sid.startswith(promise["request_id"]) for sid in promise["sample_sequence_ids"]))

  def test_asample_defaults_to_a_single_sample(self) -> None:
    with patch.object(api_server, "get_sampler_backend", return_value="torch"):
      promise = self.post("asample", {"model_id": "job-a", "prompt": {"chunks": [{"tokens": [1]}]}}).json()
    self.assertEqual(len(promise["sample_sequence_ids"]), 1)


if __name__ == "__main__":
  unittest.main()


class InputBoundaryTest(ApiServerTest):
  def test_invalid_training_datum_is_a_validation_error(self) -> None:
    response = self.post(
      "forward_backward",
      {"model_id": "m", "forward_backward_input": {"data": [{"model_input": {"chunks": [{"tokens": ["bad"]}]}, "loss_fn_inputs": {}}]}},
    )
    self.assertEqual(response.status_code, 422)
    self.assertEqual(api_server.store.queues, {})

  def test_null_configs_and_sampling_defaults_preserve_zero(self) -> None:
    response = self.post("create_model", {"base_model": "base", "lora_config": None, "full_config": None})
    self.assertEqual(response.status_code, 200)
    self.assertEqual(self.queued()[0]["payload"]["lora_config"]["rank"], 16)
    for value in (None, 0):
      with self.subTest(value=value), patch.object(api_server, "get_sampler_backend", return_value="torch"):
        response = self.post(
          "asample", {"model_id": "base", "prompt": {"chunks": [{"tokens": [1]}]}, "sampling_params": {"temperature": value, "max_tokens": value}}
        )
        self.assertEqual(response.status_code, 200)
        queued = commands.parse_command(self.queued()[0])
        self.assertEqual(queued.temperature, 1.0 if value is None else 0)
        self.assertEqual(queued.max_tokens, 20 if value is None else 0)


class RestoreRoutingTest(ApiServerTest):
  def test_restore_uses_checkpoint_identity(self):
    for kind in ("lora", "full"):
      with self.subTest(kind=kind), tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"OPEN_RL_ENABLE_FFT": "true"}):
        with open(os.path.join(directory, "metadata.json"), "w") as f:
          json.dump({"base_model": "checkpoint-base"}, f)
        if kind == "lora":
          with open(os.path.join(directory, "adapter_config.json"), "w") as f:
            json.dump({"r": 8}, f)
        response = self.post("create_model_from_state", {"state_path": directory})
        self.assertEqual(response.status_code, 200)
        model_id = response.json()["request_id"]
        metadata = json.loads(api_server.state.get_value_sync(f"open_rl:model_meta:{model_id}"))
        self.assertEqual((metadata["base_model"], metadata["fine_tuning_type"]), ("checkpoint-base", kind))
        self.assertEqual(self.queued()[0]["payload"]["fine_tuning_type"], kind)

  def test_restore_refuses_a_fine_tuning_type_the_checkpoint_does_not_have(self):
    with tempfile.TemporaryDirectory() as directory, patch.dict(os.environ, {"OPEN_RL_ENABLE_FFT": "true"}):
      with open(os.path.join(directory, "metadata.json"), "w") as f:
        json.dump({"base_model": "checkpoint-base"}, f)
      with open(os.path.join(directory, "adapter_config.json"), "w") as f:
        json.dump({"r": 8}, f)
      response = self.post("create_model_from_state", {"state_path": directory, "user_metadata": {"openrl.fine_tuning_type": "full"}})
    self.assertEqual(response.status_code, 400)
    self.assertIn("does not match the lora checkpoint", response.json()["error"])

  def test_load_weights_with_session_creates_model_from_state(self):
    """Tinker SDK >= 0.40 creates a training client from a checkpoint via /api/v1/load_weights."""
    with tempfile.TemporaryDirectory() as directory:
      with open(os.path.join(directory, "metadata.json"), "w") as f:
        json.dump({"base_model": "checkpoint-base"}, f)
      with open(os.path.join(directory, "adapter_config.json"), "w") as f:
        json.dump({"r": 8}, f)
      session_id = self.post("create_session", {}).json()["session_id"]
      response = self.post(
        "load_weights",
        {"session_id": session_id, "model_seq_id": 1, "path": directory, "optimizer": True},
      )
      self.assertEqual(response.status_code, 200)
      expected_model_id = f"{session_id}:train:1"
      metadata = json.loads(api_server.state.get_value_sync(f"open_rl:model_meta:{expected_model_id}"))
      self.assertEqual(metadata["base_model"], "checkpoint-base")
      self.assertEqual(metadata["fine_tuning_type"], "lora")
      self.assertEqual(metadata["lora_config"]["rank"], 8)
      queued = self.queued()
      self.assertEqual(queued[0]["op"], "load_weights")
      self.assertEqual(queued[0]["model_id"], expected_model_id)
      self.assertTrue(queued[0]["payload"]["restore_optimizer"])

  def test_optim_step_accepts_optim_params_alias(self):
    response = self.post("optim_step", {"model_id": "m", "optim_params": {"learning_rate": 2e-4}})
    self.assertEqual(response.status_code, 200)
    self.assertEqual(self.queued()[0]["payload"]["adam_params"], {"learning_rate": 2e-4})


class FineTuningSettingsTest(ApiServerTest):
  """Full fine-tuning and its options are openrl. settings, from TINKER_TAGS or user_metadata."""

  def setUp(self) -> None:
    super().setUp()
    self.enterContext(patch.dict(os.environ, {"OPEN_RL_ENABLE_FFT": "true"}))

  def metadata(self, model_id: str) -> dict:
    return json.loads(api_server.state.get_value_sync(f"open_rl:model_meta:{model_id}"))

  def test_tags_choose_full_fine_tuning_and_its_weight_sync(self) -> None:
    tags = ["openrl.fine_tuning_type=full", "openrl.weight_sync=full", "openrl.fft_cpu_offload=false"]
    session_id = self.post("create_session", {"tags": tags}).json()["session_id"]
    meta = self.metadata(self.post("create_model", {"base_model": "m", "session_id": session_id}).json()["request_id"])
    self.assertEqual(meta["fine_tuning_type"], "full")
    self.assertEqual(meta["weight_sync_config"]["strategy"], "full")
    self.assertEqual(meta["full_config"], {"seed": None, "cpu_offload": False, "weight_sync_strategy": "full", "master_dtype": None})

  def test_the_client_log_id_tag_lands_on_the_model(self) -> None:
    session_id = self.post("create_session", {"tags": ["openrl.client_log_id=gsm8k-7"]}).json()["session_id"]
    meta = self.metadata(self.post("create_model", {"base_model": "m", "session_id": session_id}).json()["request_id"])
    self.assertEqual(meta["client_log_id"], "gsm8k-7")

  def test_lora_is_the_default(self) -> None:
    meta = self.metadata(self.post("create_model", {"base_model": "m"}).json()["request_id"])
    self.assertEqual(meta["fine_tuning_type"], "lora")

  def test_full_fine_tuning_options_on_a_lora_model_are_refused(self) -> None:
    response = self.post("create_model", {"base_model": "m", "user_metadata": {"openrl.weight_sync": "full"}})
    self.assertEqual(response.status_code, 400)
    self.assertIn("openrl.weight_sync applies to fine_tuning_type=full only", response.json()["error"])

  def test_bad_values_are_refused(self) -> None:
    response = self.post("create_model", {"base_model": "m", "user_metadata": {"openrl.fine_tuning_type": "qlora"}})
    self.assertEqual(response.status_code, 400)
    self.assertIn("openrl.fine_tuning_type", response.json()["error"])

  def test_the_removed_header_and_full_config_point_at_the_settings(self) -> None:
    response = self.post("create_model", {"base_model": "m"}, headers={"x-open-rl-fine-tuning-type": "full"})
    self.assertEqual(response.status_code, 400)
    self.assertIn("set openrl.fine_tuning_type", response.json()["error"])
    response = self.post("create_model", {"base_model": "m", "full_config": {"seed": 1}})
    self.assertEqual(response.status_code, 400)
    self.assertIn("openrl.fft_seed", response.json()["error"])


class ExclusiveMetadataTest(ApiServerTest):
  """A model may ask for a workload no other workload shares; nothing parks it there."""

  def setUp(self) -> None:
    super().setUp()
    self.enterContext(patch("server.worker_manager.get_state_store", return_value=api_server.state))
    self.enterContext(patch.object(api_server, "worker_manager", RuntimeManager()))

  def metadata(self, model_id: str) -> dict:
    return json.loads(api_server.state.get_value_sync(f"open_rl:model_meta:{model_id}"))

  def test_exclusive_is_kept_and_keeps_the_trainer_resident(self) -> None:
    model_id = self.post("create_model", {"base_model": "m", "user_metadata": {"openrl.exclusive": "true"}}).json()["request_id"]
    meta = self.metadata(model_id)
    self.assertTrue(meta["exclusive"])
    self.assertFalse(meta["full_config"]["cpu_offload"])

  def test_a_json_boolean_is_accepted_too(self) -> None:
    model_id = self.post("create_model", {"base_model": "m", "user_metadata": {"openrl.exclusive": True}}).json()["request_id"]
    self.assertTrue(self.metadata(model_id)["exclusive"])

  def test_models_share_by_default(self) -> None:
    meta = self.metadata(self.post("create_model", {"base_model": "m"}).json()["request_id"])
    self.assertFalse(meta["exclusive"])
    self.assertTrue(meta["full_config"]["cpu_offload"])

  def test_the_session_supplies_exclusive_and_the_model_may_override(self) -> None:
    session_id = self.post("create_session", {"user_metadata": {"openrl.exclusive": "true"}}).json()["session_id"]
    inherited = self.post("create_model", {"base_model": "m", "session_id": session_id}).json()["request_id"]
    self.assertTrue(self.metadata(inherited)["exclusive"])
    own = self.post("create_model", {"base_model": "m", "session_id": session_id, "user_metadata": {"openrl.exclusive": "false"}}).json()[
      "request_id"
    ]
    self.assertFalse(self.metadata(own)["exclusive"])

  def test_heartbeats_keep_the_session_metadata(self) -> None:
    session_id = self.post("create_session", {"user_metadata": {"openrl.exclusive": "true"}}).json()["session_id"]
    self.post("session_heartbeat", {"session_id": session_id})
    model_id = self.post("create_model", {"base_model": "m", "session_id": session_id}).json()["request_id"]
    self.assertTrue(self.metadata(model_id)["exclusive"])

  def test_a_server_without_a_worker_manager_refuses_exclusive(self) -> None:
    with patch.object(api_server, "worker_manager", None):
      response = self.post("create_model", {"base_model": "m", "user_metadata": {"openrl.exclusive": "true"}})
    self.assertEqual(response.status_code, 400)
    self.assertIn("openrl.exclusive", response.json()["error"])

  def test_a_non_boolean_exclusive_is_refused(self) -> None:
    response = self.post("create_model", {"base_model": "m", "user_metadata": {"openrl.exclusive": "yes"}})
    self.assertEqual(response.status_code, 400)
    self.assertIn("openrl.exclusive", response.json()["error"])

  def test_session_tags_set_defaults_and_user_metadata_beats_them(self) -> None:
    tags = ["openrl.exclusive=true", "my-label"]
    tagged = self.post("create_session", {"tags": tags}).json()["session_id"]
    model_id = self.post("create_model", {"base_model": "m", "session_id": tagged}).json()["request_id"]
    self.assertTrue(self.metadata(model_id)["exclusive"])

    overridden = self.post("create_session", {"tags": tags, "user_metadata": {"openrl.exclusive": "false"}}).json()["session_id"]
    model_id = self.post("create_model", {"base_model": "m", "session_id": overridden}).json()["request_id"]
    self.assertFalse(self.metadata(model_id)["exclusive"])

  def test_bad_openrl_tags_are_refused_when_the_session_opens(self) -> None:
    for tag, error in [("openrl.exclusiv=true", "openrl.exclusiv: unknown setting"), ("openrl.exclusive", "needs a value")]:
      response = self.post("create_session", {"tags": [tag]})
      self.assertEqual(response.status_code, 400)
      self.assertIn(error, response.json()["error"])

  def test_only_openrl_keys_are_settings(self) -> None:
    ok = self.post("create_model", {"base_model": "m", "user_metadata": {"wandb_link": "x", "exclusive": "yes"}})
    self.assertEqual(ok.status_code, 200)
    unknown = self.post("create_model", {"base_model": "m", "user_metadata": {"openrl.exclusiv": "true"}})
    self.assertEqual(unknown.status_code, 400)
    self.assertIn("openrl.exclusiv: unknown setting", unknown.json()["error"])

  def create_fft(self, **user_metadata: str) -> dict:
    with patch.dict(os.environ, {"OPEN_RL_ENABLE_FFT": "true"}):
      response = self.post(
        "create_model",
        {"base_model": "m", "user_metadata": {"openrl.fine_tuning_type": "full", "openrl.exclusive": "true", **user_metadata}},
      )
    self.assertEqual(response.status_code, 200, response.text)
    return self.metadata(response.json()["request_id"])

  def test_exclusive_full_fine_tuning_on_tpu_syncs_full_checkpoints(self) -> None:
    meta = self.create_fft(**{"openrl.trainer_accel_prefs": "tpu", "openrl.sampler_accel_prefs": "tpu"})
    self.assertEqual(meta["weight_sync_config"]["strategy"], "full")
    self.assertEqual(meta["full_config"]["weight_sync_strategy"], "full")
    self.assertFalse(meta["full_config"]["cpu_offload"])

  def test_exclusive_full_fine_tuning_on_gpu_keeps_the_clients_strategy(self) -> None:
    meta = self.create_fft()
    self.assertEqual(meta["weight_sync_config"]["strategy"], "delta")
    self.assertEqual(meta["full_config"]["weight_sync_strategy"], "delta")

  def test_tpu_full_fine_tuning_rejects_cpu_offload(self) -> None:
    with patch.dict(os.environ, {"OPEN_RL_ENABLE_FFT": "true"}):
      rejected = self.post(
        "create_model",
        {
          "base_model": "m",
          "user_metadata": {
            "openrl.fine_tuning_type": "full",
            "openrl.exclusive": "true",
            "openrl.trainer_accel_prefs": "tpu",
            "openrl.sampler_accel_prefs": "tpu",
            "openrl.fft_cpu_offload": "true",
          },
        },
      )
    self.assertEqual(rejected.status_code, 400)
    self.assertIn("openrl.fft_cpu_offload=true", rejected.json()["error"])

    gpu_meta = self.create_fft(**{"openrl.fft_cpu_offload": "true"})
    self.assertTrue(gpu_meta["full_config"]["cpu_offload"])

  def test_tpu_fft_restore_commands_carry_resolved_full_config(self) -> None:
    ckpt = {"is_lora": False, "base_model": "m"}
    tpu_meta = {
      "openrl.exclusive": "true",
      "openrl.trainer_accel_prefs": "tpu",
      "openrl.sampler_accel_prefs": "tpu",
    }
    enqueued: list[commands.Command] = []

    async def capture(command: commands.Command, **_: object) -> str:
      enqueued.append(command)
      return command.request_id

    with (
      patch.dict(os.environ, {"OPEN_RL_ENABLE_FFT": "true"}),
      patch.object(api_server, "checkpoint_info", return_value=ckpt),
      patch.object(api_server, "launch_worker_and_enqueue", side_effect=capture),
      patch.object(api_server, "enqueue", side_effect=capture),
    ):
      resp_create = self.post("create_model_from_state", {"state_path": "/tmp/ckpt", "user_metadata": tpu_meta})
      self.assertEqual(resp_create.status_code, 200, resp_create.text)

      resp_new_load = self.post(
        "load_weights",
        {"session_id": "sess-1", "model_seq_id": 0, "path": "/tmp/ckpt", "user_metadata": tpu_meta},
      )
      self.assertEqual(resp_new_load.status_code, 200, resp_new_load.text)

      resp_existing_load = self.post("load_weights", {"model_id": "existing-model", "path": "/tmp/ckpt"})
      self.assertEqual(resp_existing_load.status_code, 200, resp_existing_load.text)

    self.assertIsInstance(enqueued[0], commands.CreateModelFromState)
    self.assertEqual(enqueued[0].full_config, api_server.FFTConfig(cpu_offload=False, weight_sync_strategy="full"))
    self.assertIsInstance(enqueued[1], commands.LoadWeights)
    self.assertEqual(enqueued[1].full_config, api_server.FFTConfig(cpu_offload=False, weight_sync_strategy="full"))
    self.assertIsInstance(enqueued[2], commands.LoadWeights)
    self.assertIsNone(enqueued[2].full_config)


class TrainerBackendTest(ApiServerTest):
  """An Automodel model is LoRA only and shares a trainer with Automodel models
  of the same base, never with PyTorch ones."""

  def setUp(self) -> None:
    super().setUp()
    self.enterContext(patch("server.worker_manager.get_state_store", return_value=api_server.state))
    self.enterContext(patch.object(api_server, "worker_manager", RuntimeManager()))

  def metadata(self, model_id: str) -> dict:
    return json.loads(api_server.state.get_value_sync(f"open_rl:model_meta:{model_id}"))

  def active_set(self, model_id: str) -> str | None:
    return asyncio.run(api_server._resolve_active_set_id(model_id))

  def automodel(self, **extra) -> str:
    body = {"base_model": "m", "user_metadata": {"openrl.trainer_backend": "automodel"}, **extra}
    return self.post("create_model", body).json()["request_id"]

  def test_automodel_tenants_of_any_shape_share(self) -> None:
    first = self.automodel(lora_config={"rank": 16})
    other_shape = self.automodel(lora_config={"rank": 32, "train_mlp": False})
    self.assertEqual(self.metadata(first)["trainer_backend"], "automodel")
    self.assertEqual(self.active_set(first), "automodel-m-1")
    self.assertEqual(self.active_set(other_shape), "automodel-m-1")

  def test_the_default_is_pytorch_and_lora_shares(self) -> None:
    model_id = self.post("create_model", {"base_model": "m"}).json()["request_id"]
    self.assertEqual(self.metadata(model_id)["trainer_backend"], "pytorch")
    self.assertEqual(self.active_set(model_id), "m-1")

  def test_a_session_tag_supplies_the_backend(self) -> None:
    session_id = self.post("create_session", {"tags": ["openrl.trainer_backend=automodel"]}).json()["session_id"]
    model_id = self.post("create_model", {"base_model": "m", "session_id": session_id}).json()["request_id"]
    self.assertEqual(self.metadata(model_id)["trainer_backend"], "automodel")

  def test_full_fine_tuning_on_automodel_is_refused(self) -> None:
    with patch.dict(os.environ, {"OPEN_RL_ENABLE_FFT": "true"}):
      response = self.post(
        "create_model",
        {"base_model": "m", "user_metadata": {"openrl.trainer_backend": "automodel", "openrl.fine_tuning_type": "full"}},
      )
    self.assertEqual(response.status_code, 400)
    self.assertIn("LoRA only", response.json()["error"])

  def test_an_unknown_backend_is_refused(self) -> None:
    response = self.post("create_model", {"base_model": "m", "user_metadata": {"openrl.trainer_backend": "nope"}})
    self.assertEqual(response.status_code, 400)
    self.assertIn("openrl.trainer_backend", response.json()["error"])

  def test_jobs_on_one_trainer_image_share_apart_from_other_images(self) -> None:
    def create(image: str) -> str:
      session_id = self.post("create_session", {"tags": [f"openrl.trainer_backend={image}"]}).json()["session_id"]
      return self.post("create_model", {"base_model": "m", "session_id": session_id}).json()["request_id"]

    first, second, other = create("ghcr.io/org/trainer:1"), create("ghcr.io/org/trainer:1"), create("ghcr.io/org/trainer:2")
    self.assertEqual(self.metadata(first)["trainer_backend"], "ghcr.io/org/trainer:1")
    self.assertRegex(self.active_set(first), r"^image-[0-9a-f]{10}-m-1$")
    self.assertEqual(self.active_set(second), self.active_set(first))
    self.assertNotEqual(self.active_set(other), self.active_set(first))

  def test_tpu_jobs_share_apart_from_gpu_jobs_on_one_base_model(self) -> None:
    def create(*tags: str) -> str:
      session_id = self.post("create_session", {"tags": list(tags)}).json()["session_id"]
      return self.post("create_model", {"base_model": "m", "session_id": session_id}).json()["request_id"]

    both = "openrl.trainer_accel_prefs=tpu", "openrl.sampler_accel_prefs=tpu"
    first, second, gpu = create(*both), create(*both), create()
    self.assertEqual(self.active_set(first), "tpu-m-1")
    self.assertEqual(self.active_set(second), "tpu-m-1")
    self.assertEqual(self.active_set(gpu), "m-1")
    # Only one role on TPU is its own runtime, so jobs share only workers on the same hardware.
    self.assertEqual(self.active_set(create("openrl.trainer_accel_prefs=tpu")), "tpu-trainer-m-1")
    self.assertEqual(self.active_set(create("openrl.sampler_accel_prefs=tpu")), "tpu-sampler-m-1")
    self.assertRegex(self.active_set(create(*both, "openrl.trainer_backend=ghcr.io/org/trainer:1")), r"^tpu-image-[0-9a-f]{10}-m-1$")

  def test_a_local_worker_manager_refuses_a_trainer_image(self) -> None:
    with patch.object(api_server, "worker_manager", object.__new__(LocalWorkerManager)):
      response = self.post("create_model", {"base_model": "m", "user_metadata": {"openrl.trainer_backend": "ghcr.io/org/trainer:1"}})
    self.assertEqual(response.status_code, 400)
    self.assertIn("pods", response.json()["error"])

  def test_a_multi_gpu_trainer_is_automodel_only_and_never_shared(self) -> None:
    session_id = self.post("create_session", {"tags": ["openrl.trainer_backend=automodel", "openrl.trainer_device_count=4"]}).json()["session_id"]
    model_id = self.post("create_model", {"base_model": "m", "session_id": session_id}).json()["request_id"]
    self.assertEqual(self.metadata(model_id)["trainer_device_count"], 4)
    self.assertNotEqual(self.active_set(model_id), "automodel-m-1")

    response = self.post("create_model", {"base_model": "m", "user_metadata": {"openrl.trainer_device_count": "4"}})
    self.assertEqual(response.status_code, 400)
    self.assertIn("openrl.trainer_device_count above 1 needs openrl.trainer_backend=automodel", response.json()["error"])

  def test_trainer_device_count_is_accepted(self) -> None:
    tags = {"openrl.trainer_backend": "automodel", "openrl.trainer_device_count": "4"}
    model_id = self.post("create_model", {"base_model": "m", "user_metadata": tags}).json()["request_id"]
    meta = self.metadata(model_id)
    self.assertEqual(meta["trainer_device_count"], 4)
    self.assertNotIn("trainer_gpus", meta)
    self.assertNotEqual(self.active_set(model_id), "automodel-m-1")

  def test_trainer_gpus_alias_still_works(self) -> None:
    session_id = self.post("create_session", {"tags": ["openrl.trainer_backend=automodel", "openrl.trainer_gpus=4"]}).json()["session_id"]
    model_id = self.post("create_model", {"base_model": "m", "session_id": session_id}).json()["request_id"]
    meta = self.metadata(model_id)
    self.assertEqual(meta["trainer_device_count"], 4)
    self.assertNotIn("trainer_gpus", meta)
    self.assertNotEqual(self.active_set(model_id), "automodel-m-1")

    # The old name is still checked the way it was, and errors name it as written.
    response = self.post("create_model", {"base_model": "m", "user_metadata": {"openrl.trainer_gpus": "4"}})
    self.assertEqual(response.status_code, 400)
    self.assertIn("openrl.trainer_backend=automodel", response.json()["error"])
    response = self.post("create_model", {"base_model": "m", "user_metadata": {"openrl.trainer_backend": "automodel", "openrl.trainer_gpus": "9"}})
    self.assertEqual(response.status_code, 400)
    self.assertIn("openrl.trainer_gpus: Input should be less than or equal to 8", response.json()["error"])

  def test_conflicting_names_are_refused(self) -> None:
    tags = {"openrl.trainer_backend": "automodel", "openrl.trainer_device_count": "2", "openrl.trainer_gpus": "4"}
    response = self.post("create_model", {"base_model": "m", "user_metadata": tags})
    self.assertEqual(response.status_code, 400)
    self.assertIn("openrl.trainer_device_count=2", response.json()["error"])
    self.assertIn("openrl.trainer_gpus=4", response.json()["error"])

    # The two names are one setting, so a session and a model that disagree are refused too.
    session_id = self.post("create_session", {"tags": ["openrl.trainer_backend=automodel", "openrl.trainer_gpus=4"]}).json()["session_id"]
    response = self.post("create_model", {"base_model": "m", "session_id": session_id, "user_metadata": {"openrl.trainer_device_count": "2"}})
    self.assertEqual(response.status_code, 400)
    self.assertIn("openrl.trainer_gpus=4", response.json()["error"])

  def test_same_value_under_both_names_is_accepted(self) -> None:
    tags = {"openrl.trainer_backend": "automodel", "openrl.trainer_device_count": "4", "openrl.trainer_gpus": 4}
    model_id = self.post("create_model", {"base_model": "m", "user_metadata": tags}).json()["request_id"]
    self.assertEqual(self.metadata(model_id)["trainer_device_count"], 4)

  def test_trainer_cp_must_divide_the_trainer_device_count(self) -> None:
    tags = {"openrl.trainer_backend": "automodel", "openrl.trainer_device_count": "4"}
    model_id = self.post("create_model", {"base_model": "m", "user_metadata": {**tags, "openrl.trainer_cp": "4"}}).json()["request_id"]
    self.assertEqual(self.metadata(model_id)["trainer_cp"], 4)

    response = self.post("create_model", {"base_model": "m", "user_metadata": {**tags, "openrl.trainer_cp": "3"}})
    self.assertEqual(response.status_code, 400)
    self.assertIn("openrl.trainer_cp=3 must divide openrl.trainer_device_count=4", response.json()["error"])

  def test_a_server_without_a_worker_manager_refuses_automodel(self) -> None:
    with patch.object(api_server, "worker_manager", None):
      response = self.post("create_model", {"base_model": "m", "user_metadata": {"openrl.trainer_backend": "automodel"}})
    self.assertEqual(response.status_code, 400)
    self.assertIn("launches workers", response.json()["error"])

  def test_sampler_replicas_need_a_server_that_launches_pods(self) -> None:
    model_id = self.post("create_model", {"base_model": "m", "user_metadata": {"openrl.sampler_replicas": "4"}}).json()["request_id"]
    self.assertEqual(self.metadata(model_id)["sampler_replicas"], 4)

    with patch.object(api_server, "worker_manager", object.__new__(LocalWorkerManager)):
      response = self.post("create_model", {"base_model": "m", "user_metadata": {"openrl.sampler_replicas": "4"}})
    self.assertEqual(response.status_code, 400)
    self.assertIn("openrl.sampler_replicas above 1", response.json()["error"])

  def test_an_fft_job_sharing_its_trainers_gpu_cannot_ask_for_more_samplers(self) -> None:
    fft = {"openrl.fine_tuning_type": "full", "openrl.sampler_replicas": "4"}
    with patch.dict(os.environ, {"OPEN_RL_ENABLE_FFT": "true"}):
      self.assertEqual(self.post("create_model", {"base_model": "m", "user_metadata": fft}).status_code, 400)
      exclusive = self.post("create_model", {"base_model": "m", "user_metadata": {**fft, "openrl.exclusive": "true"}})
    self.assertEqual(self.metadata(exclusive.json()["request_id"])["sampler_replicas"], 4)

  def test_torchtitan_backend_accepts_multi_chip_tpu_fft_and_forces_full_weight_sync(self) -> None:
    base = {
      "openrl.fine_tuning_type": "full",
      "openrl.exclusive": "true",
      "openrl.trainer_backend": "torchtitan",
      "openrl.trainer_accel_prefs": "tpu",
      "openrl.trainer_device_count": "4",
    }
    with patch.dict(os.environ, {"OPEN_RL_ENABLE_FFT": "true"}):
      ok = self.post("create_model", {"base_model": "Qwen/Qwen3-8B", "user_metadata": base})
      self.assertEqual(ok.status_code, 200, ok.text)
      meta = self.metadata(ok.json()["request_id"])
      self.assertEqual(meta["trainer_backend"], "torchtitan")
      self.assertEqual(meta["trainer_device_count"], 4)
      self.assertEqual(meta["weight_sync_config"]["strategy"], "full")

      # LoRA is refused.
      lora = self.post("create_model", {"base_model": "Qwen/Qwen3-8B", "user_metadata": {**base, "openrl.fine_tuning_type": "lora"}})
      self.assertEqual(lora.status_code, 400)
      self.assertIn("full fine-tuning only", lora.json()["error"])

      # Context parallelism is refused on torchtitan.
      cp = self.post("create_model", {"base_model": "Qwen/Qwen3-8B", "user_metadata": {**base, "openrl.trainer_cp": "2"}})
      self.assertEqual(cp.status_code, 400)
      self.assertIn("openrl.trainer_cp above 1", cp.json()["error"])

      # Tensor-parallel sampler on TPU is accepted for FFT and refused for LoRA.
      tp = self.post(
        "create_model",
        {"base_model": "Qwen/Qwen3-8B", "user_metadata": {**base, "openrl.sampler_accel_prefs": "tpu", "openrl.sampler_device_count": "4"}},
      )
      self.assertEqual(tp.status_code, 200, tp.text)
      self.assertEqual(self.metadata(tp.json()["request_id"])["sampler_device_count"], 4)

      tp_lora = self.post(
        "create_model",
        {"base_model": "Qwen/Qwen3-8B", "user_metadata": {"openrl.sampler_accel_prefs": "tpu", "openrl.sampler_device_count": "4"}},
      )
      self.assertEqual(tp_lora.status_code, 400)
      self.assertIn("sampler_device_count above 1 on TPU", tp_lora.json()["error"])

  def test_multi_device_sampler_is_implicitly_exclusive_for_validation_and_cpu_offload(self) -> None:
    with patch.dict(os.environ, {"OPEN_RL_ENABLE_FFT": "true"}):
      # GPU trainer + 4-device TPU sampler is implicitly exclusive: accepted without openrl.exclusive=true, and CPU offload defaults off.
      mixed = self.post(
        "create_model",
        {
          "base_model": "Qwen/Qwen3-8B",
          "user_metadata": {"openrl.fine_tuning_type": "full", "openrl.sampler_accel_prefs": "tpu", "openrl.sampler_device_count": "4"},
        },
      )
      self.assertEqual(mixed.status_code, 200, mixed.text)
      mixed_meta = self.metadata(mixed.json()["request_id"])
      self.assertFalse(mixed_meta["full_config"]["cpu_offload"])

      # GPU FFT + 4-device GPU sampler without explicit exclusive or fft_cpu_offload defaults cpu_offload=False (matching OPEN_RL_TIME_SLICING=off).
      gpu_tp = self.post(
        "create_model",
        {"base_model": "Qwen/Qwen3-8B", "user_metadata": {"openrl.fine_tuning_type": "full", "openrl.sampler_device_count": "4"}},
      )
      self.assertEqual(gpu_tp.status_code, 200, gpu_tp.text)
      self.assertFalse(self.metadata(gpu_tp.json()["request_id"])["full_config"]["cpu_offload"])

      # Explicit fft_cpu_offload still wins, and single-device shared GPU FFT still defaults cpu_offload=True.
      explicit = self.post(
        "create_model",
        {
          "base_model": "Qwen/Qwen3-8B",
          "user_metadata": {"openrl.fine_tuning_type": "full", "openrl.sampler_device_count": "4", "openrl.fft_cpu_offload": "true"},
        },
      )
      self.assertEqual(explicit.status_code, 200, explicit.text)
      self.assertTrue(self.metadata(explicit.json()["request_id"])["full_config"]["cpu_offload"])

      shared = self.post("create_model", {"base_model": "Qwen/Qwen3-8B", "user_metadata": {"openrl.fine_tuning_type": "full"}})
      self.assertEqual(shared.status_code, 200, shared.text)
      self.assertTrue(self.metadata(shared.json()["request_id"])["full_config"]["cpu_offload"])

  def test_sampler_dtype_validation_on_create_model(self) -> None:
    with patch.dict(os.environ, {"OPEN_RL_ENABLE_FFT": "true"}):
      for mode in ("bfloat16", "float32", "fp8", "fp8_per_block", "fp8_per_tensor"):
        with self.subTest(mode=mode):
          resp = self.post(
            "create_model",
            {"base_model": "m", "user_metadata": {"openrl.fine_tuning_type": "full", "openrl.sampler_dtype": mode}},
          )
          self.assertEqual(resp.status_code, 200, resp.text)
          meta = self.metadata(resp.json()["request_id"])
          self.assertEqual(meta["sampler_dtype"], mode)
          self.assertEqual(meta["weight_sync_config"]["strategy"], "delta")

      for legacy in ("fp8_naive", "fp8_rlsafe", "bf16_fp8_mix", "fp8_tpu"):
        with self.subTest(legacy=legacy):
          resp = self.post(
            "create_model",
            {"base_model": "m", "user_metadata": {"openrl.fine_tuning_type": "full", "openrl.sampler_dtype": legacy}},
          )
          self.assertEqual(resp.status_code, 400)

    lora_bf16 = self.post("create_model", {"base_model": "m", "user_metadata": {"openrl.sampler_dtype": "bfloat16"}})
    self.assertEqual(lora_bf16.status_code, 200, lora_bf16.text)
    self.assertEqual(self.metadata(lora_bf16.json()["request_id"])["sampler_dtype"], "bfloat16")

    lora_fp8 = self.post("create_model", {"base_model": "m", "user_metadata": {"openrl.sampler_dtype": "fp8"}})
    self.assertEqual(lora_fp8.status_code, 400)
    self.assertIn("LoRA", lora_fp8.json()["error"])


class PreemptionSweepTest(unittest.IsolatedAsyncioTestCase):
  async def test_sweep_fails_pending_trainer_preserves_done_and_deletes_shared_only(self) -> None:
    from server.worker_manager import FAILED, owner_id

    store, state = InMemoryStore(), InMemoryStateStore()
    deleted, rows = [], []

    class Manager(RuntimeManager):
      def workers(self):
        return list(rows)

      def inspect_owner(self, owner):
        return [r for r in rows if r["owner"] == owner]

      def delete_workload(self, name):
        assert req_shared in store.futures_store
        deleted.append(name)

    with (
      patch.object(api_server, "store", store),
      patch.object(api_server, "state", state),
      patch("server.worker_manager.get_state_store", return_value=state),
      patch.object(api_server, "worker_manager", Manager()),
    ):
      async with asgi_client() as client:
        excl = (await client.post("/api/v1/create_model", json={"base_model": "m", "user_metadata": {"openrl.exclusive": True}})).json()["request_id"]
        shared = (await client.post("/api/v1/create_model", json={"base_model": "m"})).json()["request_id"]
        req_excl = (await client.post("/api/v1/optim_step", json={"model_id": excl, "adam_params": {"learning_rate": 1e-4}})).json()["request_id"]
        req_done = (await client.post("/api/v1/optim_step", json={"model_id": excl, "adam_params": {"learning_rate": 1e-4}})).json()["request_id"]
        req_shared = (await client.post("/api/v1/optim_step", json={"model_id": shared, "adam_params": {"learning_rate": 1e-4}})).json()["request_id"]
        await store.set_result(req_done, {"type": "optim_step", "metrics": {}})
        rows[:] = [
          {"owner": excl, "model_id": excl, "role": "trainer", "state": FAILED, "detail": "Preempted", "workload": "wl-excl"},
          {"owner": owner_id("m"), "model_id": "m", "role": "trainer", "state": FAILED, "detail": "Preempted", "workload": "wl-shared"},
        ]
        await api_server.sweep_failed_workers()
        res = await client.post("/api/v1/retrieve_future", json={"request_id": req_excl})
        self.assertEqual((res.status_code, res.json()["type"], res.json()["category"]), (200, "RequestFailedResponse", "server"))
        self.assertEqual((await client.post("/api/v1/retrieve_future", json={"request_id": req_done})).json()["type"], "optim_step")
        self.assertEqual(deleted, ["wl-shared"])
        for rid in (req_excl, req_done, req_shared):
          self.assertNotIn(rid, api_server.pending_train_keys)

  async def test_pending_train_keys_cleared_on_retrieve_reap_and_exclusive_delete(self) -> None:
    from server.session_registry import SessionRegistry
    from server.worker_manager import owner_id

    class FastStore(InMemoryStore):
      async def get_result(self, req_id, timeout):
        return await super().get_result(req_id, min(timeout, 0.01))

    store, state = FastStore(), InMemoryStateStore()
    with (
      patch.dict(os.environ, {"SAMPLING_BACKEND": "torch"}),
      patch.object(api_server, "store", store),
      patch.object(api_server, "state", state),
      patch.object(api_server, "session_registry", SessionRegistry(state)),
      patch("server.worker_manager.get_state_store", return_value=state),
      patch.object(api_server, "worker_manager", RuntimeManager()),
    ):
      async with asgi_client() as client:
        excl = (await client.post("/api/v1/create_model", json={"base_model": "m", "user_metadata": {"openrl.exclusive": True}})).json()["request_id"]
        shared_a = (await client.post("/api/v1/create_model", json={"base_model": "m"})).json()["request_id"]
        shared_b = (await client.post("/api/v1/create_model", json={"base_model": "m"})).json()["request_id"]

        req_done = (await client.post("/api/v1/optim_step", json={"model_id": excl, "adam_params": {"learning_rate": 1e-4}})).json()["request_id"]
        req_stale = (await client.post("/api/v1/optim_step", json={"model_id": excl, "adam_params": {"learning_rate": 1e-4}})).json()["request_id"]
        req_b = (await client.post("/api/v1/optim_step", json={"model_id": shared_b, "adam_params": {"learning_rate": 1e-4}})).json()["request_id"]
        key_done = f"{api_server.PENDING_TRAIN_PREFIX}{excl}:{req_done}"
        key_stale = f"{api_server.PENDING_TRAIN_PREFIX}{excl}:{req_stale}"
        key_b = f"{api_server.PENDING_TRAIN_PREFIX}{owner_id('m')}:{req_b}"

        # try_again keeps the pending key; a completed response removes it.
        self.assertEqual((await client.post("/api/v1/retrieve_future", json={"request_id": req_done})).json()["type"], "try_again")
        self.assertIn(key_done, await state.scan_values(api_server.PENDING_TRAIN_PREFIX))
        await store.set_result(req_done, {"type": "optim_step", "metrics": {}})
        self.assertEqual((await client.post("/api/v1/retrieve_future", json={"request_id": req_done})).json()["type"], "optim_step")
        self.assertNotIn(key_done, await state.scan_values(api_server.PENDING_TRAIN_PREFIX))
        self.assertNotIn(req_done, api_server.pending_train_keys)

        # Deleting a shared-runtime job must leave sibling jobs' pending keys intact; exclusive delete clears its owner's keys.
        self.assertEqual((await client.post("/api/v1/delete_model", json={"model_id": shared_a})).status_code, 200)
        self.assertIn(key_b, await state.scan_values(api_server.PENDING_TRAIN_PREFIX))
        self.assertEqual((await client.post("/api/v1/delete_model", json={"model_id": excl})).status_code, 200)
        self.assertNotIn(key_stale, await state.scan_values(api_server.PENDING_TRAIN_PREFIX))
        self.assertNotIn(req_stale, api_server.pending_train_keys)

        # Reaping an idle shared owner clears any remaining keys.
        await api_server.reap_owner(owner_id("m"))
        self.assertNotIn(key_b, await state.scan_values(api_server.PENDING_TRAIN_PREFIX))
        self.assertNotIn(req_b, api_server.pending_train_keys)


if __name__ == "__main__":
  unittest.main()
