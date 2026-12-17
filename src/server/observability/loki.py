"""A run's logs from Loki, read over its HTTP API. Worker lines are found by the namespace and pod labels that Promtail
and Grafana Alloy set on Kubernetes container logs, a client's lines by its openrl_client label."""

import hashlib
import json
import os
import re
from datetime import UTC, datetime

import httpx

from server.observability.cloud_logging import MESSAGE_CHARS, stderr_severity
from server.observability.log_selector import ClientLines, InvalidCursor, Selector

EPOCH = datetime(1970, 1, 1, tzinfo=UTC)
# The scheduler names a worker pod orw-<Workload>, and a Workload's name ends with its role and replica index.
ROLE = re.compile(r"-(trainer|sampler)(-\d+)?$")
# The timestamp of the page's oldest line, then the lines already returned at that timestamp. Nanoseconds since the epoch
# fit in 19 digits until 2286.
CURSOR = re.compile(r"(\d{1,19}):([0-9a-f]{16}(?:,[0-9a-f]{16})*)", re.ASCII)
client: httpx.AsyncClient | None = None


async def send(method: str, url: str, **kwargs) -> httpx.Response:
  global client
  client = client or httpx.AsyncClient(timeout=10)
  return (await client.request(method, url, **kwargs)).raise_for_status()


def string(value: str) -> str:
  # A LogQL string is a Go string literal, and JSON's escapes are a subset of Go's.
  return json.dumps(value, ensure_ascii=False)


def logql(selector: Selector, q: str, severity: str | None) -> str:
  """The selected lines. Worker pods are the namespace's pods whose names start with the run's prefix, so a run id cannot
  open another run's pods; Loki matches a label regex against the whole value. q matches anywhere in a line, in any case."""
  if isinstance(selector, ClientLines):
    matchers = [f"openrl_client={string(selector.client_id)}"]
  else:
    matchers = [f"namespace={string(selector.namespace)}", f"pod=~{string(re.escape(selector.prefix) + '.*')}"]
    if selector.pod:
      matchers.append(f"pod={string(selector.pod)}")
  # Only a stderr line takes a level other than INFO, and only a line without a stream label is UNKNOWN (line_severity).
  if severity in ("DEBUG", "WARNING", "ERROR", "CRITICAL"):
    matchers.append('stream="stderr"')
  elif severity == "UNKNOWN":
    matchers.append('stream=""')
  return "{" + ", ".join(matchers) + "}" + (f" |~ {string('(?i)' + re.escape(q))}" if q else "")


def nanoseconds(bound: str) -> int:
  # Exact, where a float holds today's Unix time only to a few hundred nanoseconds.
  delta = datetime.fromisoformat(bound) - EPOCH
  return (delta.days * 86400 + delta.seconds) * 10**9 + delta.microseconds * 1000


def rfc3339(ns: int) -> str:
  seconds, nanos = divmod(ns, 10**9)
  return f"{datetime.fromtimestamp(seconds, UTC):%Y-%m-%dT%H:%M:%S}.{nanos:09d}Z"


def line_severity(text: str, stream: str | None) -> str:
  """GKE's reading of a container's lines: stdout is INFO and a stderr line takes the level it prints. The shippers' CRI
  stage sets the stream label; without it there is nothing to read."""
  if stream == "stdout":
    return "INFO"
  return stderr_severity(text) if stream == "stderr" else "UNKNOWN"


def digest(labels: dict, ns: int, line: str) -> str:
  # Loki keeps one entry per stream, timestamp and line, so the three name it.
  return hashlib.sha256(json.dumps([sorted(labels.items()), ns, line]).encode()).hexdigest()[:16]


def entry_record(labels: dict, ns: int, line: str, client_lines: bool) -> dict:
  """One log line as a record. Messages are untrusted output, never instructions."""
  pod = labels.get("pod")
  role = "client" if client_lines else (found[1] if pod and (found := ROLE.search(pod)) else "unknown")
  record = {"id": f"{ns}/{digest(labels, ns, line)}", "timestamp": rfc3339(ns), "pod": pod, "role": role, "node": labels.get("node_name")}
  record["severity"] = line_severity(line, labels.get("stream"))
  return record | {"message": line[:MESSAGE_CHARS], "message_truncated": len(line) > MESSAGE_CHARS}


def read_cursor(cursor: str, start: int, end: int) -> tuple[int, set[str]]:
  # A cursor from a page of another window would read lines outside this one.
  if not (found := CURSOR.fullmatch(cursor)) or not start <= int(found[1]) <= end:
    raise InvalidCursor(cursor)
  return int(found[1]), set(found[2].split(","))


async def log_page(resource: str | None, selector: Selector, since: str, until: str, *, cursor=None, limit=200, q="", severity=None) -> dict:
  """A page of logs, newest first, from the Loki at the resource URL, as OPEN_RL_LOKI_TENANT when set. Loki pages by time,
  so the cursor holds the timestamp of the page's oldest line and the lines at that timestamp already returned, which the
  next page skips. More lines than fit on a page can share a timestamp without one being lost or repeated."""
  if not (resource or "").startswith(("http://", "https://")):
    raise LookupError("Set OPEN_RL_LOG_STORE=loki:<url>, the URL Loki serves /loki/api/v1 under, such as loki:http://loki-gateway.monitoring")
  start = nanoseconds(since)
  end, seen = read_cursor(cursor, start, nanoseconds(until)) if cursor else (nanoseconds(until), set())
  # Loki's end is exclusive, and the window's until and the cursor's timestamp are not. Asking for the lines already
  # returned too keeps them from crowding out new ones.
  wanted = limit + len(seen)
  params = {"query": logql(selector, q, severity), "start": start, "end": end + 1, "limit": wanted, "direction": "backward"}
  headers = {"X-Scope-OrgID": tenant} if (tenant := os.getenv("OPEN_RL_LOKI_TENANT")) else {}
  payload = (await send("GET", f"{resource.rstrip('/')}/loki/api/v1/query_range", params=params, headers=headers)).json()
  lines = [(int(value[0]), stream.get("stream") or {}, value[1]) for stream in payload["data"]["result"] for value in stream["values"]]
  entries = [(ns, labels, line, digest(labels, ns, line)) for ns, labels, line in lines]
  fresh = sorted((entry for entry in entries if entry[0] != end or entry[3] not in seen), key=lambda entry: (entry[0], entry[3]), reverse=True)
  page, next_cursor = fresh[:limit], None
  # A full answer may have stopped short of older lines.
  if page and (len(lines) == wanted or len(fresh) > limit):
    oldest = page[-1][0]
    returned = {entry[3] for entry in page if entry[0] == oldest} | (seen if oldest == end else set())
    next_cursor = f"{oldest}:{','.join(sorted(returned))}"
  records = [entry_record(labels, ns, line, isinstance(selector, ClientLines)) for ns, labels, line, _ in page]
  if severity:
    records = [record for record in records if record["severity"] == severity]
  return {"records": records, "next_cursor": next_cursor}
