"""Workaround: finalize EvalHub evaluation-card MLflow runs left in RUNNING.

When an EvalHub job finishes, the EvalHub service creates a separate MLflow run
(tagged ``evaluation_job_id=<job id>``) and uploads ``evaluation-card.json`` to
it, but never ends the run, so it stays RUNNING in the MLflow UI.

``finalize_evaluation_card_run`` marks that existing run FINISHED, but only when
all of these hold:

* the freshly fetched EvalHub job state is ``completed``;
* exactly one run in the job's MLflow experiment carries the matching
  ``evaluation_job_id`` tag;
* that run's ``evaluation-card.json`` names the same job and records
  ``results.status.state == "completed"``.

The run's metrics, params, tags and artifacts are not touched. Only the run
status and ``end_time`` change, through MLflow's ``runs/update`` REST API (the
call ``MlflowClient.set_terminated`` makes). Every request is scoped to the
tenant namespace with ``X-MLFLOW-WORKSPACE`` and the caller's bearer token.

This does NOT fix missing native GuideLLM metrics or reports in MLflow.
"""

from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable
from urllib.parse import quote, urlsplit, urlunsplit

import httpx

EVAL_CARD_FILE = "evaluation-card.json"
EVAL_CARD_TAG = "evaluation_job_id"
WORKSPACE_HEADER = "X-MLFLOW-WORKSPACE"

_API = "/api/2.0/mlflow"
_ARTIFACTS_API = "/api/2.0/mlflow-artifacts/artifacts"
_SAFE_JOB_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]*$")
_CA_CANDIDATES = (
    "/etc/pki/ca-trust/source/anchors/service-ca.crt",
    "/var/run/secrets/kubernetes.io/serviceaccount/service-ca.crt",
    "/var/run/secrets/kubernetes.io/serviceaccount/ca.crt",
)

# Result statuses
FINALIZED = "finalized"
ALREADY_FINISHED = "already_finished"
JOB_NOT_COMPLETED = "job_not_completed"
RUN_TERMINAL = "run_terminal_status"
FAILED = "failed"


@dataclass
class FinalizeResult:
    job_id: str
    status: str
    message: str
    run_id: str | None = None
    experiment_id: str | None = None

    @property
    def ok(self) -> bool:
        """True only when the run is verified FINISHED (updated now or before)."""
        return self.status in (FINALIZED, ALREADY_FINISHED)


class _AuthError(Exception):
    pass


class _Transient(Exception):
    """Condition that may clear on retry (card not yet uploaded, 5xx, network)."""


class _Fatal(Exception):
    """Condition that retrying will not fix."""


# ---------------------------------------------------------------------------
# Configuration helpers
# ---------------------------------------------------------------------------

def normalize_tracking_uri(uri: str) -> str:
    """Return the MLflow server base URL without trailing slash or API suffix.

    Follows the repository convention: external OpenShift routes (``.apps.``)
    serve MLflow under ``/mlflow``, so that prefix is added only when it is
    missing. A pasted ``.../api/2.0/mlflow`` suffix is dropped, so the prefix
    is never duplicated.
    """
    uri = (uri or "").strip()
    if not uri:
        return ""
    parts = urlsplit(uri)
    path = parts.path.rstrip("/")
    for suffix in (_ARTIFACTS_API, _API, "/api/2.0"):
        if path.endswith(suffix):
            path = path[: -len(suffix)].rstrip("/")
            break
    if ".apps." in parts.netloc and not path.endswith("/mlflow"):
        path = f"{path}/mlflow"
    return urlunsplit((parts.scheme, parts.netloc, path, "", "")).rstrip("/")


def resolve_tls_verify(verify: bool | str | None = None) -> bool | str:
    """Resolve TLS verification the same way the EvalHub SDK MLflow client does.

    Order: explicit ``verify`` argument, then ``MLFLOW_TRACKING_INSECURE_TLS`` /
    ``MLFLOW_INSECURE_SKIP_TLS_VERIFY``, then ``MLFLOW_TRACKING_SERVER_CERT_PATH``,
    ``SSL_CERT_FILE`` and ``REQUESTS_CA_BUNDLE``, then the OpenShift service CA
    when present, and finally the system trust store.
    """
    if verify is not None:
        return verify
    for name in ("MLFLOW_TRACKING_INSECURE_TLS", "MLFLOW_INSECURE_SKIP_TLS_VERIFY"):
        if os.environ.get(name, "").strip().lower() in ("true", "1"):
            return False
    for name in ("MLFLOW_TRACKING_SERVER_CERT_PATH", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE"):
        path = os.environ.get(name, "").strip()
        if path and Path(path).exists():
            return path
    for path in _CA_CANDIDATES:
        if Path(path).exists():
            return path
    return True


# ---------------------------------------------------------------------------
# MLflow REST access (workspace-scoped)
# ---------------------------------------------------------------------------

class _MlflowRest:
    def __init__(self, http: httpx.Client, base_url: str):
        self._http = http
        self._base = base_url

    def _check(self, resp: httpx.Response, what: str) -> httpx.Response:
        code = resp.status_code
        if code in (401, 403):
            raise _AuthError(
                f"{what}: HTTP {code}. The token was rejected or lacks access to "
                f"this MLflow workspace."
            )
        if code == 404:
            return resp
        if code >= 500 or code == 429:
            raise _Transient(f"{what}: HTTP {code} {resp.text[:200]}")
        if code >= 400:
            raise _Fatal(f"{what}: HTTP {code} {resp.text[:200]}")
        return resp

    def _json(self, method: str, path: str, what: str, **kw: Any) -> dict | None:
        try:
            resp = self._http.request(method, f"{self._base}{_API}{path}", **kw)
        except httpx.TransportError as e:
            raise _Transient(f"{what}: {type(e).__name__}: {e}") from e
        resp = self._check(resp, what)
        if resp.status_code == 404:
            return None
        try:
            return resp.json()
        except ValueError as e:
            raise _Fatal(f"{what}: response is not JSON (check MLFLOW_TRACKING_URI)") from e

    def get_experiment(self, experiment_id: str) -> dict | None:
        data = self._json("GET", "/experiments/get", "get experiment",
                          params={"experiment_id": experiment_id})
        return (data or {}).get("experiment")

    def get_experiment_by_name(self, name: str) -> dict | None:
        data = self._json("GET", "/experiments/get-by-name", "get experiment by name",
                          params={"experiment_name": name})
        return (data or {}).get("experiment")

    def search_runs_by_job(self, experiment_id: str, job_id: str) -> list[dict]:
        body = {
            "experiment_ids": [experiment_id],
            "filter": f"tags.{EVAL_CARD_TAG} = '{job_id}'",
            "run_view_type": "ACTIVE_ONLY",
            "max_results": 50,
        }
        data = self._json("POST", "/runs/search", "search runs", json=body)
        return (data or {}).get("runs", []) or []

    def get_run(self, run_id: str) -> dict:
        data = self._json("GET", "/runs/get", "get run", params={"run_id": run_id})
        if not data or "run" not in data:
            raise _Fatal(f"get run: run {run_id} not found")
        return data["run"]

    def set_terminated(self, run_id: str, status: str, end_time_ms: int) -> None:
        data = self._json("POST", "/runs/update", "update run",
                          json={"run_id": run_id, "status": status, "end_time": end_time_ms})
        if data is None:
            raise _Fatal(f"update run: run {run_id} not found")

    def download_artifact(self, candidates: list[str]) -> bytes | None:
        """Return the first candidate's content, or None if every path is 404."""
        for rel in candidates:
            url = f"{self._base}{_ARTIFACTS_API}/{quote(rel, safe='/')}"
            try:
                resp = self._http.get(url)
            except httpx.TransportError as e:
                raise _Transient(f"download {EVAL_CARD_FILE}: {type(e).__name__}: {e}") from e
            resp = self._check(resp, f"download {EVAL_CARD_FILE}")
            if resp.status_code != 404:
                return resp.content
        return None


def _card_paths(experiment_id: str, run_info: dict, artifact_location: str | None) -> list[str]:
    """Candidate proxied-artifact paths for the card.

    The first matches how the EvalHub service uploads it:
    ``[<artifact_location>/]<experiment_id>/<run_id>/artifacts/evaluation-card.json``.
    The second is taken from the run's own ``artifact_uri``, such as the
    workspace-scoped ``mlflow-artifacts:/workspaces/<ns>/...``.
    """
    run_id = run_info["run_id"]
    paths = []
    prefix = (artifact_location or "").strip().strip("/")
    upstream = f"{experiment_id}/{run_id}/artifacts/{EVAL_CARD_FILE}"
    paths.append(f"{prefix}/{upstream}" if prefix else upstream)
    uri = run_info.get("artifact_uri", "") or ""
    if uri.startswith("mlflow-artifacts:"):
        root = uri.removeprefix("mlflow-artifacts:").lstrip("/").rstrip("/")
        if root:
            paths.append(f"{root}/{EVAL_CARD_FILE}")
    elif f"{_ARTIFACTS_API}/" in uri:
        root = uri.split(f"{_ARTIFACTS_API}/", 1)[1].rstrip("/")
        paths.append(f"{root}/{EVAL_CARD_FILE}")
    return list(dict.fromkeys(paths))


def _tag(run: dict, key: str) -> str | None:
    for t in (run.get("data", {}) or {}).get("tags", []) or []:
        if t.get("key") == key:
            return t.get("value")
    return None


def _state_str(state: Any) -> str:
    return str(getattr(state, "value", state) or "").strip().lower()


# ---------------------------------------------------------------------------
# Public entry point
# ---------------------------------------------------------------------------

def finalize_evaluation_card_run(
    evalhub_client: Any,
    job_id: str,
    *,
    namespace: str,
    token: str | None,
    tracking_uri: str | None = None,
    verify: bool | str | None = None,
    max_attempts: int = 6,
    retry_interval: float = 10.0,
    timeout: float = 30.0,
    transport: httpx.BaseTransport | None = None,
    sleep: Callable[[float], None] = time.sleep,
    clock_ms: Callable[[], int] = lambda: int(time.time() * 1000),
    verbose: bool = True,
) -> FinalizeResult:
    """Mark the job's existing evaluation-card MLflow run FINISHED.

    The function is idempotent and never raises for expected conditions; check
    ``result.ok`` and ``result.message``. ``tracking_uri`` defaults to
    ``MLFLOW_TRACKING_URI``. ``transport`` exists for tests.
    """

    def done(status: str, message: str, **kw: Any) -> FinalizeResult:
        res = FinalizeResult(job_id=job_id, status=status, message=message, **kw)
        if verbose:
            mark = "✓" if res.ok else ("–" if status == JOB_NOT_COMPLETED else "✗")
            print(f"[MLflow finalize] {mark} {message}")
        return res

    # 1. Re-fetch the job: only a freshly confirmed "completed" job qualifies.
    try:
        job = evalhub_client.jobs.get(job_id)
    except Exception as e:  # noqa: BLE001 - surface any SDK/HTTP failure
        return done(FAILED, f"Could not fetch EvalHub job {job_id}: {e}")
    state = _state_str(getattr(job, "state", None))
    if state != "completed":
        return done(JOB_NOT_COMPLETED,
                    f"EvalHub job {job_id} state is '{state or 'unknown'}'; "
                    f"MLflow run left unchanged.")

    if not _SAFE_JOB_ID.match(job_id or ""):
        return done(FAILED, f"Unexpected job id format {job_id!r}; refusing to build a filter.")
    if not namespace:
        return done(FAILED, "NAMESPACE is empty; cannot scope MLflow requests to a workspace.")
    if not token:
        return done(FAILED, "No auth token available (EVALHUB_AUTH_TOKEN / oc whoami -t).")
    base = normalize_tracking_uri(tracking_uri or os.getenv("MLFLOW_TRACKING_URI", ""))
    if not base:
        return done(FAILED, "MLFLOW_TRACKING_URI is not set in .env.")

    resource = getattr(job, "resource", None)
    experiment_id = str(getattr(resource, "mlflow_experiment_id", "") or "")
    exp_cfg = getattr(job, "experiment", None)
    exp_name = getattr(exp_cfg, "name", None)
    artifact_location = getattr(exp_cfg, "artifact_location", None)

    http = httpx.Client(
        headers={
            "Authorization": f"Bearer {token}",
            WORKSPACE_HEADER: namespace,
            "Accept": "application/json",
        },
        verify=resolve_tls_verify(verify),
        timeout=timeout,
        transport=transport,
    )
    api = _MlflowRest(http, base)
    last_reason = "no attempt made"
    if not experiment_id and not exp_name:
        http.close()
        return done(FAILED, f"Job {job_id} has no MLflow experiment id or name.")
    resolved_exp: str | None = None
    try:
        attempts = max(1, int(max_attempts))
        for attempt in range(1, attempts + 1):
            try:
                # 2. Resolve the job's experiment inside this workspace (once).
                if resolved_exp is None:
                    exp = (api.get_experiment(experiment_id) if experiment_id
                           else api.get_experiment_by_name(exp_name))
                    if not exp:
                        return done(FAILED, f"MLflow experiment {experiment_id or exp_name!r} "
                                            f"not found in workspace '{namespace}'.")
                    resolved_exp = str(exp.get("experiment_id") or experiment_id)
                    experiment_id = resolved_exp
                # 3. Find, verify and finalize the run (retried while the card is pending).
                return _finalize_once(api, job_id, experiment_id, artifact_location,
                                      clock_ms, done)
            except _AuthError as e:
                return done(FAILED, f"MLflow authentication failed: {e}",
                            experiment_id=experiment_id)
            except _Fatal as e:
                return done(FAILED, str(e), experiment_id=experiment_id)
            except _Transient as e:
                last_reason = str(e)
                if attempt < attempts:
                    if verbose:
                        print(f"[MLflow finalize] attempt {attempt}/{attempts}: {last_reason}; "
                              f"retrying in {retry_interval:g}s")
                    sleep(retry_interval)
        return done(FAILED, f"Gave up after {attempts} attempts: {last_reason}",
                    experiment_id=experiment_id)
    finally:
        http.close()


def _finalize_once(api: _MlflowRest, job_id: str, experiment_id: str,
                   artifact_location: str | None, clock_ms: Callable[[], int],
                   done: Callable[..., FinalizeResult]) -> FinalizeResult:
    runs = [
        r for r in api.search_runs_by_job(experiment_id, job_id)
        if _tag(r, EVAL_CARD_TAG) == job_id
        and str(r.get("info", {}).get("experiment_id", experiment_id)) == experiment_id
    ]
    if not runs:
        raise _Transient(f"no run tagged {EVAL_CARD_TAG}={job_id} in experiment {experiment_id} yet")
    if len(runs) > 1:
        ids = ", ".join(r["info"]["run_id"] for r in runs)
        raise _Fatal(f"Ambiguous: {len(runs)} runs tagged {EVAL_CARD_TAG}={job_id} ({ids}); "
                     f"not updating any of them.")

    info = runs[0]["info"]
    run_id = info["run_id"]
    status = info.get("status", "")
    ctx = {"run_id": run_id, "experiment_id": experiment_id}
    if status == "FINISHED":
        return done(ALREADY_FINISHED, f"Run {run_id} is already FINISHED; nothing to do.", **ctx)
    if status != "RUNNING":
        return done(RUN_TERMINAL, f"Run {run_id} has status {status or 'unknown'}; "
                                  f"not overwriting it.", **ctx)

    # Verify the card belongs to this job and records success.
    raw = api.download_artifact(_card_paths(experiment_id, info, artifact_location))
    if raw is None:
        raise _Transient(f"{EVAL_CARD_FILE} not yet available on run {run_id}")
    try:
        card = json.loads(raw)
    except ValueError:
        raise _Transient(f"{EVAL_CARD_FILE} on run {run_id} is not valid JSON yet")
    card_job = ((card.get("metadata") or {}).get("evaluation_job_id")
                if isinstance(card, dict) else None)
    if card_job != job_id:
        raise _Fatal(f"{EVAL_CARD_FILE} on run {run_id} is for job {card_job!r}, "
                     f"not {job_id!r}; not updating.")
    card_state = _state_str(((card.get("results") or {}).get("status") or {}).get("state"))
    if card_state in ("pending", "running"):
        raise _Transient(f"{EVAL_CARD_FILE} still reports state '{card_state}'")
    if card_state != "completed":
        raise _Fatal(f"{EVAL_CARD_FILE} on run {run_id} records state "
                     f"'{card_state or 'missing'}', not 'completed'; not updating.")

    # Update, then read back.
    end_time = clock_ms()
    api.set_terminated(run_id, "FINISHED", end_time)
    after = api.get_run(run_id).get("info", {})
    if after.get("status") != "FINISHED":
        raise _Fatal(f"Run {run_id} still reports {after.get('status')!r} after update.")
    return done(FINALIZED, f"Run {run_id} marked FINISHED (experiment {experiment_id}, "
                           f"end_time={after.get('end_time', end_time)}).", **ctx)
