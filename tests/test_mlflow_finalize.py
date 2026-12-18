"""Mocked tests for utils.mlflow_finalize (no cluster access needed).

Run from the repository root:  python -m pytest tests/test_mlflow_finalize.py -q
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from utils import mlflow_finalize as mf  # noqa: E402

NS = "test-ns"
TOKEN = "test-token"
JOB = "job-abc123"
EXP = "17"
RUN = "run-1"
BASE = "https://mlflow.example.svc:8443"
END_MS = 1_700_000_999_000


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------

def make_job(state="completed", job_id=JOB, experiment_id=EXP, exp_name="guidellm-quick"):
    return SimpleNamespace(
        id=job_id,
        state=SimpleNamespace(value=state),
        resource=SimpleNamespace(id=job_id, mlflow_experiment_id=experiment_id),
        experiment=SimpleNamespace(name=exp_name, artifact_location=None),
    )


class FakeEvalHub:
    def __init__(self, job=None, error=None):
        self._job, self._error = job, error
        self.calls = 0
        self.jobs = self

    def get(self, job_id):
        self.calls += 1
        if self._error:
            raise self._error
        return self._job


def make_card(job_id=JOB, state="completed"):
    return {
        "card_version": "1",
        "schema_version": "1",
        "metadata": {"evaluation_job_id": job_id, "created_at": "2026-12-01T00:00:00Z"},
        "context": {"model": {"name": "m", "url": "u"}},
        "results": {"status": {"state": state}},
    }


class FakeMlflow:
    """Workspace-aware MLflow REST stub that records every request."""

    def __init__(self, runs=None, card=None, card_after=0):
        self.runs = runs if runs is not None else [self.run(RUN)]
        self.card = make_card() if card is None else card
        self.card_after = card_after  # card download 404s this many times first
        self.card_requests = 0
        self.requests: list[httpx.Request] = []
        self.updates: list[dict] = []
        self.fail: dict[str, int] = {}  # path -> HTTP status to force
        self.ignore_update = False

    @staticmethod
    def run(run_id, job_id=JOB, status="RUNNING", exp=EXP):
        return {
            "info": {
                "run_id": run_id, "experiment_id": exp, "status": status,
                "start_time": 1_700_000_000_000, "end_time": None,
                "artifact_uri": f"mlflow-artifacts:/workspaces/{NS}/{exp}/{run_id}/artifacts",
            },
            "data": {
                "tags": [{"key": "evaluation_job_id", "value": job_id},
                         {"key": "context", "value": "eval-hub"}],
                "metrics": [{"key": "m", "value": 1.0}],
                "params": [{"key": "p", "value": "v"}],
            },
        }

    def transport(self):
        return httpx.MockTransport(self.handle)

    def handle(self, req: httpx.Request) -> httpx.Response:
        self.requests.append(req)
        if req.headers.get("authorization") != f"Bearer {TOKEN}":
            return httpx.Response(401, json={"error_code": "UNAUTHENTICATED"})
        if req.headers.get("x-mlflow-workspace") != NS:
            return httpx.Response(403, json={"error_code": "PERMISSION_DENIED"})
        path = req.url.path
        assert path.startswith("/api/2.0/"), path  # no duplicated /mlflow prefix etc.
        if path in self.fail:
            return httpx.Response(self.fail[path], json={"error_code": "X", "message": "boom"})

        if path == "/api/2.0/mlflow/experiments/get":
            if req.url.params["experiment_id"] != EXP:
                return httpx.Response(404, json={"error_code": "RESOURCE_DOES_NOT_EXIST"})
            return httpx.Response(200, json={"experiment": {"experiment_id": EXP, "name": "x"}})
        if path == "/api/2.0/mlflow/experiments/get-by-name":
            return httpx.Response(200, json={"experiment": {"experiment_id": EXP, "name": "x"}})
        if path == "/api/2.0/mlflow/runs/search":
            body = json.loads(req.content)
            assert body["experiment_ids"] == [EXP]
            assert body["filter"] == f"tags.evaluation_job_id = '{JOB}'"
            return httpx.Response(200, json={"runs": self.runs} if self.runs else {})
        if path == "/api/2.0/mlflow/runs/get":
            run = self._find(req.url.params["run_id"])
            return httpx.Response(200, json={"run": run}) if run else httpx.Response(404)
        if path == "/api/2.0/mlflow/runs/update":
            body = json.loads(req.content)
            self.updates.append(body)
            run = self._find(body["run_id"])
            if not self.ignore_update:
                run["info"]["status"] = body["status"]
                run["info"]["end_time"] = body["end_time"]
            return httpx.Response(200, json={"run_info": run["info"]})
        if path.startswith("/api/2.0/mlflow-artifacts/artifacts/"):
            self.card_requests += 1
            if path.endswith(f"/{EXP}/{RUN}/artifacts/evaluation-card.json") and \
                    self.card_requests > self.card_after:
                return httpx.Response(200, content=json.dumps(self.card).encode())
            return httpx.Response(404, json={"error_code": "RESOURCE_DOES_NOT_EXIST"})
        return httpx.Response(404)

    def _find(self, run_id):
        return next((r for r in self.runs if r["info"]["run_id"] == run_id), None)

    def mutating_requests(self):
        return [r for r in self.requests if r.url.path.endswith("/runs/update")]


def run_finalize(fake, evalhub=None, **kw):
    sleeps: list[float] = []
    kw.setdefault("tracking_uri", BASE)
    res = mf.finalize_evaluation_card_run(
        evalhub or FakeEvalHub(make_job()),
        JOB,
        namespace=NS,
        token=TOKEN,
        transport=fake.transport() if fake else None,
        sleep=sleeps.append,
        clock_ms=lambda: END_MS,
        max_attempts=kw.pop("max_attempts", 3),
        retry_interval=5,
        verbose=False,
        **kw,
    )
    return res, sleeps


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_successful_finalization_preserves_run_data():
    fake = FakeMlflow()
    before = json.loads(json.dumps(fake.runs[0]))
    res, sleeps = run_finalize(fake)

    assert res.ok and res.status == mf.FINALIZED
    assert res.run_id == RUN and res.experiment_id == EXP
    assert fake.updates == [{"run_id": RUN, "status": "FINISHED", "end_time": END_MS}]
    run = fake.runs[0]
    assert run["info"]["status"] == "FINISHED" and run["info"]["end_time"] == END_MS
    assert run["info"]["start_time"] == before["info"]["start_time"]
    assert run["data"] == before["data"]  # tags/metrics/params untouched
    assert sleeps == []
    # Read-back happened after the update; all requests scoped + authenticated.
    paths = [r.url.path for r in fake.requests]
    assert paths.index("/api/2.0/mlflow/runs/get") > paths.index("/api/2.0/mlflow/runs/update")
    assert all(r.headers["x-mlflow-workspace"] == NS for r in fake.requests)
    assert all(r.headers["authorization"] == f"Bearer {TOKEN}" for r in fake.requests)


def test_already_finished_is_noop():
    fake = FakeMlflow(runs=[FakeMlflow.run(RUN, status="FINISHED")])
    res, _ = run_finalize(fake)
    assert res.ok and res.status == mf.ALREADY_FINISHED
    assert fake.mutating_requests() == []


@pytest.mark.parametrize("status", ["FAILED", "KILLED", "SCHEDULED"])
def test_other_run_status_not_overwritten(status):
    fake = FakeMlflow(runs=[FakeMlflow.run(RUN, status=status)])
    res, _ = run_finalize(fake)
    assert not res.ok and res.status == mf.RUN_TERMINAL
    assert fake.mutating_requests() == []


@pytest.mark.parametrize("state", ["failed", "running", "pending", "cancelled", "partially_failed"])
def test_non_completed_job_makes_no_mlflow_calls(state):
    fake = FakeMlflow()
    evalhub = FakeEvalHub(make_job(state=state))
    res, _ = run_finalize(fake, evalhub=evalhub)
    assert not res.ok and res.status == mf.JOB_NOT_COMPLETED
    assert evalhub.calls == 1  # state re-fetched, not trusted from caller
    assert fake.requests == []


def test_delayed_card_is_retried_then_finalized():
    fake = FakeMlflow(card_after=2)  # 404 for first two downloads
    res, sleeps = run_finalize(fake, max_attempts=4)
    assert res.ok and res.status == mf.FINALIZED
    assert len(sleeps) >= 1
    assert len(fake.updates) == 1


def test_delayed_run_search_is_retried():
    fake = FakeMlflow(runs=[])
    res, sleeps = run_finalize(fake, max_attempts=3)
    assert not res.ok and res.status == mf.FAILED
    assert "Gave up after 3 attempts" in res.message
    assert sleeps == [5, 5]
    assert fake.mutating_requests() == []


def test_card_never_appears_exhausts_retries():
    fake = FakeMlflow(card_after=99)
    res, sleeps = run_finalize(fake, max_attempts=3)
    assert not res.ok and "not yet available" in res.message
    assert len(sleeps) == 2
    assert fake.mutating_requests() == []


def test_card_for_different_job_is_rejected():
    fake = FakeMlflow(card=make_card(job_id="job-other"))
    res, sleeps = run_finalize(fake)
    assert not res.ok and "job-other" in res.message
    assert sleeps == []  # mismatch is not retried
    assert fake.mutating_requests() == []


def test_card_without_successful_completion_is_rejected():
    fake = FakeMlflow(card=make_card(state="failed"))
    res, _ = run_finalize(fake)
    assert not res.ok and "'failed'" in res.message
    assert fake.mutating_requests() == []


def test_search_result_with_wrong_tag_is_ignored():
    fake = FakeMlflow(runs=[FakeMlflow.run(RUN, job_id="job-other")])
    res, _ = run_finalize(fake, max_attempts=1)
    assert not res.ok and "no run tagged" in res.message
    assert fake.mutating_requests() == []


def test_ambiguous_matches_are_not_updated():
    fake = FakeMlflow(runs=[FakeMlflow.run("run-1"), FakeMlflow.run("run-2")])
    res, sleeps = run_finalize(fake)
    assert not res.ok and "Ambiguous" in res.message
    assert "run-1" in res.message and "run-2" in res.message
    assert sleeps == []
    assert fake.mutating_requests() == []


def test_auth_error_stops_immediately():
    fake = FakeMlflow()
    sleeps: list[float] = []
    res = mf.finalize_evaluation_card_run(
        FakeEvalHub(make_job()), JOB, namespace=NS, token="wrong-token",
        tracking_uri=BASE, transport=fake.transport(), sleep=sleeps.append,
        verbose=False,
    )
    assert not res.ok and "authentication failed" in res.message
    assert "401" in res.message
    assert sleeps == []
    assert fake.mutating_requests() == []


def test_wrong_workspace_is_auth_failure():
    fake = FakeMlflow()
    res = mf.finalize_evaluation_card_run(
        FakeEvalHub(make_job()), JOB, namespace="other-ns", token=TOKEN,
        tracking_uri=BASE, transport=fake.transport(), verbose=False)
    assert not res.ok and "403" in res.message
    assert fake.mutating_requests() == []


def test_server_error_is_retried_then_reported():
    fake = FakeMlflow()
    fake.fail["/api/2.0/mlflow/runs/search"] = 503
    res, sleeps = run_finalize(fake, max_attempts=3)
    assert not res.ok and "503" in res.message
    assert len(sleeps) == 2
    assert fake.mutating_requests() == []


def test_client_error_on_update_is_not_success():
    fake = FakeMlflow()
    fake.fail["/api/2.0/mlflow/runs/update"] = 400
    res, _ = run_finalize(fake)
    assert not res.ok and res.status == mf.FAILED and "400" in res.message


def test_readback_mismatch_is_not_success():
    fake = FakeMlflow()
    fake.ignore_update = True
    res, _ = run_finalize(fake)
    assert not res.ok and "after update" in res.message


def test_network_error_is_retried():
    def boom(req):
        raise httpx.ConnectError("unreachable", request=req)
    sleeps: list[float] = []
    res = mf.finalize_evaluation_card_run(
        FakeEvalHub(make_job()), JOB, namespace=NS, token=TOKEN, tracking_uri=BASE,
        transport=httpx.MockTransport(boom), sleep=sleeps.append, max_attempts=2,
        verbose=False,
    )
    assert not res.ok and "ConnectError" in res.message
    assert "Gave up after 2 attempts" in res.message
    assert sleeps == [10.0]


def test_evalhub_fetch_failure_reported():
    fake = FakeMlflow()
    res, _ = run_finalize(fake, evalhub=FakeEvalHub(error=RuntimeError("down")))
    assert not res.ok and "down" in res.message
    assert fake.requests == []


def test_missing_configuration_reported(monkeypatch):
    monkeypatch.delenv("MLFLOW_TRACKING_URI", raising=False)
    fake = FakeMlflow()
    res, _ = run_finalize(fake, tracking_uri="")
    assert not res.ok and "MLFLOW_TRACKING_URI" in res.message
    res = mf.finalize_evaluation_card_run(
        FakeEvalHub(make_job()), JOB, namespace=NS, token=None, tracking_uri=BASE,
        transport=fake.transport(), verbose=False)
    assert not res.ok and "token" in res.message
    assert fake.requests == []


def test_experiment_resolved_by_name_when_id_missing():
    fake = FakeMlflow()
    res, _ = run_finalize(fake, evalhub=FakeEvalHub(make_job(experiment_id=None)))
    assert res.ok
    assert any(r.url.path.endswith("/experiments/get-by-name") for r in fake.requests)


def test_tracking_uri_read_from_environment(monkeypatch):
    monkeypatch.setenv("MLFLOW_TRACKING_URI", BASE + "/")
    fake = FakeMlflow()
    res, _ = run_finalize(fake, tracking_uri=None)
    assert res.ok
    assert all(str(r.url).startswith(BASE + "/api/2.0/") for r in fake.requests)


@pytest.mark.parametrize("uri,expected", [
    ("https://mlflow.ns.svc:8443", "https://mlflow.ns.svc:8443"),
    ("https://mlflow.ns.svc:8443/", "https://mlflow.ns.svc:8443"),
    ("https://mlflow-x.apps.c.example.com", "https://mlflow-x.apps.c.example.com/mlflow"),
    ("https://mlflow-x.apps.c.example.com/mlflow", "https://mlflow-x.apps.c.example.com/mlflow"),
    ("https://mlflow-x.apps.c.example.com/mlflow/", "https://mlflow-x.apps.c.example.com/mlflow"),
    ("https://h.apps.c.example.com/mlflow/api/2.0/mlflow", "https://h.apps.c.example.com/mlflow"),
    ("", ""),
])
def test_normalize_tracking_uri(uri, expected):
    assert mf.normalize_tracking_uri(uri) == expected


def test_deployed_prefix_used_once_in_requests():
    fake = FakeMlflow()
    seen = []

    def handler(req):
        seen.append(req.url.path)
        # Strip the route prefix so the stub sees plain API paths.
        assert req.url.path.startswith("/mlflow/api/2.0/")
        req.url = req.url.copy_with(path=req.url.path.removeprefix("/mlflow"))
        return fake.handle(req)

    res = mf.finalize_evaluation_card_run(
        FakeEvalHub(make_job()), JOB, namespace=NS, token=TOKEN,
        tracking_uri="https://mlflow-x.apps.c.example.com/mlflow/",
        transport=httpx.MockTransport(handler), clock_ms=lambda: END_MS, verbose=False)
    assert res.ok
    assert not any("/mlflow/mlflow/" in p for p in seen)


def test_tls_resolution(monkeypatch, tmp_path):
    for name in ("MLFLOW_TRACKING_INSECURE_TLS", "MLFLOW_INSECURE_SKIP_TLS_VERIFY",
                 "MLFLOW_TRACKING_SERVER_CERT_PATH", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(mf, "_CA_CANDIDATES", ())
    assert mf.resolve_tls_verify() is True
    assert mf.resolve_tls_verify(False) is False
    ca = tmp_path / "ca.crt"
    ca.write_text("x")
    monkeypatch.setenv("MLFLOW_TRACKING_SERVER_CERT_PATH", str(ca))
    assert mf.resolve_tls_verify() == str(ca)
    monkeypatch.setenv("MLFLOW_TRACKING_INSECURE_TLS", "true")
    assert mf.resolve_tls_verify() is False


def test_unsafe_job_id_rejected():
    fake = FakeMlflow()
    res = mf.finalize_evaluation_card_run(
        FakeEvalHub(make_job(job_id="x' OR '1'='1")), "x' OR '1'='1", namespace=NS,
        token=TOKEN, tracking_uri=BASE, transport=fake.transport(), verbose=False)
    assert not res.ok and fake.requests == []


def test_works_with_real_evalhub_sdk_job_model():
    api = pytest.importorskip("evalhub.models.api")
    job = api.EvaluationJob.model_validate({
        "resource": {"id": JOB, "tenant": NS, "created_at": "2026-12-01T00:00:00Z",
                     "mlflow_experiment_id": EXP},
        "status": {"state": "completed"},
        "results": {"benchmarks": [{"id": "constant", "provider_id": "guidellm",
                                    "mlflow_run_id": None}]},
        "name": "guidellm-quick-test",
        "model": {"url": "https://model.example/v1", "name": "m"},
        "benchmarks": [{"id": "constant", "provider_id": "guidellm"}],
        "experiment": {"name": "guidellm-quick-test"},
    })
    fake = FakeMlflow()
    res, _ = run_finalize(fake, evalhub=FakeEvalHub(job))
    assert res.ok and res.status == mf.FINALIZED

    job.status.state = api.JobStatus.FAILED
    fake2 = FakeMlflow()
    res, _ = run_finalize(fake2, evalhub=FakeEvalHub(job))
    assert res.status == mf.JOB_NOT_COMPLETED and fake2.requests == []
