"""Offline tests for the pilot: the network is faked under the official client."""
import csv
import json
import os
import sys

import pytest
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from checks.pilot import ArchetypeClient, PilotConfig, resolve_endpoint, run_pilot

ROOT = "https://x.example"


def reply(status=200, body=None, text=None):
    r = requests.Response()
    r.status_code = status
    r._content = (text if text is not None else json.dumps(body)).encode()
    return r


@pytest.mark.parametrize("raw", [ROOT, ROOT + "/", ROOT + "/api", ROOT + "/api/", ROOT + "/v0.5"])
def test_resolve_endpoint(raw):
    assert resolve_endpoint(raw) == ROOT + "/api"


def shots(path, value, rows=1000):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["timestamp", "c0"])
        w.writerows([t, value] for t in range(rows))
    return str(path)


@pytest.fixture
def platform(monkeypatch):
    """Plays the batch API: the job is PENDING once, then ends with `status`."""
    state = {"posts": [], "gets": [], "uploads": [], "status": "COMPLETED", "outputs": 1, "polls": 0}

    def post(url, data=None, headers=None, timeout=None):
        state["posts"].append((url, json.loads(data), headers))
        return reply(201, {"id": "job_1"})

    def get(url, params=None, headers=None, timeout=None):
        state["gets"].append((url, headers))
        if url.endswith("/outputs"):
            return reply(body={"data": [{"data": {"ref": "/api/files/fil_1/content"}}] * state["outputs"]})
        if url.endswith("/content"):
            # 300 fault rows then 300 normal rows, step 1, window 64: 537 windows
            preds = ["fault" if i < 300 else "normal" for i in range(537)]
            return reply(text="Prediction\n" + "\n".join(preds) + "\n")
        state["polls"] += 1
        return reply(body={"status": "PENDING" if state["polls"] == 1 else state["status"]})

    monkeypatch.setattr(requests, "post", post)
    monkeypatch.setattr(requests, "get", get)
    monkeypatch.setattr("time.sleep", lambda s: None)
    client = ArchetypeClient("k", ROOT)

    def upload(path):
        state["uploads"].append(os.path.basename(path))
        return {"file_id": os.path.basename(path), "file_uid": "fil_x"}

    monkeypatch.setattr(client.client.files.local, "upload", upload)
    state["client"] = client
    return state


def pilot(tmp_path, platform):
    return run_pilot(shots(tmp_path / "normal.csv", 0.0), shots(tmp_path / "fault.csv", 1.0),
                     1000, 1000, ["c0"], PilotConfig(), platform["client"])


def test_run_pilot(tmp_path, platform):
    result = pilot(tmp_path, platform)
    assert result.verdict == "PASS" and result.accuracy == 1.0 and result.job_id == "job_1"
    (url, body, headers), = platform["posts"]
    assert url == ROOT + "/api/batch/jobs"
    assert headers["X-Atai-Client"] == "agent_skills" and headers["Authorization"] == "Bearer k"
    normal, fault, inference = platform["uploads"]
    assert body["inputs"]["worker.inference"] == [{"file_id": inference}]
    assert [(s["file_id"], s["metadata"]["class"]) for s in body["inputs"]["worker.n_shots"]] == [
        (normal, "normal"), (fault, "fault")]
    assert platform["gets"][-1][0] == ROOT + "/api/files/fil_1/content"


def test_failed_job_is_reported(tmp_path, platform):
    platform["status"] = "FAILED"
    result = pilot(tmp_path, platform)
    assert result.verdict == "FAIL" and "FAILED" in result.reason


def test_unexpected_output_count_raises(tmp_path, platform):
    platform["outputs"] = 2
    with pytest.raises(RuntimeError, match="expected 1 output"):
        pilot(tmp_path, platform)
