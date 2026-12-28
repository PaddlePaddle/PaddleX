# Copyright (c) 2026 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#    http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.


"""Exercise the scheduled dispatcher without credentials or a live runner."""

import json
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github/workflows"
NIGHTLY = yaml.safe_load((WORKFLOWS / "nightly_gpu.yml").read_text())
JOB = NIGHTLY["jobs"]["dispatch"]
TARGET = "1" * 40
PREVIOUS = "2" * 40


def test_only_schedule_from_upstream_develop():
    # PyYAML interprets unquoted "on" as True.
    assert NIGHTLY[True] == {"schedule": [{"cron": "17 18,21 * * *"}]}
    assert JOB["if"] == (
        "github.repository == 'PaddlePaddle/PaddleX' && github.ref == 'refs/heads/develop'"
    )
    assert JOB["runs-on"] == "ubuntu-24.04"
    assert len(JOB["steps"]) == 1 and "uses" not in JOB["steps"][0]
    target = yaml.safe_load((WORKFLOWS / "gpu_v100_ci.yml").read_text())
    assert "workflow_dispatch" in target[True]


@pytest.fixture
def dispatch(tmp_path, monkeypatch):
    summary = tmp_path / "summary"
    monkeypatch.setenv("GITHUB_SHA", TARGET)
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    code = JOB["steps"][0]["run"]
    namespace = {"__name__": "test"}
    exec(compile(code, "nightly_gpu.yml", "exec"), namespace)

    def run(
        *,
        hour=2,
        passed=None,
        recent=False,
        busy=None,
        head=TARGET,
        actual=TARGET,
        fail=False,
    ):
        calls = []
        workflow = "repos/PaddlePaddle/PaddleX/actions/workflows/gpu_v100_ci.yml"

        def gh(args):
            assert args[:3] == ["gh", "api", "--method"]
            method, endpoint = args[3], args[6]
            params = dict(field.split("=", 1) for field in args[8::2])
            if method == "POST":
                assert endpoint == workflow + "/dispatches" and params == {
                    "ref": "develop"
                }
                calls.append(endpoint)
                return '{"workflow_run_id": 42}'
            assert method == "GET"
            if endpoint == workflow + "/runs":
                if fail:
                    raise subprocess.CalledProcessError(1, args)
                assert params.pop("per_page") == "1"
                if params.get("status") == "success" or "created" in params:
                    assert params.pop("branch") == "develop"
                    assert params.pop("event") == "workflow_dispatch"
                    if "created" in params:
                        assert params["created"] == ">=2026-12-23T16:00:00Z"
                        found = recent
                    else:
                        found = passed
                else:
                    found = params["status"] == busy
                return json.dumps(
                    {"workflow_runs": [{"id": 1, "head_sha": passed}] if found else []}
                )
            if endpoint.endswith("/git/ref/heads/develop"):
                return json.dumps({"object": {"sha": head}})
            assert endpoint == "repos/PaddlePaddle/PaddleX/actions/runs/42"
            return json.dumps(
                {
                    "event": "workflow_dispatch",
                    "head_branch": "develop",
                    "head_sha": actual,
                }
            )

        monkeypatch.setattr(subprocess, "check_output", gh)
        now = datetime(2026, 12, 24, hour, 17, tzinfo=timezone(timedelta(hours=8)))
        message = namespace["schedule"](now)
        return len(calls), message, summary.read_text() if summary.exists() else ""

    return run


@pytest.mark.parametrize("hour,passed", [(2, None), (5, PREVIOUS)])
def test_dispatch_and_verify_commit(dispatch, hour, passed):
    count, _, summary = dispatch(hour=hour, passed=passed)
    assert count == 1
    assert TARGET in summary and "/actions/runs/42" in summary
    if passed:
        assert passed in summary


@pytest.mark.parametrize(
    "status", ["requested", "waiting", "pending", "queued", "in_progress"]
)
def test_defer_to_active_runs(dispatch, status):
    count, message, _ = dispatch(busy=status)
    assert count == 0 and status in message


@pytest.mark.parametrize(
    "options,reason",
    [
        ({"hour": 6}, "Outside"),
        ({"passed": TARGET}, "already passed"),
        ({"recent": True, "hour": 5}, "Already dispatched"),
        ({"head": PREVIOUS}, "advanced"),
    ],
)
def test_skip_dispatch(dispatch, options, reason):
    count, message, _ = dispatch(**options)
    assert count == 0 and reason in message


def test_fail_on_api_error_or_moved_revision(dispatch):
    with pytest.raises(subprocess.CalledProcessError):
        dispatch(fail=True)
    with pytest.raises(SystemExit, match="differs"):
        dispatch(actual=PREVIOUS)


STATUS = yaml.safe_load((WORKFLOWS / "nightly_gpu_status.yml").read_text())
REPORT = STATUS["jobs"]["report"]


def test_status_only_follows_upstream_full_regressions():
    gpu = yaml.safe_load((WORKFLOWS / "gpu_v100_ci.yml").read_text())
    assert STATUS[True] == {
        "workflow_run": {
            "workflows": [gpu["name"]],
            "branches": ["develop"],
            "types": ["requested", "in_progress", "completed"],
        }
    }
    assert "github.repository == 'PaddlePaddle/PaddleX'" in REPORT["if"]
    assert "workflow_run.event == 'workflow_dispatch'" in REPORT["if"]
    assert "workflow_run.head_repository.full_name == github.repository" in REPORT["if"]
    assert "workflow_run.path == '.github/workflows/gpu_v100_ci.yml'" in REPORT["if"]
    assert REPORT["permissions"] == {"actions": "read", "statuses": "write"}
    assert REPORT["runs-on"] == "ubuntu-24.04"
    assert "workflow_run.head_sha" in REPORT["concurrency"]["group"]
    assert len(REPORT["steps"]) == 1 and "uses" not in REPORT["steps"][0]


@pytest.fixture
def publish(tmp_path, monkeypatch):
    event_path = tmp_path / "event.json"
    monkeypatch.setenv("GITHUB_EVENT_PATH", str(event_path))
    monkeypatch.setenv("GITHUB_SHA", TARGET)
    repo = "repos/PaddlePaddle/PaddleX"
    run = dict(
        id=42,
        run_number=10,
        run_attempt=1,
        head_sha=PREVIOUS,
        head_branch="develop",
        event="workflow_dispatch",
        status="in_progress",
        conclusion=None,
    )

    def execute(event, latest):
        event_path.write_text(json.dumps({"workflow_run": {**run, **event}}))
        calls = []

        def get(args):
            assert args[:5] == [
                "gh",
                "api",
                "--method",
                "GET",
                f"{repo}/actions/workflows/gpu_v100_ci.yml/runs",
            ]
            assert set(args[6::2]) == {
                "event=workflow_dispatch",
                "branch=develop",
                f"head_sha={PREVIOUS}",
                "per_page=1",
            }
            runs = [] if latest is None else [{**run, **latest}]
            return json.dumps({"workflow_runs": runs})

        def post(args, check):
            assert check
            assert args[:6] == [
                "gh",
                "api",
                "--method",
                "POST",
                f"{repo}/statuses/{PREVIOUS}",
                "--silent",
            ]
            calls.append(dict(arg.split("=", 1) for arg in args[7::2]))

        monkeypatch.setattr(subprocess, "check_output", get)
        monkeypatch.setattr(subprocess, "run", post)
        exec(compile(REPORT["steps"][0]["run"], "nightly_gpu_status.yml", "exec"), {})
        (status,) = calls
        assert status["context"] == "Nightly / GPU Regression"
        return status

    return execute


@pytest.mark.parametrize(
    "result,state",
    [
        ("success", "success"),
        ("failure", "failure"),
        ("cancelled", "error"),
        ("timed_out", "error"),
        ("skipped", "error"),
    ],
)
def test_regression_completion_wins_over_pending_in_either_order(
    publish, result, state
):
    done = {"status": "completed", "conclusion": result}
    for event, latest in [(done, {}), ({}, done)]:
        status = publish(event, latest)
        assert status["state"] == state
        assert result.replace("_", " ") in status["description"]
        assert status["target_url"].endswith("/PaddlePaddle/PaddleX/actions/runs/42")


@pytest.mark.parametrize("retry", [{"run_attempt": 2}, {"run_number": 11, "id": 43}])
def test_regression_retry_supersedes_old_completion(publish, retry):
    done = {"status": "completed", "conclusion": "cancelled"}
    for event, latest in [(done, retry), (retry, done)]:
        status = publish(event, latest)
        assert status["state"] == "pending"
        assert status["target_url"].endswith(f"/runs/{retry.get('id', 42)}")


def test_regression_requested_before_run_is_listed(publish):
    status = publish({"status": "queued"}, None)
    assert status["state"] == "pending"
    assert "queued" in status["description"]


def test_regression_rejects_wrong_commit(publish):
    with pytest.raises(SystemExit, match="Unexpected regression target"):
        publish({}, {"head_sha": TARGET})
