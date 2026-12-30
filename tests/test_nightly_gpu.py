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


"""Exercise nightly scheduling and status updates without credentials or a runner."""

import json
import subprocess
import time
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
    output = tmp_path / "output"
    monkeypatch.setenv("GITHUB_OUTPUT", str(output))
    monkeypatch.setenv("GITHUB_SHA", TARGET)
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    code = JOB["steps"][0]["run"]
    namespace = {"__name__": "test"}
    exec(compile(code, "nightly_gpu.yml", "exec"), namespace)

    def run(
        *,
        hour=2,
        previous=None,
        jobs=(),
        previous_sha=TARGET,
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
                if "head_sha" in params or "created" in params:
                    assert params.pop("branch") == "develop"
                    assert params.pop("event") == "workflow_dispatch"
                    if "created" in params:
                        assert params["created"] == ">=2026-12-23T16:00:00Z"
                        found = recent
                    else:
                        assert params == {"head_sha": TARGET}
                        found = previous
                else:
                    found = params["status"] == busy
                item = {
                    "id": 1,
                    "status": "completed",
                    "conclusion": previous,
                    "head_sha": previous_sha,
                    "run_attempt": 2,
                }
                return json.dumps({"workflow_runs": [item] if found else []})
            if endpoint.endswith("/actions/runs/1/jobs"):
                assert previous == "failure"
                assert params == {"filter": "all", "per_page": "100"}
                return json.dumps({"jobs": jobs, "total_count": len(jobs)})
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
        if previous and not calls and head == TARGET:
            result = "success" if "already passed" in message else previous
            assert output.read_text() == (
                f"reconcile_id=1\nreconcile_attempt=2\nresult={result}\n"
            )
        else:
            # Never repair the previous status when dispatching a new run.
            assert not output.exists()
        return len(calls), message, summary.read_text() if summary.exists() else ""

    return run


@pytest.mark.parametrize("hour,previous", [(2, None), (5, "failure"), (2, "cancelled")])
def test_dispatch_and_verify_commit(dispatch, hour, previous):
    count, _, summary = dispatch(hour=hour, previous=previous)
    assert count == 1
    assert TARGET in summary and "/actions/runs/42" in summary
    if previous:
        assert "/actions/runs/1" in summary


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
        ({"previous": "success"}, "already passed"),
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
        "workflow_call": {
            "inputs": {
                "result": {"type": "string", "required": True},
                "reconcile_id": {"type": "string"},
                "reconcile_attempt": {"type": "string"},
            }
        }
    }
    assert (
        NIGHTLY["jobs"]["reconcile"]["uses"]
        == "./.github/workflows/nightly_gpu_status.yml"
    )
    assert "github.repository == 'PaddlePaddle/PaddleX'" in REPORT["if"]
    assert "github.event_name == 'workflow_dispatch'" in REPORT["if"]
    assert "github.ref == 'refs/heads/develop'" in REPORT["if"]
    assert f"github.workflow == '{gpu['name']}'" in REPORT["if"]
    assert REPORT["permissions"] == {"actions": "read", "statuses": "write"}
    assert REPORT["runs-on"] == "ubuntu-24.04"
    assert "github.sha" in REPORT["concurrency"]["group"]
    assert len(REPORT["steps"]) == 1 and "uses" not in REPORT["steps"][0]


@pytest.fixture
def publish(monkeypatch):
    monkeypatch.setenv("GITHUB_SHA", PREVIOUS)
    monkeypatch.setenv("GITHUB_RUN_ID", "42")
    monkeypatch.setenv("GITHUB_RUN_NUMBER", "10")
    monkeypatch.setenv("GITHUB_RUN_ATTEMPT", "2")
    repo = "repos/PaddlePaddle/PaddleX"
    run = dict(
        id=42,
        run_number=10,
        run_attempt=2,
        head_sha=PREVIOUS,
        head_branch="develop",
        event="workflow_dispatch",
        path=".github/workflows/gpu_v100_ci.yml",
        status="in_progress",
    )

    def execute(
        result,
        latest=None,
        failures=0,
        actual=None,
        existing=None,
        repair_result="success",
    ):
        monkeypatch.setenv("RESULT", result or repair_result)
        monkeypatch.setenv("RECONCILE_ATTEMPT", "2" if result is None else "")
        monkeypatch.setenv("RECONCILE_ID", "42" if result is None else "")
        if result is None:
            monkeypatch.setenv("GITHUB_RUN_ID", "99")
        calls = []
        delays = []

        def get(args):
            assert args[:4] == ["gh", "api", "--method", "GET"]
            if args[4] == f"{repo}/actions/runs/42":
                return json.dumps({**run, **(actual or {})})
            if args[4] == f"{repo}/commits/{PREVIOUS}/status":
                return json.dumps({"statuses": existing or []})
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
            runs = (
                []
                if latest is None and result is not None
                else [{**run, **(latest or {})}]
            )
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
            if len(delays) < failures:
                raise subprocess.CalledProcessError(1, args)
            calls.append(dict(arg.split("=", 1) for arg in args[7::2]))

        monkeypatch.setattr(subprocess, "check_output", get)
        monkeypatch.setattr(subprocess, "run", post)
        monkeypatch.setattr(time, "sleep", delays.append)
        exec(compile(REPORT["steps"][0]["run"], "nightly_gpu_status.yml", "exec"), {})
        assert len(delays) == failures
        if not calls:
            return None
        (status,) = calls
        assert status["context"] == "Nightly / GPU Regression"
        assert (
            status["target_url"]
            == "https://github.com/PaddlePaddle/PaddleX/actions/runs/42"
        )
        return status

    return execute


@pytest.mark.parametrize(
    "result,state",
    [
        ("pending", "pending"),
        ("success", "success"),
        ("failure", "failure"),
        ("cancelled", "error"),
        ("timed_out", "error"),
        ("skipped", "error"),
    ],
)
def test_regression_status(publish, result, state):
    status = publish(result, {})
    assert status["state"] == state
    assert result.replace("_", " ") in status["description"]


@pytest.mark.parametrize("retry", [{"run_attempt": 3}, {"run_number": 11, "id": 43}])
def test_old_cancellation_cannot_overwrite_newer_regression(publish, retry):
    actual = None if "id" in retry else retry
    assert publish("cancelled", retry, actual=actual) is None


def test_regression_publishes_while_list_endpoint_updates(publish):
    assert publish("pending")["state"] == "pending"
    assert publish("success", {"run_attempt": 1})["state"] == "success"


def test_status_retries_transient_errors_and_surfaces_permanent_failure(publish):
    assert publish("success", {}, failures=2)["state"] == "success"
    with pytest.raises(subprocess.CalledProcessError):
        publish("success", {}, failures=3)


def test_regression_rejects_wrong_commit(publish):
    with pytest.raises(SystemExit, match="Unexpected regression target"):
        publish("success", actual={"head_sha": TARGET})


def test_reconcile_missing_final_status_by_dispatch_id(publish):
    done = {"status": "completed", "conclusion": "success"}
    assert publish(None) is None
    status = publish(None, actual=done)
    assert status["state"] == "success"
    assert publish(None, actual=done, existing=[status]) is None
    pending = dict(status, state="pending")
    assert publish(None, actual=done, existing=[pending]) == status
    assert publish(None, actual=done, latest={"run_number": 11}) is None


def test_dispatch_calls_publisher_for_start_and_after_required_check():
    gpu = yaml.safe_load((WORKFLOWS / "gpu_v100_ci.yml").read_text())
    jobs = gpu["jobs"]
    pending, final = jobs["nightly_pending"], jobs["nightly_result"]
    for job in (pending, final):
        assert job["uses"] == "./.github/workflows/nightly_gpu_status.yml"
        assert "github.repository == 'PaddlePaddle/PaddleX'" in job["if"]
        assert "github.event_name == 'workflow_dispatch'" in job["if"]
        assert "github.ref == 'refs/heads/develop'" in job["if"]
        assert job["permissions"] == REPORT["permissions"]
    assert "statuses" not in gpu["permissions"]
    assert "statuses" not in jobs["CI_GPU"].get("permissions", {})
    assert pending["with"]["result"] == "pending"
    assert "always()" in final["if"]
    assert set(final["needs"]) == {
        "nightly_pending",
        "required",
        *jobs["required"]["needs"],
    }
    assert final["with"]["result"] == (
        "${{ contains(needs.*.result, 'cancelled') && 'cancelled' || needs.required.result }}"
    )


@pytest.fixture
def successful_tests():
    gpu = yaml.safe_load((WORKFLOWS / "gpu_v100_ci.yml").read_text())
    base = dict(
        run_id=1,
        head_sha=TARGET,
        status="completed",
        conclusion="success",
        run_attempt=1,
    )
    jobs = []
    for key in ["required", *gpu["jobs"]["required"]["needs"]]:
        name = gpu["jobs"][key]["name"] if key != "unit" else "CPU tests (all)"
        jobs.append(dict(base, name=name))
    # Rerunning just the failed status job should not invalidate the tests.
    jobs.append(
        dict(base, name="nightly_result / report", run_attempt=2, conclusion="failure")
    )
    return jobs


def test_status_failure_alone_does_not_repeat_the_gpu_run(dispatch, successful_tests):
    count, message, _ = dispatch(previous="failure", jobs=successful_tests)
    assert count == 0 and "already passed" in message


def test_reconcile_failure_only_promotes_attempt_checked_by_scheduler(publish):
    done = {"status": "completed", "conclusion": "failure"}
    assert publish(None, actual=done)["state"] == "success"
    assert publish(None, actual=done, repair_result="failure")["state"] == "failure"
    assert publish(None, actual=dict(done, run_attempt=3)) is None
    assert publish(None, actual=done, latest={"run_attempt": 3}) is None


@pytest.mark.parametrize(
    "case",
    ["duplicate", "skipped", "cancelled", "later", "other_sha", "summary_failed"],
)
def test_uncertain_results_keep_the_gpu_retry(dispatch, successful_tests, case):
    gpu = next(j for j in successful_tests if j["name"] == "PaddleTest GPU")
    if case == "duplicate":
        successful_tests.append(dict(gpu))
    elif case == "later":
        successful_tests.append(dict(gpu, run_attempt=2))
    elif case == "other_sha":
        gpu["head_sha"] = PREVIOUS
    elif case == "summary_failed":
        successful_tests.append(
            dict(gpu, name="CI_GPU", run_attempt=2, conclusion="failure")
        )
    else:
        gpu["conclusion"] = case
    assert dispatch(previous="failure", jobs=successful_tests)[0] == 1


def test_do_not_promote_cancelled_regression_or_stale_revision(
    dispatch, successful_tests
):
    assert dispatch(previous="cancelled", jobs=successful_tests, recent=True)[0] == 0
    with pytest.raises(SystemExit, match="Unexpected previous"):
        dispatch(previous="success", previous_sha=PREVIOUS)
